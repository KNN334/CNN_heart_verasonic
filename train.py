"""Supervised training for paired simulated IQ frames. See training.md."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


# Kernels (depth, angle). The released ONNX and paper Table I differ.
KERNELS = {
    "paper": ((3, 3), (5, 5), (9, 9), (11, 11), (13, 13), (15, 15), (17, 17)),
    "released": ((5, 3), (7, 5), (9, 7), (17, 9), (15, 9), (13, 7), (11, 7)),
}


def amu(real, imag):
    """Select a whole complex value from each consecutive group of four."""
    real = real.unflatten(1, (-1, 4))
    imag = imag.unflatten(1, (-1, 4))
    with torch.no_grad():
        index = (real.square() + imag.square()).argmax(dim=2, keepdim=True)
    return real.gather(2, index).squeeze(2), imag.gather(2, index).squeeze(2)


class ComplexBlock(nn.Module):
    def __init__(self, inputs, filters, kernel):
        super().__init__()
        pad = tuple(size // 2 for size in kernel)
        self.conv_r = nn.Conv2d(inputs, filters, kernel, padding=pad)
        self.conv_i = nn.Conv2d(inputs, filters, kernel, padding=pad)
        for conv in (self.conv_r, self.conv_i):
            nn.init.xavier_uniform_(conv.weight)
            nn.init.zeros_(conv.bias)

    def forward(self, x):
        r, i = x
        # Reuse both affine convolutions, including biases, as in model.onnx.
        return amu(self.conv_r(r) - self.conv_i(i), self.conv_r(i) + self.conv_i(r))


class CardiacCNN(nn.Module):
    def __init__(self, architecture="paper"):
        super().__init__()
        kernels = KERNELS[architecture]
        self.layer1 = ComplexBlock(3, 256, kernels[0])
        self.layer2 = ComplexBlock(64, 128, kernels[1])
        self.layer3 = ComplexBlock(32, 64, kernels[2])
        for j, kernel in enumerate(kernels[3:], start=1):
            self.add_module(f"layer4_{j}", ComplexBlock(16, 8, kernel))
        self.layer5 = ComplexBlock(8, 4, (1, 1))

    def forward(self, iq):
        """Complex [batch, 3, depth, angle] -> complex [batch, depth, angle]."""
        features = self.layer3(self.layer2(self.layer1((iq.real, iq.imag))))
        branches = [getattr(self, f"layer4_{j}")(features) for j in range(1, 5)]
        merged = tuple(torch.cat(parts, dim=1) for parts in zip(*branches))
        return torch.complex(*self.layer5(merged)).squeeze(1)


class SimulatedFrames(Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        with np.load(path, allow_pickle=False) as pair:
            x, y = pair["x"], pair["y"]
        if y.ndim != 2 or y.size == 0 or x.shape != (3, *y.shape):
            raise ValueError(f"{path}: expected x[3,H,W] and y[H,W]")
        if any(z.dtype != np.complex64 or not np.isfinite(z).all() for z in (x, y)):
            raise ValueError(f"{path}: both IQ arrays must be finite complex64")
        return torch.from_numpy(x), torch.from_numpy(y)


def split_data(root):
    datasets, cases, seen = {}, {}, set()
    for split in ("train", "val", "test"):
        files = sorted((Path(root) / split).glob("*/*.npz"))
        if not files:
            raise ValueError(f"Missing simulated frames under {root}/{split}/CASE/*.npz")
        ids = {file.parent.name.casefold() for file in files}
        if seen & ids:
            raise ValueError(f"Case IDs in multiple splits: {sorted(seen & ids)}")
        seen.update(ids)
        cases[split] = sorted(ids)
        datasets[split] = SimulatedFrames(files)
    return datasets, cases


def epoch_loss(model, loader, device, microbatch, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            # Average gradients over the original batch even when the last
            # microbatch is smaller. No spatial pooling or batch normalization.
            for inputs, targets in zip(x.split(microbatch), y.split(microbatch)):
                error = model(inputs.to(device)) - targets.to(device)
                loss = (error.real.square() + error.imag.square()).mean()
                value = loss.item()
                if not math.isfinite(value):
                    raise FloatingPointError("Non-finite complex IQ loss")
                total += value * len(inputs)
                if training:
                    (loss * (len(inputs) / len(x))).backward()
            if training:
                optimizer.step()
    return total / len(loader.dataset)


def fit(data, out, *, architecture="paper", batch_size=16, microbatch=1,
        epochs=200, seed=42, device="cpu", cache=False):
    if min(batch_size, microbatch, epochs) < 1:
        raise ValueError("epochs, batch_size and microbatch must be positive")
    torch.manual_seed(seed)
    datasets, cases = split_data(data)
    if cache:
        # The small patch experiment fits in RAM. Full sectors should stream.
        for key in ("train", "val"):
            datasets[key] = list(datasets[key])
    loaders = {k: DataLoader(ds, batch_size=batch_size, shuffle=k == "train")
               for k, ds in datasets.items()}
    model = CardiacCNN(architecture).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    # PyTorch triggers on num_bad_epochs > patience, i.e. 10 here.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=9, threshold=0.0)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    checkpoint = out / "best.pt"
    best, best_epoch = math.inf, 0
    history = []
    for epoch in range(1, epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        train = epoch_loss(model, loaders["train"], device, microbatch, optimizer)
        val = epoch_loss(model, loaders["val"], device, microbatch)
        history.append(dict(epoch=epoch, lr=lr, train_mse=train, val_mse=val))
        print(json.dumps(history[-1]), flush=True)
        if val < best:
            best, best_epoch = val, epoch
            torch.save(dict(architecture=architecture, epoch=epoch,
                            state_dict=model.state_dict()), checkpoint)
        if epoch - best_epoch >= 20:
            break
        scheduler.step(val)

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["state_dict"])
    test = epoch_loss(model, loaders["test"], device, microbatch)
    report = dict(architecture=architecture, cases=cases, seed=seed, batch_size=batch_size,
                  epoch_limit=epochs, cache=cache, stopped_early=len(history)-best_epoch>=20,
                  microbatch=microbatch, frames={k: len(d) for k, d in datasets.items()},
                  history=history, best_epoch=best_epoch, test_mse=test)
    (out / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Best epoch {best_epoch}, held-out complex IQ MSE {test:.6g}, saved to {out}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="root of simulated IQ train/val/test cases")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent /
                        "results" / datetime.now().strftime("train_%Y%m%d_%H%M%S"))
    parser.add_argument("--architecture", choices=KERNELS, default="paper")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--cache", action="store_true", help="Cache small training and validation sets in RAM")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    fit(**vars(parser.parse_args()))
