"""CAMUS-only training. New source split and new weights, no target inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import PROTOCOL_VERSION
from .dg import EdgeResidual, edge_loss, losses, read_camus_image, source_manifest, degrade


def prepare(image, size=192):
    """Aspect-preserving resize and symmetric padding, with source rotation."""
    x = torch.from_numpy(image.copy())[None, None]
    h, w = x.shape[-2:]
    factor = size / max(h, w)
    h1, w1 = max(2, round(h * factor)), max(2, round(w * factor))
    x = F.interpolate(x, (h1, w1), mode="bilinear", align_corners=False)
    return F.pad(x, ((size - w1) // 2, size - w1 - (size - w1) // 2,
                     (size - h1) // 2, size - h1 - (size - h1) // 2))


def source_frames(root, manifest, split):
    result = []
    for item in manifest["records"]:
        if item["split"] == split:
            images = read_camus_image(root / item["relative_path"])
            for frame in np.unique(np.linspace(0, len(images) - 1, min(4, len(images)), dtype=int)):
                result.append(prepare(images[frame]))
    return result


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(4)
    if args.device == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    manifest = source_manifest(args.camus_root, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    training = source_frames(args.camus_root, manifest, "train")
    validation = source_frames(args.camus_root, manifest, "validation")
    if not training or not validation:
        raise ValueError("Empty source split")
    model = EdgeResidual().to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(args.seed)
    best, history = float("inf"), []
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(training), generator=generator).tolist()
        train_loss = []
        for start in range(0, len(order), args.batch_size):
            y = torch.cat([training[i] for i in order[start:start + args.batch_size]]).to(args.device)
            # Rotate paired source structures without an inferred anatomical axis.
            angles = (torch.rand(len(y), generator=generator) - .5) * np.pi / 3
            affine = torch.zeros(len(y), 2, 3)
            affine[:, 0, 0] = affine[:, 1, 1] = angles.cos()
            affine[:, 0, 1], affine[:, 1, 0] = -angles.sin(), angles.sin()
            grid = F.affine_grid(affine.to(y.device), y.shape, align_corners=False)
            y = F.grid_sample(y, grid, mode="bilinear", padding_mode="border", align_corners=False)
            optimizer.zero_grad()
            loss, _ = losses(model, y, generator)
            loss.backward()
            optimizer.step()
            train_loss.append(float(loss.detach()))
        model.eval()
        # Identical validation degradations at every epoch. Target data never enters.
        val_generator = torch.Generator().manual_seed(args.seed + 1)
        val_loss, baseline_loss = [], []
        with torch.no_grad():
            for y in validation:
                y = y.to(args.device)
                x = degrade(y, val_generator)
                prediction = model(x)[0]
                val_loss.append(float(edge_loss(prediction, y)))
                baseline_loss.append(float(edge_loss(x, y)))
        score = float(np.mean(val_loss))
        history.append(dict(epoch=epoch + 1, training_loss=float(np.mean(train_loss)),
                            source_validation_edge_loss=score,
                            source_validation_degraded_edge_loss=float(np.mean(baseline_loss))))
        if score < best:
            best = score
            torch.save(dict(state_dict=model.state_dict(), protocol=PROTOCOL_VERSION,
                source_manifest_sha256=manifest["manifest_sha256"], target_data_used=False,
                source_views=["A2C", "A4C"], residual_bound=model.residual_bound,
                epoch=epoch + 1, source_validation_edge_loss=score,
                interpretation="source-trained candidate, real resolution and generalization unproven"),
                args.output_dir / "candidate.pt")
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(history[-1], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camus-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Positive epoch and batch counts required")
    train(args)


if __name__ == "__main__":
    main()
