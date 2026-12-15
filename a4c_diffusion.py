"""Small conditional residual diffusion experiment for CAMUS 4CH B-mode.

Use only for research. No paired high-resolution supervision for Verasonics.
All gray levels are on [0,1]. Train and select checkpoints by patient split.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from camus_io import load_case

OUT = Path("results/diffusion")
CAMUS = Path("datasets/camus")
SEED = 431
SCALE = 0.055
SPLITS = {"train": range(1, 57), "val": range(57, 76), "test": range(76, 95)}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def cases(split):
    for n in SPLITS[split]:
        images, labels, sx, sz, info = load_case(CAMUS / f"patient{n:04d}")
        if not np.allclose([sx, sz], .308, atol=.001):
            raise ValueError("This protocol assumes CAMUS 0.308 mm square pixels")
        if images.min() < 0 or images.max() > 255:
            raise ValueError("CAMUS gray range is not [0,255]")
        yield n, images, labels, info


def patch_bank(split, count, device, seed):
    """Pre-sample raw patches around myocardium, stratified by frame."""
    rng = np.random.default_rng(seed)
    patches = []
    for _, images, labels, _ in cases(split):
        for x, lab in zip(images, labels):
            z, u = np.where(lab == 2)
            for j in rng.integers(len(z), size=count):
                r = np.clip(z[j] + rng.integers(-22, 23), 64, x.shape[0]-64)
                c = np.clip(u[j] + rng.integers(-22, 23), 64, x.shape[1]-64)
                patches.append(x[r-64:r+64, c-64:c+64].round().astype(np.uint8))
    return torch.from_numpy(np.stack(patches)[:, None]).to(device)


def augment(bank, batch):
    """Vary in-plane orientation before simulating a direction-dependent blur."""
    device = bank.device
    x = bank[torch.randint(len(bank), (batch,), device=device)].float() / 255.
    a = (torch.rand(batch, device=device) - .5) * math.pi / 2
    c, s, zero = a.cos(), a.sin(), torch.zeros_like(a)
    affine = torch.stack([c, s, zero, -s, c, zero], 1).view(-1, 2, 3)
    grid = F.affine_grid(affine * (80/128), (batch, 1, 80, 80), align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


def blur(x, sx, sz):
    """Separable Gaussian over lateral and axial axes, widths in pixels."""
    for std, horizontal in ((sx, True), (sz, False)):
        n = math.ceil(3 * std)
        v = torch.arange(-n, n + 1, dtype=x.dtype, device=x.device)
        kernel = (-0.5 * (v/std)**2).exp()
        kernel = (kernel/kernel.sum()).view(1, 1, 1, -1)
        if not horizontal:
            kernel = kernel.transpose(-1, -2)
        pad = (n, n, 0, 0) if horizontal else (0, 0, n, n)
        x = F.conv2d(F.pad(x, pad, mode="reflect"), kernel)
    return x


def degrade(clean, noise, sx=1.65, sz=.75, sigma=.012):
    x = blur(clean, sx, sz)
    # Simulate a coarser lateral sampling grid, keeping the axial dimension.
    x = F.interpolate(x[..., ::2], size=clean.shape[-2:], mode="bilinear",
                      align_corners=True) if clean.shape[-1] % 2 else F.interpolate(
                          F.avg_pool2d(x, (1, 2)), size=clean.shape[-2:],
                          mode="bilinear", align_corners=False)
    return (x + sigma * noise).clamp(0, 1)


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.SiLU())


class Denoiser(nn.Module):
    """Predict normalized clean residual given noisy residual, B-mode and time."""
    def __init__(self):
        super().__init__()
        self.enc = block(3, 24)
        self.mid = block(24, 40)
        self.low = block(40, 64)
        self.up = block(104, 40)
        self.dec = nn.Sequential(block(64, 24), nn.Conv2d(24, 1, 3, padding=1))

    def forward(self, xt, y, t):
        x = torch.cat((xt, 4*(y-.4), 2*t.expand_as(y)-1), 1)
        e = self.enc(x.contiguous(memory_format=torch.channels_last))
        m = self.mid(F.avg_pool2d(e, 2))
        l = self.low(F.avg_pool2d(m, 2))
        u = self.up(torch.cat([F.interpolate(l, size=m.shape[-2:]), m], 1))
        return self.dec(torch.cat([F.interpolate(u, size=e.shape[-2:]), e], 1)).float()


def diffuse(r, noise, t):
    a = t * (math.pi/2)
    return a.cos()*r + a.sin()*noise


@torch.no_grad()
def ddim(net, y, noise, steps=6):
    """Deterministic DDIM, t=1 starts with independent Gaussian noise."""
    if steps < 1:
        raise ValueError("steps must be positive")
    x = noise
    for j in range(steps, 0, -1):
        t = y.new_full((len(y), 1, 1, 1), j/steps)
        with torch.autocast("cuda", enabled=y.is_cuda):
            clean = net(x, y, t).clamp(-4., 4.)
        a = math.pi/2 * j/steps
        eps = (x - math.cos(a) * clean) / math.sin(a)
        x = diffuse(clean, eps, t.new_full(t.shape, (j-1)/steps))
    return x * SCALE


def limit(residual):
    # Suppress broad changes in brightness, bound local display changes.
    return (residual - blur(residual, 3., 3.)).clamp(-12/255, 12/255)


def unsharp(y):
    return (y + limit(.6 * (y - blur(y, 1.65, .75)))).clamp(0, 1)


@torch.no_grad()
def restore(net, y, noise, steps=6):
    """Average two antithetic pairs. Return bounded candidate and sample spread."""
    if noise.shape[0] != 2 or noise.shape[1:] != y.shape:
        raise ValueError("Expected two independent noise fields per image")
    rr = torch.stack([ddim(net, y, sign*n, steps) for n in noise for sign in (1, -1)])
    return (y + limit(rr.mean(0))).clamp(0, 1), rr.std(0, unbiased=False)


def make_net(device):
    return Denoiser().to(device, memory_format=torch.channels_last)


def get_net(device=DEVICE):
    net = make_net(device)
    net.load_state_dict(torch.load(OUT / "best.pt", map_location=device, weights_only=True))
    return net.eval()


def train(steps=3000, batch=24, device=DEVICE):
    OUT.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = make_net(device)
    optim = torch.optim.AdamW(net.parameters(), lr=.0008)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=.00008)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda", init_scale=1024)
    print("Preparing CAMUS patches", device, flush=True)
    training = patch_bank("train", 6, device, SEED)
    val = patch_bank("val", 1, device, SEED + 1)[::4, :, 24:-24, 24:-24].float()/255.
    yv = degrade(val, torch.randn_like(val))
    zv = torch.randn((2,) + val.shape, device=device)
    print("Train/validation patches", len(training), len(val), flush=True)
    best = float("inf")
    loss_sum = torch.zeros((), device=device)
    rows = []
    start = time.time()
    last = 0
    for it in range(1, steps+1):
        net.train()
        clean = augment(training, batch)
        y = degrade(clean, torch.randn_like(clean), float(rng.choice([1., 1.65, 2.3])),
                    float(rng.choice([.5, .75, 1.])), rng.uniform(0., .022))
        t = torch.rand(batch, 1, 1, 1, device=device)
        r = (clean-y)/SCALE
        xt = diffuse(r, torch.randn_like(r), t)
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=device == "cuda"):
            loss = F.mse_loss(net(xt, y, t), r)
        scaler.scale(loss).backward()
        scaler.step(optim)
        scaler.update()
        sched.step()
        loss_sum += loss.detach()
        if it % 250 == 0 or it == steps or it == 50:
            net.eval()
            with torch.no_grad():
                pred = torch.cat([restore(net, v, z)[0] for v, z in
                                  zip(yv.split(16), zv.split(16, 1))])
                mse = F.mse_loss(pred, val).item()
                rows.append(dict(step=it, loss=loss_sum.item()/(it-last),
                                 val_input_psnr=-10*math.log10(F.mse_loss(yv, val).item()),
                                 val_psnr=-10*math.log10(mse), seconds=time.time()-start))
                if mse < best:
                    torch.save(net.state_dict(), OUT / "best.pt")
                    best = mse
                with (OUT / "training.csv").open("w", newline="") as stream:
                    wr = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    wr.writeheader()
                    wr.writerows(rows)
                print(rows[-1], flush=True)
                loss_sum.zero_()
                last = it
    (OUT/"config.json").write_text(json.dumps(dict(seed=SEED, batch=batch, steps=steps,
        train_patches=len(training), val_patches=len(val), parameters=sum(
            p.numel() for p in net.parameters()), best=max(rows, key=lambda x: x["val_psnr"]),
        torch=str(torch.__version__), device=device), indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--device", default=DEVICE)
    train(**vars(parser.parse_args()))
