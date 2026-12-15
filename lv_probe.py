"""A separately trained CAMUS LV segmentation probe, frozen before restoration tests."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn
from torch.nn import functional as F

from a4c_diffusion import DEVICE, OUT, SEED, cases

N = 192


def pack(x, labels=False):
    """Fit the longer side to N. Preserve pixel aspect, pad symmetrically."""
    h, w = x.shape[-2:]
    m = max(h, w)
    t, l = (m-h)//2, (m-w)//2
    x = F.pad(x, (l, m-w-l, t, m-h-t))
    if labels:
        return F.interpolate(x, (N, N), mode="nearest-exact")
    return F.interpolate(x, (N, N), mode="bilinear", align_corners=False, antialias=True)


def unpack(x, shape):
    h, w = shape
    m = max(h, w)
    t, l = (m-h)//2, (m-w)//2
    return F.interpolate(x, (m, m), mode="bilinear", align_corners=False)[..., t:t+h, l:l+w]


def layer(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b),
                         nn.SiLU(), nn.Conv2d(b, b, 3, padding=1, bias=False),
                         nn.BatchNorm2d(b), nn.SiLU())


class LVNet(nn.Module):
    def __init__(self):
        super().__init__()
        widths = [1, 16, 24, 48, 80, 128]
        self.enc = nn.ModuleList(layer(a, b) for a, b in zip(widths, widths[1:]))
        self.dec = nn.ModuleList(layer(a+b, a) for a, b in
                                 reversed(list(zip(widths[1:], widths[2:]))))
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        x = ((x-.3)*4).contiguous(memory_format=torch.channels_last)
        skips = []
        for j, enc in enumerate(self.enc):
            if j:
                skips.append(x)
                x = F.max_pool2d(x, 2)
            x = enc(x)
        for dec, skip in zip(self.dec, reversed(skips)):
            x = dec(torch.cat([F.interpolate(x, scale_factor=2), skip], 1))
        return self.out(x).float()


def data(split, device):
    dataset = []
    for _, x, label, info in cases(split):
        if split != "train":
            idx = [int(info[p])-1 for p in ("ED", "ES")]
            x, label = x[idx], label[idx]
        a = pack(torch.tensor(x, device=device, dtype=torch.float32)[:, None]/255.)
        b = pack(torch.tensor(label == 1, device=device, dtype=torch.float32)[:, None], True)
        dataset.append(torch.cat((a, b), 1))
    return torch.cat(dataset)


def batch(data, size):
    device = data.device
    x = data[torch.randint(len(data), (size,), device=device)]
    angle, sc, tx, ty, gain, power = torch.rand(6, size, device=device)-.5
    angle = angle * math.pi/4
    s, c = angle.sin()*(1+.35*sc), angle.cos()*(1+.35*sc)
    theta = torch.stack((c, s, .24*tx, -s, c, .24*ty), 1).view(size, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    xy = F.grid_sample(x, grid, align_corners=False)
    im = xy[:, :1].clamp(0., 1.).pow(1+.6*power[:, None, None, None])
    return (im*(1+.45*gain[:, None, None, None])).clamp(0., 1.), xy[:, 1:]


def dice(p, truth):
    axes = (-1, -2)
    return (2*(p*truth).sum(axes)+1.e-6)/(p.sum(axes)+truth.sum(axes)+1.e-6)


def get_probe(device=DEVICE):
    probe = LVNet().to(device)
    probe.load_state_dict(torch.load(OUT/"lvnet.pt", map_location=device, weights_only=True))
    return probe.eval()


@torch.no_grad()
def predict(net, images):
    prob = net(pack(images)).sigmoid()
    return unpack(prob, images.shape[-2:])[:, 0].cpu().numpy() >= .5


def boundary_scores(pred, truth, spacing=.308):
    """Symmetric surface HD95, using pooled bidirectional point distances."""
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    if not truth.any():
        raise ValueError("An annotated reference mask is required")
    if not pred.any():
        return 0., float(np.hypot(*truth.shape) * spacing)
    p, q = pred ^ ndi.binary_erosion(pred), truth ^ ndi.binary_erosion(truth)
    d = np.r_[ndi.distance_transform_edt(~p)[q], ndi.distance_transform_edt(~q)[p]]
    return 2.*np.sum(pred & truth)/(pred.sum()+truth.sum()), np.percentile(d, 95)*spacing


def train(steps=1800, device=DEVICE):
    OUT.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(SEED+20)
    net = LVNet().to(device, memory_format=torch.channels_last)
    optim = torch.optim.AdamW(net.parameters(), lr=.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=.00008)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda", init_scale=1024)
    print("Packing CAMUS", flush=True)
    items, val = data("train", device), data("val", device)
    print(len(items), len(val), flush=True)
    best = -1.
    rows = []
    for it in range(1, steps+1):
        net.train()
        x, y = batch(items, 12)
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=device == "cuda"):
            logits = net(x)
            loss = F.binary_cross_entropy_with_logits(logits, y) + 1-dice(logits.sigmoid(), y).mean()
        scaler.scale(loss).backward()
        scaler.step(optim)
        scaler.update()
        sched.step()
        if it % 100 == 0 or it == steps:
            net.eval()
            with torch.no_grad():
                p = torch.cat([net(v[:, :1]) for v in val.split(10)])
                score = dice((p>=0).float(), val[:, 1:]).mean().item()
            if score > best:
                torch.save(net.state_dict(), OUT/"lvnet.pt")
                best = score
            rows.append(dict(step=it, val_dice_192=score))
            print(rows[-1], flush=True)
    with (OUT/"probe_training.csv").open("w", newline="") as stream:
        wr = csv.DictWriter(stream, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--device", default=DEVICE)
    train(**vars(parser.parse_args()))
