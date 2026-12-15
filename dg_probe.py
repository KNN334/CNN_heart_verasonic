"""Source-only LV domain generalization on CAMUS.

Share the original LVNet, patient split and geometric augmentation. Pair each
example with a second view from randomized display/acoustic perturbations and
penalize disagreement. No target measurements, target labels, test-time
updates or generated pseudo-labels are used to train/select this model.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from a4c_diffusion import DEVICE, SEED, cases
from lv_probe import LVNet, batch, boundary_scores, data, dice, get_probe, pack, predict, unpack

OUT = Path("results/constrained")


def normalize(x):
    """Scale each frame on the 192-square padded grid, keeping 0 at 0."""
    rms = x.square().mean((-2, -1), keepdim=True).sqrt()
    return (x*(.28/rms.clamp_min(.01)).clamp(.4, 3.)).clamp(0., 1.)


def style(x, generator=None):
    """Random style for images on the 192-square grid. Coordinates unchanged."""
    n, _, h, w = x.shape
    def uniform():
        return torch.rand((n, 1, 1, 1), device=x.device, generator=generator)
    def noise(width):
        a = torch.randn((n, 1, h, width), device=x.device, generator=generator)
        return F.interpolate(a, (h, w), mode="bilinear", align_corners=False)
    z = torch.linspace(-.5, .5, h, device=x.device)[None, None, :, None]
    u = torch.linspace(-.5, .5, w, device=x.device)[None, None, None, :]
    # Vary lateral and axial smoothing independently.
    x0 = F.avg_pool2d(x, (1, 7), stride=1, padding=(0, 3))
    x1 = torch.lerp(x, x0, uniform()*.95)
    x2 = torch.lerp(x1, F.avg_pool2d(x1, (3, 1), stride=1, padding=(1, 0)), uniform()*.7)
    # Randomized contrast, attenuation and localized shadow.
    d = (u + (.5-uniform())*.6 + z*(uniform()-.5)*.4)/(.035+.085*uniform())
    shade = 1 - .55*uniform()*(-.5*d.square()).exp()
    gain = (.65+.75*uniform())*((uniform()-.5)*2*z).exp()*shade
    y = x2.clamp_min(0.).pow(.6+.85*uniform())*gain
    # Approximation in display space, not a channel speckle simulation.
    y = y*(1.+.26*uniform()*noise(w//3)) + .045*uniform()*noise(w)
    return y.clamp(0., 1.)*(x2 > 0)


def objective(logits, truth):
    """Paired supervised BCE + soft Dice loss + symmetric consistency."""
    n = len(truth)
    if len(logits) != 2*n:
        raise ValueError("Expected two ordered views per training example")
    p = logits.sigmoid()
    y = torch.cat([truth, truth])
    bce = F.binary_cross_entropy_with_logits(logits, y)
    loss = bce + 1.-dice(p, y).mean()
    return loss + .25*(p[:n]-p[n:]).abs().mean()


@torch.no_grad()
def validation(net, images, masks):
    pred = torch.cat([net(normalize(v)) for v in images.split(6)])
    return dice((pred >= 0).float(), masks).mean().item()


def table(path, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def train(device=DEVICE, steps=1800):
    OUT.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(SEED+20)
    net = LVNet().to(device, memory_format=torch.channels_last)
    optim = torch.optim.AdamW(net.parameters(), lr=.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=.00008)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda", init_scale=1024)
    items, val = data("train", device), data("val", device)
    print("Training and validation frames", len(items), len(val), flush=True)
    alt = style(val[:, :1], torch.Generator(device=device).manual_seed(SEED+29))
    best, rows = -1., []
    for it in range(1, steps+1):
        net.train()
        x, y = batch(items, 6)
        both = normalize(torch.cat([x, style(x)]))
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=device == "cuda"):
            loss = objective(net(both), y)
        scaler.scale(loss).backward()
        scaler.step(optim)
        scaler.update()
        sched.step()
        if it % 100 == 0 or it == steps:
            net.eval()
            native = validation(net, val[:, :1], val[:, 1:])
            aug = validation(net, alt, val[:, 1:])
            score = (native+aug)/2
            if score > best:
                torch.save(net.state_dict(), OUT/"dg_probe.pt")
                best = score
            rows.append(dict(step=it, native_dice_192=native, style_dice_192=aug,
                             selection_dice=score))
            print(rows[-1], flush=True)
            table(OUT/"dg_probe_training.csv", rows)


def get_dg_probe(device=DEVICE):
    net = LVNet().to(device)
    net.load_state_dict(torch.load(OUT/"dg_probe.pt", map_location=device, weights_only=True))
    return net.eval()


@torch.no_grad()
def predict_dg(net, images):
    """Raw thresholded LV predictions in original coordinates, without cleanup."""
    if images.ndim != 4 or images.shape[1] != 1:
        raise ValueError("Expected [T,1,H,W] grayscale images")
    p = torch.cat([net(normalize(pack(a))).sigmoid() for a in images.split(6)])
    return unpack(p, images.shape[-2:])[:, 0].cpu().numpy() >= .5


def heldout_styles(images):
    """Two fixed, unseen synthetic display chains at original resolution.

    A stress test on CAMUS, not a simulator or identifier of any real device.
    Neither chain participates in checkpoint selection.
    """
    yield "native", images
    z = torch.linspace(0., 1., images.shape[-2], device=images.device)[None, None, :, None]
    # Log companding + 5-bit quantization and reduced gain.
    compact = torch.log1p(4.*images)/np.log(5.)
    yield "low_log5", torch.round(.50*compact*31.)/31.
    # Sinusoidal gain ripple + a 6-bit S-shaped display transfer curve.
    a = torch.sigmoid(8.*(images-.40))
    lut = (a-torch.sigmoid(images.new_tensor(-3.2)))/(
        torch.sigmoid(images.new_tensor(4.8))-torch.sigmoid(images.new_tensor(-3.2)))
    ripple = 1.+.28*torch.sin(5.*np.pi*z)
    yield "ripple_s6", torch.round((lut*ripple).clamp(0., 1.)*63.)/63.


def paired_summary(rows):
    """Pair within frame, average ED/ES, then resample patients."""
    index = {(r["case"], r["phase"], r["style"], r["model"]): r for r in rows}
    styles = sorted(set(r["style"] for r in rows))
    cases_ = sorted(set(r["case"] for r in rows))
    methods = ("baseline", "rms_only", "domain")
    if not rows or len(index) != len(rows) or len(rows) != 2*len(cases_)*len(styles)*len(methods):
        raise ValueError("Missing or duplicate style/model/phase evaluation")
    rng = np.random.default_rng(SEED+30)
    ids = rng.integers(0, len(cases_), (10000, len(cases_)))
    summary = []
    for name in styles:
        for metric in ("dice", "hd95_mm"):
            for model in methods:
                vals = np.array([np.mean([index[n, p, name, model][metric]
                                           for p in ("ED", "ES")]) for n in cases_])
                if model == "baseline":
                    ref = vals
                delta = vals-ref
                lo, hi = np.percentile(delta[ids].mean(axis=1), [2.5, 97.5])
                summary.append(dict(style=name, metric=metric, model=model, cases=len(cases_),
                                    mean=vals.mean(), delta_vs_baseline=delta.mean(),
                                    lo95=lo, hi95=hi,
                                    improved=int((delta>0 if metric=="dice" else delta<0).sum())))
    return summary


@torch.no_grad()
def evaluate(device=DEVICE):
    baseline, domain = get_probe(device), get_dg_probe(device)
    rows = []
    for n, images, labels, info in cases("test"):
        idx = [int(info[p])-1 for p in ("ED", "ES")]
        if min(idx)<0 or max(idx)>=len(images) or idx[0]==idx[1]:
            raise ValueError("Invalid ED or ES indices")
        x = torch.tensor(images[idx], device=device, dtype=torch.float32)[:, None]/255.
        for style_name, styled in heldout_styles(x):
            for model, net, inference in (("baseline", baseline, predict),
                                          ("rms_only", baseline, predict_dg),
                                          ("domain", domain, predict_dg)):
                masks = inference(net, styled)
                for j, phase in enumerate(("ED", "ES")):
                    d, h = boundary_scores(masks[j], labels[idx[j]]==1)
                    rows.append(dict(case=n, phase=phase, style=style_name, model=model,
                                     dice=d, hd95_mm=h, empty=int(not masks[j].any())))
        print("CAMUS test", n, flush=True)
    stats = paired_summary(rows)
    table(OUT/"dg_probe_test.csv", rows)
    table(OUT/"dg_probe_summary.csv", stats)
    for r in stats:
        print(r["style"], r["metric"], r["model"], round(r["mean"],5),
              "change", round(r["delta_vs_baseline"],5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--device", default=DEVICE, choices=["cpu", "cuda"])
    parser.add_argument("--evaluate", action="store_true",
                        help="Evaluate saved lv_probe and dg_probe weights on held-out patients")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.42)
    if args.evaluate:
        evaluate(args.device)
    else:
        train(args.device, args.steps)
