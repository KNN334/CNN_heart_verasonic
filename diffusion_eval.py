"""Patient-paired CAMUS 4CH end-frame evaluation. Run after training both networks.

The optional geometry arm uses privileged ED labels ONLY to test orientation.
The primary restoration and the frozen segmenter never use these labels.
"""
import csv

import numpy as np
from skimage.metrics import structural_similarity
import torch
from torch.nn import functional as F

from a4c_diffusion import DEVICE, OUT, SEED, cases, degrade, get_net, restore, unsharp
from lv_axis import fixed_transform
from lv_probe import boundary_scores, get_probe, predict

METHODS = ("native", "input", "unsharp", "diffusion", "pca_oracle")
METRICS = ("psnr_db", "ssim", "dice", "hd95_mm")


def synthetic(x, generator):
    # Replicate the last column for odd widths, then crop after lateral decimation.
    xp = F.pad(x, (0, x.shape[-1] % 2, 0, 0), mode="replicate")
    noise = torch.randn(xp.shape, generator=generator, device=x.device)
    return degrade(xp, noise)[..., :x.shape[-1]]


def fidelity(ref, out, roi):
    if not roi.any():
        raise ValueError("Missing evaluation region")
    mse = np.mean((ref[roi].astype(float)-out[roi])**2)
    _, score = structural_similarity(ref, out, data_range=1., win_size=7, full=True)
    return (-10.*np.log10(mse) if mse else None), float(score[roi].mean())


def candidate(net, y, seed):
    gen = torch.Generator(device=y.device).manual_seed(seed)
    z = torch.randn((2, 1, *y.shape[1:]), device=y.device, generator=gen)
    return restore(net, y, z.expand(-1, len(y), -1, -1, -1))[0]


def oracle(net, y, ed_mask, seed):
    # Rotate the condition, not the acquired signal. Bring only the change back.
    tx = fixed_transform(ed_mask.shape, (.308, .308), ed_mask, trusted=True)
    if tx.status != 'aligned':
        raise ValueError(f"Unusable ED label for the orientation experiment: {tx.status}")
    rot = torch.from_numpy(tx.apply(y[:, 0].cpu().numpy())).to(y.device)[:, None]
    change = candidate(net, rot, seed) - rot
    inv = tx.apply(change[:, 0].cpu().numpy(), inverse=True)
    return (y + torch.from_numpy(inv).to(y.device)[:, None]).clamp(0, 1)


def table(path, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    ids = sorted(set(r["case"] for r in rows))
    data = {(r["case"], r["phase"], r["method"]): r for r in rows}
    if len(data) != len(rows) or len(data) != 2*len(ids)*len(METHODS):
        raise ValueError("Expected one row per case, phase and method")
    rng = np.random.default_rng(SEED+100)
    idx = rng.integers(0, len(ids), size=(10000, len(ids)))
    stats = []
    for key in METRICS:
        def values(m):
            return np.array([np.mean([data[n, p, m][key] for p in ("ED", "ES")])
                             for n in ids], dtype=float)
        for method in METHODS:
            if key == "psnr_db" and method == "native":
                continue
            raw = values(method)
            if not np.isfinite(raw).all():
                raise ValueError(f"Nonfinite metric: {method}, {key}")
            ref = "diffusion" if method == "pca_oracle" else "input"
            d = raw-values(ref)
            lo, hi = np.percentile(d[idx].mean(axis=1), (2.5, 97.5))
            stats.append(dict(method=method, metric=key, cases=len(ids), mean=raw.mean(),
                              reference=ref, paired_delta=d.mean(), lo95=lo, hi95=hi,
                              improved=int(np.sum(d<0 if key == "hd95_mm" else d>0))))
    return stats


@torch.no_grad()
def run():
    net, probe = get_net(), get_probe()
    rows = []
    for n, images, labels, info in cases("test"):
        indices = [int(info[p])-1 for p in ("ED", "ES")]
        if indices[0] == indices[1] or not all(0 <= j < len(images) for j in indices):
            raise ValueError("Invalid phase indices")
        label = labels[indices]
        x = torch.as_tensor(images[indices], dtype=torch.float32, device=DEVICE)[:, None]/255
        seed = SEED+200+n
        y = synthetic(x, torch.Generator(device=DEVICE).manual_seed(seed))
        plain = candidate(net, y, seed+100)
        aligned = oracle(net, y, label[0] == 1, seed+100)
        methods = torch.stack([x, y, unsharp(y), plain, aligned])
        masks = predict(probe, methods.flatten(0, 1)).reshape(len(METHODS), 2, *x.shape[-2:])
        arr = methods[:, :, 0].cpu().numpy()
        for k, method in enumerate(METHODS):
            for j, phase in enumerate(("ED", "ES")):
                truth = label[j] == 1
                p, s = fidelity(arr[0, j], arr[k, j], truth | (label[j] == 2))
                d, h = boundary_scores(masks[k, j], truth)
                rows.append(dict(case=n, phase=phase, method=method, psnr_db=p, ssim=s,
                                 dice=d, hd95_mm=h, empty=int(not masks[k, j].any())))
        if n == 76:
            np.savez_compressed(OUT/"camus_local.npz", images=arr, masks=masks, lv=label==1)
        print("CAMUS", n, flush=True)
    table(OUT/"camus_test.csv", rows)
    stats = summarize(rows)
    table(OUT/"camus_summary.csv", stats)
    for r in stats:
        print(r["metric"], r["method"], round(r["mean"], 6), "change",
              *(round(r[k], 6) for k in ("paired_delta", "lo95", "hi95")))


if __name__ == "__main__":
    run()
