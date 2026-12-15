"""Apply a CAMUS research prior to the displayed comp31 grid without resampling it."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import torch

from a4c_diffusion import DEVICE, OUT, SEED, get_net, restore, unsharp

INPUT = Path("results/segmentation_inputs")


def as_image(t):
    return np.rint(t.detach().cpu().numpy().clip(0., 1.)*255).astype(np.uint8)


def feather(mask, device):
    # Don't allow the field of view boundary to become an enhanced structure.
    w = np.clip((distance_transform_edt(mask)-8.)/12., 0., 1.)
    return torch.tensor(w, device=device, dtype=torch.float32)


def read_frames(src):
    meta = json.loads((src/"grid.json").read_text(encoding="utf8"))
    if (meta["frames"] != 20 or meta["dynamic_range_db"] != 60 or
            not np.allclose(meta["spacing_xz_mm"], [.25, .25])):
        raise ValueError(f"Unexpected grid or dynamic range at {src}")
    mask = np.asarray(Image.open(src/"sector.png")) > 0
    images = np.stack([np.asarray(Image.open(src/"comp31"/f"{i:02d}.png"))
                       for i in range(1, 21)])
    if images.dtype != np.uint8 or images.shape[1:] != mask.shape or images.ndim != 3:
        raise ValueError("Expected matching 8-bit grayscale images and a sector mask")
    if images[:, ~mask].any():
        raise ValueError("Expected zero signal outside the sector")
    return images, mask


@torch.no_grad()
def main():
    net = get_net()
    stats = []
    for i in range(1, 4):
        name = f"A4C-{i:02d}"
        src, dest = INPUT/name, OUT/name
        images, mask = read_frames(src)
        w = feather(mask, DEVICE)
        gen = torch.Generator(device=DEVICE).manual_seed(SEED+i)
        # Fix both noise maps for the whole cine to avoid injecting fresh noise.
        z = torch.randn((2, 1, 1, *mask.shape), device=DEVICE, generator=gen)
        spread = []
        for j, frame in enumerate(images, start=1):
            y = torch.tensor(frame, device=DEVICE, dtype=torch.float32)[None, None]/255
            pred, sd = restore(net, y, z)
            spread.append((255*w*sd[0, 0]).cpu().numpy())
            for method, result in (("diffusion", pred), ("unsharp", unsharp(y))):
                folder = dest/method
                folder.mkdir(exist_ok=True, parents=True)
                out = as_image((y+w*(result-y))[0, 0])
                diff = np.abs(out.astype(float) - frame)[mask]
                if diff.max() > 12 or out[~mask].any():
                    raise ValueError("Output violates display constraints")
                Image.fromarray(out).save(folder/f"{j:02d}.png")
                stats.append(dict(series=name, frame=j, method=method,
                    mean_abs_gray=diff.mean(), p95_abs_gray=np.percentile(diff,95),
                    max_abs_gray=diff.max(), fraction_at_cap=(diff==12).mean(),
                    mean_draw_sd_gray=spread[-1][mask].mean() if method=="diffusion" else ""))
        np.save(dest/"draw_sd_gray.npy", np.stack(spread))
        print(name, "20 frames complete", flush=True)
    with (OUT/"changes.csv").open("w", newline="") as stream:
        wr = csv.DictWriter(stream, fieldnames=list(stats[0]))
        wr.writeheader()
        wr.writerows(stats)


if __name__ == "__main__":
    main()
