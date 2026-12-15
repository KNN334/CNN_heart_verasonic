"""Local-only overlay quality control for a frozen CAMUS probe on unlabelled scans.

These outputs are predictions under a domain shift. They must never be used
as anatomical ground truth for the PCA or image quality experiments.
"""
import csv

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch

from diffusion_measured import DEVICE, INPUT, OUT, read_frames
from lv_probe import get_probe, predict


def component_stats(mask):
    """Count 8-connected components containing >=5% of predicted foreground."""
    labels, _ = ndi.label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())[1:]
    if not len(sizes):
        return 0, 0., 0
    return int(sizes.sum()), float(sizes.max()/sizes.sum()), int((sizes>=.05*sizes.sum()).sum())


def main():
    net = get_probe()
    rows = []
    for n in (1, 2, 3):
        name = f"A4C-{n:02d}"
        x, _ = read_frames(INPUT/name)
        y = np.stack([np.asarray(Image.open(OUT/name/"diffusion"/f"{i:02d}.png"))
                      for i in range(1, len(x)+1)])
        if x.shape != y.shape:
            raise ValueError("Image geometry mismatch")
        masks = {}
        for method, images in (("comp31", x), ("diffusion", y)):
            batch = torch.tensor(images, device=DEVICE, dtype=torch.float32)[:, None]/255.
            pred = predict(net, batch)
            masks[method] = pred
            for j, mask in enumerate(pred):
                size, fraction, parts = component_stats(mask)
                rows.append(dict(scan=name, method=method, frame=j+1, foreground_px=size,
                                 largest_fraction=fraction, major_components=parts))
            print(name, method, "disconnected frames",
                  sum(r["major_components"]>1 for r in rows[-len(images):]))
        np.savez_compressed(OUT/name/"unverified_predictions.npz", **masks)
    with (OUT/"probe_qc.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
