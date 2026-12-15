"""Temporal agreement of frozen DG predictions, without anatomical reference.

All methods share the 31-angle motion grid. A consistent wrong contour can
score well. This is a diagnostic, not a measurement of segmentation accuracy.
"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

METHODS = ("comp31", "diffusion", "dg", "rf", "temporal", "full")
OUT = Path("results/constrained")


def mapping(grid, sector):
    """Convert align_corners=False grid to nearest-neighbour label indices."""
    h,w = sector.shape
    if grid.shape != (h,w,2) or not np.isfinite(grid).all():
        raise ValueError("Incompatible sampling grid")
    x = np.floor((grid[...,0]+1)*(w/2)).astype(int)
    z = np.floor((grid[...,1]+1)*(h/2)).astype(int)
    inside = (x>=0)&(x<w)&(z>=0)&(z<h)
    index = (z.clip(0,h-1), x.clip(0,w-1))
    common = sector & inside & sector[index]
    return index, common


def agreement(a, b, valid, spacing):
    """IoU and pooled bidirectional 95th percentile of boundary distances."""
    count = np.count_nonzero((a | b) & valid)
    iou = np.count_nonzero(a & b & valid)/count if count else None
    # Extract borders before cropping. Reject samples touching the invalid set.
    interior = ndi.binary_erosion(valid)
    def border(m):
        return np.argwhere((m ^ ndi.binary_erosion(m)) & interior)
    p, q = border(a), border(b)
    if not len(p) or not len(q):
        return iou, None
    d = np.r_[cKDTree(p).query(q)[0], cKDTree(q).query(p)[0]]
    return iou, float(np.percentile(d,95)*spacing)


def sequence(label):
    src = Path("results/segmentation_inputs")/label
    meta = json.loads((src/"grid.json").read_text(encoding="utf8"))
    sx, sz = meta["spacing_xz_mm"]
    with Image.open(src/"sector.png") as im:
        sector = np.asarray(im)>0
    with np.load(OUT/label/"probe.npz") as data:
        masks = {m:data["dg_"+m] for m in METHODS}
    with np.load(OUT/label/"motion.npz") as data:
        grid = data["grid"]
    shape = (meta["frames"], *sector.shape)
    if (sx != sz or sx<=0 or grid.shape != (shape[0],2,*shape[1:],2)
            or any(v.shape != shape or v.dtype != bool for v in masks.values())):
        raise ValueError("Expected matched binary masks on an isotropic grid")
    for t in range(shape[0]-1):
        index, valid = mapping(grid[t,1], sector)
        for m, seq in masks.items():
            a,b = seq[t:t+2]
            raw_iou, raw_dist = agreement(a,b,valid,sx)
            iou, dist = agreement(a,b[index],valid,sx)
            yield dict(scan=label,method=m,frame=t+1,next_frame=t+2,
                       valid_px=int(valid.sum()),raw_iou=raw_iou,
                       raw_boundary95_mm=raw_dist,warped_iou=iou,warped_boundary95_mm=dist)


def main():
    rows = [r for i in (1,2,3) for r in sequence(f"A4C-{i:02d}")]
    with (OUT/"contour_pairs.csv").open("w",newline="",encoding="utf8") as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for m in METHODS:
        for key in ("raw_iou","raw_boundary95_mm","warped_iou","warped_boundary95_mm"):
            vals = [r[key] for r in rows if r["method"]==m and r[key] is not None]
            print(m,key,len(vals),np.mean(vals) if vals else None)


if __name__=="__main__":
    main()
