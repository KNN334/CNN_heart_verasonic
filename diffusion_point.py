"""Test the *displayed* two-point response at 100 mm after CAMUS processing.

Static point echoes are summed before 31-angle DAS. The same scalar gain is
used for all separations in each series, relative to a single point. This test
uses the original polar grid, scan conversion and 8-bit display quantization.
"""
import csv
import numpy as np
from scipy.ndimage import map_coordinates
import torch

from a4c_diffusion import DEVICE, OUT, SEED, get_net, restore, unsharp
from beamform import DAS, grid
from cine import coords, display
from diffusion_measured import as_image, feather
from psf_benchmark import geometry, main_width, point_rf

DEPTH = 100.
DX = .25
X = np.arange(-80., 80.01, DX)
Z = np.arange(0., 132.01, DX)
GAPS = np.arange(3., 9.01, DX)


def valley(db, gap):
    """Center minus the weaker peak in two search windows, in dB."""
    peaks = [db[abs(X-center)<=gap/4].max() for center in (-gap/2, gap/2)]
    return float(db[len(X)//2] - min(peaks))


def targets():
    m = geometry()
    r, th = grid(132.)
    x, z = np.meshgrid(X, Z)
    ij = coords((r, th), x, z)
    field = (np.hypot(x, z)>=r[0]) & (np.hypot(x, z)<=r[-1]) & (abs(np.arctan2(x, z))<=th[-1])
    das = DAS(m, r[:, None]*np.sin(th), r[:, None]*np.cos(th), device=DEVICE)
    for gap in [0., *GAPS]:
        rf = (point_rf(m, DEPTH) if not gap else
              point_rf(m, DEPTH, -gap/2) + point_rf(m, DEPTH, gap/2))
        env = np.abs(das(rf).mean(0))
        img = map_coordinates(env, ij, order=1)
        img[~field] = 0.
        yield gap, img, field


@torch.no_grad()
def main():
    net = get_net()
    rows = []
    for gap, img, field in targets():
        if not gap:
            peak = img.max()
            w = feather(field, DEVICE)
            noise = [torch.randn((2, 1, 1, *img.shape), device=DEVICE,
                       generator=torch.Generator(device=DEVICE).manual_seed(SEED+i))
                     for i in (1, 2, 3)]
        for level in (-6, -18):
            y = torch.tensor(display(img, peak * 10**(-level/20)), device=DEVICE)[None, None]/255.
            results = [("comp31", 0, y), ("unsharp", 0, unsharp(y))]
            results += [("diffusion", j, restore(net, y, z)[0]) for j, z in enumerate(noise, 1)]
            for method, draw, out in results:
                db = as_image((y + w*(out-y))[0, 0])[int(DEPTH/DX)].astype(float)*60./255-60.
                dip = valley(db, gap) if gap else None
                rows.append(dict(depth_mm=DEPTH, level_db=level, method=method,
                    noise_set=draw, gap_mm=gap, dip_db=dip,
                    resolved=int(dip<=-6.) if gap else None,
                    width_mm=None if gap else main_width(X, 10.**(db/20))))
    with (OUT/"points.csv").open("w", newline="") as fp:
        wr = csv.DictWriter(fp, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for base in [r for r in rows if not r["gap_mm"]]:
        hits = [r["gap_mm"] for r in rows if r["resolved"] and
                all(r[k]==base[k] for k in ("level_db","method","noise_set"))]
        print(base["level_db"], base["method"], base["noise_set"],
              "single width", round(base["width_mm"], 4), "first -6dB", min(hits, default=None))


if __name__ == "__main__":
    main()
