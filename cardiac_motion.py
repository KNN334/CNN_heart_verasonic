"""Bidirectional diffusion guidance from the unenhanced 31-angle cine.

Fields are in the target frame and sample a neighbouring source frame.
The last grid dimension is (x,z), normalized for align_corners=False.
No use of generated images, segmentation masks or cardiac phase labels.
"""
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.registration import optical_flow_ilk
import torch
from torch.nn import functional as F


def _sample(a, coords):
    return ndi.map_coordinates(a, coords, order=1, mode="constant", cval=0.)


def _normalize(zx, h, w):
    z, x = zx
    return np.stack([(x+.5)*(2./w)-1., (z+.5)*(2./h)-1.], axis=-1)


def _confidence(target, source, u, v, pixel, interior):
    """Round-trip error in pixels, local RMS contrast error and texture support."""
    q = pixel+u
    closure = np.hypot(u[0]+_sample(v[0], q), u[1]+_sample(v[1], q))
    err2 = ndi.uniform_filter((target-_sample(source, q))**2, size=5).clip(min=0.)
    local_var = ndi.uniform_filter(target**2, 9)-ndi.uniform_filter(target, 9)**2
    texture = np.sqrt(np.maximum(local_var, 0.))/.03
    valid = ((interior > 0) & (_sample(interior, q) > .999)
             & (closure < 3.) & (err2 < .16**2))
    w = valid * np.minimum(1., texture) * np.exp(-.5*((closure/1.5)**2 + err2/.07**2))
    return _normalize(q, *target.shape), w


def estimate(images, mask):
    """Return float32 grid [T,2,H,W,2] and weight [T,2,H,W], previous then next.

    Input is a complete sequence on one display grid, with one shared field of
    view. Endpoint slots with no corresponding neighbour get zero weight.
    """
    images = np.asarray(images, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if (images.ndim != 3 or images.shape[1:] != mask.shape or min(images.shape) == 0
            or not np.isfinite(images).all() or images.min() < 0 or images.max() > 1):
        raise ValueError("Expected [T,H,W] normalized images with a common [H,W] mask")
    count, h, w = images.shape
    pixel = np.indices((h,w), dtype=np.float32)
    weight = np.zeros((count,2,h,w), np.float32)
    grid = np.empty(weight.shape+(2,), np.float32)
    grid[:] = _normalize(pixel,h,w)
    interior = ndi.binary_erosion(mask, iterations=3).astype(np.float32)
    blurred = ndi.gaussian_filter(images*mask, sigma=(0,.45,.45))

    def pair(t):
        a, b = blurred[t:t+2]
        u = optical_flow_ilk(a, b, radius=6, num_warp=5)
        v = optical_flow_ilk(b, a, radius=6, num_warp=5)
        if not np.isfinite(u).all() or not np.isfinite(v).all():
            raise ValueError("Nonfinite optical flow")
        f, g = images[t:t+2]
        grid[t,1], weight[t,1] = _confidence(f,g,u,v,pixel,interior)
        grid[t+1,0], weight[t+1,0] = _confidence(g,f,v,u,pixel,interior)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(pair, range(count-1)))
    return dict(grid=grid, weight=weight)


def temporal_update(r, grid, weight, strength=1.):
    """Fuse one DDIM clean-residual prediction per frame, all frames in order.

    A neighbour is sampled from the original tensor in this step. Updating it
    in place would make estimates depend on traversal direction.
    """
    if (r.ndim != 4 or r.shape[1] != 1 or not r.is_floating_point()
            or weight.shape != (len(r),2,*r.shape[2:]) or grid.shape != (*weight.shape,2)
            or not (grid.device == weight.device == r.device)):
        raise ValueError("Expected matching residuals and motion fields on the same device")
    if not math.isfinite(strength) or strength < 0.:
        raise ValueError("Fusion strength must be finite and nonnegative")
    if len(r) < 2 or strength == 0.:
        return r
    dtype = torch.float64 if r.dtype == torch.float64 else torch.float32
    result = r.to(dtype)
    num = result.clone()
    den = torch.ones_like(num)
    for slot, dst, src in [(0, slice(1,None), slice(None,-1)),
                           (1, slice(None,-1), slice(1,None))]:
        moved = F.grid_sample(result[src], grid[dst,slot].to(dtype),
                              mode="bilinear", align_corners=False)
        w = strength*weight[dst,slot:slot+1].to(dtype)
        num[dst] += moved*w
        den[dst] += w
    return (num/den).to(r.dtype)


def checks(images, mask, grid, weight):
    """Report registration consistency on the input itself, not tissue accuracy."""
    h, w = mask.shape
    before, after, trust = [], [], []
    for i in range(len(images)-1):
        x, z = np.moveaxis(grid[i,1], -1, 0)
        q = np.stack([(z+1)*(h/2)-.5, (x+1)*(w/2)-.5])
        valid = mask & (_sample(mask.astype(np.float32), q)>.999)
        if not valid.any():
            raise ValueError("No shared field of view")
        target, source = images[i:i+2]
        before.append(abs(target-source)[valid].mean()*255.)
        after.append(abs(target-_sample(source,q))[valid].mean()*255.)
        trust.append(weight[i,1][mask].mean())
    return float(np.mean(before)), float(np.mean(after)), float(np.mean(trust))


def main():
    from diffusion_measured import INPUT, read_frames
    for n in range(1,4):
        label = f"A4C-{n:02d}"
        frames, mask = read_frames(INPUT/label)
        images = frames.astype(np.float32)/255.
        cache = estimate(images, mask)
        out = Path("results/constrained")/label
        out.mkdir(parents=True, exist_ok=True)
        tmp = out/"motion.pending.npz"
        np.savez(tmp, **cache)
        tmp.replace(out/"motion.npz")
        print(label, "mean unwarped/warped gray error and confidence",
              checks(images,mask,**cache), flush=True)


if __name__ == "__main__":
    main()
