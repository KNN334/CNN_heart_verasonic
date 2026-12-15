"""Source-only structural residual enhancement, with no target-domain fitting.

Image gradients are not a perfect separation of anatomy from speckle.
This is an experimental regularized enhancement model, not a resolution proof.
"""

import gzip
import hashlib
import json
from pathlib import Path
import re
import struct

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .rf import sha256


def source_manifest(root, seed=20261215):
    """Both source views of each patient stay in the same patient-level split."""
    root = Path(root).resolve()
    folders = sorted(p for p in root.iterdir() if p.is_dir() and re.fullmatch(r"patient\d{4}", p.name))
    if len(folders) < 10:
        raise ValueError("At least 10 complete CAMUS patients required for patient-level splits")
    records = []
    for folder in folders:
        for view, token in (("A2C", "2CH"), ("A4C", "4CH")):
            file = folder / f"{folder.name}_{token}_half_sequence.nii.gz"
            if not file.is_file() or root not in file.resolve().parents:
                raise FileNotFoundError("Incomplete source views for " + folder.name + " " + view)
            records.append(dict(patient=folder.name, view=view,
                                relative_path=file.relative_to(root).as_posix(), sha256=sha256(file)))
    names = np.array([p.name for p in folders])
    permuted = np.random.default_rng(seed).permutation(names)
    nt, nv = int(.8 * len(names)), max(1, int(.1 * len(names)))
    split = {name: ("train" if i < nt else "validation" if i < nt + nv else "test")
             for i, name in enumerate(permuted)}
    for item in records:
        item["split"] = split[item["patient"]]
    result = dict(source="CAMUS", views=["A2C", "A4C"], split_unit="patient",
                  seed=seed, records=records, target_data_used=False)
    result["manifest_sha256"] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    return result


def read_camus_image(path):
    """Scalar NIfTI-1 source image only, preserving stored frame orientation."""
    with gzip.open(path, "rb") as stream:
        header = stream.read(352)
        if len(header) != 352 or header[344:348] != b"n+1\0":
            raise ValueError("Expected single-file NIfTI-1")
        endian = "<" if struct.unpack_from("<i", header)[0] == 348 else ">"
        dims = struct.unpack_from(endian + "8h", header, 40)
        if dims[0] not in (3, 4) or (dims[0] == 4 and dims[3] != 1):
            raise ValueError("Expected CAMUS [width,height,frames] or [width,height,1,frames]")
        code = struct.unpack_from(endian + "h", header, 70)[0]
        types = {2: "u1", 4: "i2", 8: "i4", 16: "f4", 64: "f8", 512: "u2"}
        if code not in types:
            raise ValueError("Unsupported source image type")
        dtype = np.dtype(endian + types[code])
        offset, slope, intercept = struct.unpack_from(endian + "3f", header, 108)
        w, h, t = dims[1], dims[2], dims[dims[0]]
        if min(w, h, t) <= 0 or w * h * t > 250_000_000 or offset < 352 or not float(offset).is_integer():
            raise ValueError("Invalid NIfTI dimensions or offset")
        stream.seek(int(offset))
        raw = stream.read()
        if len(raw) != w * h * t * dtype.itemsize:
            raise ValueError("Source image payload mismatch")
        image = np.frombuffer(raw, dtype=dtype).reshape(t, h, w).astype(np.float32)
        if np.isfinite(slope) and slope != 0:
            image = image * slope + intercept
        if not np.isfinite(image).all() or image.min() < 0 or image.max() > 255:
            raise ValueError("Expected stored CAMUS display image in [0,255]")
        return image / 255


def smooth(x, sigma_x=1.5, sigma_z=None):
    sigma_z = sigma_x if sigma_z is None else sigma_z
    def kernel(sigma, horizontal):
        radius = int(np.ceil(3 * sigma))
        a = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
        g = torch.exp(-.5 * (a / sigma).square())
        g = g / g.sum()
        return g.reshape(1, 1, 1, -1) if horizontal else g.reshape(1, 1, -1, 1)
    kx, kz = kernel(sigma_x, True), kernel(sigma_z, False)
    c = x.shape[1]
    a = F.conv2d(F.pad(x, (kx.shape[-1] // 2,) * 2 + (0, 0), mode="replicate"), kx.expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(a, (0, 0) + (kz.shape[-2] // 2,) * 2, mode="replicate"), kz.expand(c, 1, -1, 1), groups=c)


def derivatives(x):
    return torch.cat((F.pad(x[..., 1:] - x[..., :-1], (0, 1)),
                      F.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))), dim=1)


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(4, b), nn.SiLU(),
                         nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(4, b), nn.SiLU())


class EdgeResidual(nn.Module):
    """Predict edge-flux coefficients from smoothed directional derivatives.

    Divergence of zero-boundary flux preserves the mean before final clipping.
    The per-image residual bound and all settings are source-fixed.
    """
    def __init__(self, residual_bound=.03):
        super().__init__()
        self.residual_bound = residual_bound
        self.enc = block(2, 16)
        self.deep = block(16, 32)
        self.dec = block(48, 16)
        self.out = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        base = smooth(x)
        edge = derivatives(base)
        e = self.enc(edge)
        f = self.deep(F.avg_pool2d(e, 2))
        d = self.dec(torch.cat((e, F.interpolate(f, size=e.shape[-2:], mode="bilinear", align_corners=False)), dim=1))
        coefficient = torch.tanh(self.out(d))
        flux_x = coefficient[..., :-1] * (base[..., 1:] - base[..., :-1])
        flux_z = coefficient[..., :-1, :] * (base[..., 1:, :] - base[..., :-1, :])
        divergence = (F.pad(flux_x, (0, 1)) - F.pad(flux_x, (1, 0)) +
                      F.pad(flux_z, (0, 0, 0, 1)) - F.pad(flux_z, (0, 0, 1, 0)))
        residual = -divergence
        scale = (residual.abs().amax(dim=(1, 2, 3), keepdim=True) / self.residual_bound).clamp_min(1)
        residual = residual / scale
        return (x + residual).clamp(0, 1), F.adaptive_avg_pool2d(f, 1).flatten(1), residual


def degrade(y, generator):
    """Source random anisotropic blur and nuisance noise, no target fitting."""
    rand = lambda: float(torch.rand((), generator=generator))
    blurred = smooth(y, .6 + 2.4 * rand(), .4 + 1.6 * rand())
    noise = torch.randn(y.shape, generator=generator).to(y.device)
    speckle = torch.randn(y.shape, generator=generator).to(y.device)
    return (blurred + noise * (.01 * rand()) + blurred * speckle * (.04 * rand())).clamp(0, 1)


def edge_loss(a, b):
    return sum(F.l1_loss(derivatives(smooth(a, sigma)), derivatives(smooth(b, sigma)))
               for sigma in (1.5, 3.0)) / 2


def losses(model, y, generator):
    x1, x2 = degrade(y, generator), degrade(y, generator)
    output, f1, residual = model(x1)
    _, f2, _ = model(x2)
    identity, _, _ = model(y)
    edge = edge_loss(output, y)
    inv = F.mse_loss(F.normalize(f1, dim=1), F.normalize(f2, dim=1))
    identity = F.l1_loss(identity, y)
    regularity = residual.square().mean()
    total = edge + .1 * inv + .1 * identity + .01 * regularity
    return total, dict(edge=edge, invariance=inv, identity=identity, residual=regularity)
