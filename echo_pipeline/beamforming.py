"""Full-angle diverging-wave DAS/CF/DCF/JCF on a common polar grid."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import savemat
from scipy.signal import hilbert
import torch

from . import PROTOCOL_VERSION
from .coherence import REFERENCES, angle_output, combine, require_method
from .rf import read


def polar_grid(m):
    """Engineering grid, derived from wavelength and angular acquisition spacing.

    Radial step is half a wavelength. Angular step is one quarter of the
    minimum nonzero steering increment. Neither is a resolution claim.
    """
    wl = m["c_mm_us"] / m["fc_mhz"]
    dr = wl / 2
    angles = np.unique(np.round(m["steer_deg"], 8))
    da = float(np.min(np.diff(angles))) / 4
    r = m["radius_mm"] + np.arange(m["start_depth_mm"], m["end_depth_mm"] + dr / 2, dr)
    count = int(np.ceil(m["sector_deg"] / da)) + 1
    theta = np.linspace(m["theta_min_deg"], m["theta_min_deg"] + m["sector_deg"], count)
    rr, tt = np.meshgrid(r, np.radians(theta), indexing="ij")
    return r, theta, rr * np.sin(tt), rr * np.cos(tt) - m["radius_mm"]


@torch.no_grad()
def reconstruct(frame, m, x, z, methods=("DAS", "CF", "DCF", "JCF"), device="cpu", block_size=2048,
                factors=None):
    for method in methods:
        require_method(method)
    if frame.shape != (m["transmissions"], m["receivers"], m["samples_per_angle"]):
        raise ValueError("RF axes disagree with metadata")
    if m["transmissions"] != 31:
        raise ValueError("Current experiment requires the complete 31-transmission frame")
    n_samples = frame.shape[-1]
    times = np.arange(n_samples) / m["fs_mhz"]
    # Interpolate the narrowband complex envelope, then restore propagation phase.
    base = hilbert(frame.astype(np.float32), axis=-1) * np.exp(-2j * np.pi * m["fd_mhz"] * times)
    base = torch.as_tensor(base, dtype=torch.complex64, device=device)
    tensor = lambda value: torch.as_tensor(value, dtype=torch.float32, device=device)
    source = tensor(m["virtual_xz_mm"])
    elements = tensor(m["element_xyz_mm"])[:, 0]
    offset = tensor(m["offsets_mm"])
    xx, zz = np.asarray(x).ravel(), np.asarray(z).ravel()
    result = {key: np.zeros(len(xx), dtype=np.complex64) for key in methods}
    valid = np.zeros(len(xx), dtype=bool)
    angular = [method for method in methods if method in ("CF", "DCF")]
    # Keep only the per-angle receive means across blocks. DCF uses one
    # normalization for all supported pixels, independently of block size.
    if angular:
        y = torch.empty((31, len(xx)), dtype=base.dtype, device=device)
    for start in range(0, len(xx), block_size):
        end = min(start + block_size, len(xx))
        xp, zp = tensor(xx[start:end]), tensor(zz[start:end])
        tx = torch.hypot(xp[None] - source[:, 0, None], zp[None] - source[:, 1, None]) - offset[:, None]
        rx = torch.hypot(xp[None] - elements[:, None], zp[None])
        sample = (tx[:, None] + rx[None] + m["peak_mm"]) * (m["fs_mhz"] / m["c_mm_us"])
        supported = ((sample >= 0) & (sample < n_samples - 1)).all(dim=(0, 1)) & (zp >= 0)
        lo = sample.floor().long().clamp(0, n_samples - 2)
        frac = sample - sample.floor()
        left = torch.gather(base, -1, lo)
        right = torch.gather(base, -1, lo + 1)
        aligned = (left + frac * (right - left)) * torch.exp(2j * np.pi * m["fd_mhz"] / m["fs_mhz"] * sample)
        if angular:
            y[:, start:end] = aligned.mean(1)
        for method in methods:
            if method in angular:
                continue
            block = {} if factors is not None else None
            value = combine(aligned, method, block)
            if block:
                for name, factor in block.items():
                    dest = factors.setdefault(method, {})
                    if name not in dest:
                        dest[name] = np.empty((len(factor), len(xx)), np.float32)
                    dest[name][:, start:end] = torch.where(supported, factor, 0).cpu().numpy()
            result[method][start:end] = torch.where(supported, value, 0).cpu().numpy()
        valid[start:end] = supported.cpu().numpy()
    for method in angular:
        maps = {} if factors is not None else None
        result[method] = angle_output(y, method, m.get("steer_deg"),
                                      torch.as_tensor(valid, device=device), maps).cpu().numpy()
        if maps:
            factors[method] = {k: v.cpu().numpy() for k, v in maps.items()}
    return {key: value.reshape(np.shape(x)) for key, value in result.items()}, valid.reshape(np.shape(x))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--methods", nargs="+", default=["DAS", "CF", "DCF", "JCF"])
    parser.add_argument("--frames", type=int, default=None, help="Explicit smoke-test limit, omitted runs all stored frames")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    for method in args.methods:
        require_method(method)
    rf, meta = read(args.input)
    r, theta, x, z = polar_grid(meta)
    if args.frames is not None and not 1 <= args.frames <= len(rf):
        raise ValueError("Frame limit must be within the stored frame count")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "run.json").write_text(json.dumps(dict(
        protocol=PROTOCOL_VERSION, metadata=meta, methods=args.methods, registry=REFERENCES,
        grid="dr=lambda/2, dtheta=min_TX_increment/4, sector_from_P",
        frame_limit=args.frames, experiment="31_angle_only",
        application="diverging_wave_extension", method_selection="pending_four_method_validation"), indent=2), encoding="utf-8")
    for index, frame in enumerate(rf[:args.frames]):
        factors = {}
        results, valid = reconstruct(frame, meta, x, z, args.methods, args.device, factors=factors)
        for method, iq in results.items():
            folder = args.output_dir / method
            folder.mkdir(exist_ok=True)
            savemat(folder / f"frame_{index + 1:04d}.mat", dict(
                iq=iq, envelope=np.abs(iq), valid=valid.astype(np.uint8),
                radius_mm=r, theta_deg=theta, apex_depth_mm=meta["radius_mm"],
                sound_speed_m_s=meta["c_mm_us"] * 1000,
                transmit_indices=np.arange(1, 32), transmit_angles_deg=meta["steer_deg"],
                combination={"DAS": "uniform complex mean", "CF": "angle-domain CF (Wang 2019 Eq. 5-6)",
                             "DCF": "dynamic angle-domain CF (Wang 2019 Eq. 12-16)",
                             "JCF": "outer product before complex mean"}[method],
                complex_mean_angle_weights=np.full(len(meta["steer_deg"]), 1. / len(meta["steer_deg"])),
                method=method, **{k: v.reshape(v.shape[:-1] + x.shape) for k, v in factors.get(method, {}).items()},
                input_sha256=meta["input_sha256"], frame=index + 1,
                protocol=PROTOCOL_VERSION))
        print("Saved full-angle frame", index + 1, "valid fraction", valid.mean(), flush=True)


if __name__ == "__main__":
    main()
