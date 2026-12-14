"""Static on-axis point responses for the local 64-element acquisition geometry.

Run with python psf_benchmark.py. All RF is generated in memory. This ideal
virtual-source model assumes constant path gains, homogeneous sound speed and
a Gaussian pulse at the nominal bandwidth. It omits attenuation, electronic
noise, tissue, transducer directivity and finite-aperture transmit diffraction.
For two points we sum the RF before applying nonlinear coherence weighting.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
import torch

from beamform import C, DAS, ROOT


DEPTHS = np.array([40., 70., 100., 120.])
METHODS = ("standard", "comp31", "cf31", "soft31")
AXIAL = np.arange(-600, 601) * .005  # mm relative to the point
LATERAL = np.arange(-1800, 1801) * .01
LEVEL = 10. ** (-6. / 20.)


def geometry():
    """Acquisition parameters in mm, us and MHz, independent of patient files."""
    elem = (np.arange(64) - 31.5) * .254
    degrees = np.r_[np.arange(-30, 31, 4), np.arange(28, -29, -4)]
    steer = np.deg2rad(degrees)
    select = np.array([np.flatnonzero(degrees == d)[0] for d in (-20, 0, 20)])
    focus = -64 * .254 / 2
    xs, zs = focus * np.sin(steer), focus * np.cos(steer)
    offsets = np.hypot(elem - xs[:, None], zs[:, None]).min(axis=1)
    return dict(elem=elem, steer=steer, xs=xs, zs=zs, offsets=offsets, select=select,
                fc=2.8, bandwidth=3.78 - 1.82, fs=125 / 11, fd=125 / 44,
                peak_mm=2.2736 * C / 2.8, samples=2304)


def point_rf(m, depth_mm, lateral_mm=0.):
    """Real RF for one stationary point, sampled at the receiver rate.

    Treat the nominal bandwidth as the full -6 dB pulse-echo amplitude
    bandwidth. The Fourier envelope of a Gaussian is exp(-2*pi^2*sigma^2*f^2).
    """
    tx = np.hypot(m["xs"]-lateral_mm, depth_mm - m["zs"]) - m["offsets"]
    rx = np.hypot(m["elem"]-lateral_mm, depth_mm)
    arrival = (tx[:, None] + rx + m["peak_mm"]) / C
    sigma = np.sqrt(-2 * np.log(LEVEL)) / (np.pi * m["bandwidth"])
    t = np.arange(m["samples"]) / m["fs"] - arrival[..., None]
    pulse = np.cos(2 * np.pi * m["fc"] * t) * np.exp(-.5 * (t / sigma) ** 2)
    return pulse.astype(np.float32)


def compound(iq, select):
    """DAS has restored propagation phase. Static targets have zero motion phase."""
    total = iq.sum(axis=0)
    power = len(iq) * np.sum(np.abs(iq) ** 2, axis=0)
    cf = np.abs(total) ** 2 / (power + 1e-12)
    mean = total / len(iq)
    weighted = mean * np.sqrt(np.clip(cf, 0., 1.))
    return np.stack([iq[select].mean(axis=0), mean, weighted, .5*(mean+weighted)])


def profiles(m, depth_mm, device="cpu", axial=AXIAL, lateral=LATERAL, edge=0.):
    """Evaluate both cuts directly in Cartesian space, without scan conversion."""
    x = np.r_[np.zeros_like(axial), lateral]
    z = depth_mm + np.r_[axial, np.zeros_like(lateral)]
    iq = DAS(m, x, z, device=device, edge=edge)(point_rf(m, depth_mm))
    envelope = np.abs(compound(iq, m["select"]))
    cuts = np.split(envelope, [len(axial)], axis=1)
    if any(not np.isfinite(cut).all() or np.any(cut.max(axis=1) <= 0) for cut in cuts):
        raise ValueError("Invalid point response")
    return tuple(cut / cut.max(axis=1, keepdims=True) for cut in cuts)


def main_width(offsets, envelope):
    """Full width between the first -6 dB crossings around the global maximum."""
    peak = envelope.argmax()
    threshold = LEVEL * envelope[peak]
    left = np.flatnonzero(envelope[:peak] < threshold)
    right = np.flatnonzero(envelope[peak:] < threshold)
    if not len(left) or not len(right):
        raise ValueError("Profile does not bracket the main lobe")

    def crossing(i, j):
        t = (threshold - envelope[i]) / (envelope[j] - envelope[i])
        return offsets[i] + t * (offsets[j] - offsets[i])

    a, b = left[-1], peak + right[0]
    return crossing(b, b - 1) - crossing(a, a + 1)


def sidelobe_db(envelope):
    """Highest lateral sidelobe beyond the two minima bracketing the main peak.

    Ignore extrema with prominence under 0.0001 of peak amplitude. Return None
    if a bilateral boundary or a distinct sidelobe cannot be resolved.
    """
    y = envelope / envelope.max()
    peak = y.argmax()
    minima = find_peaks(-y, prominence=.0001)[0]
    left, right = minima[minima < peak], minima[minima > peak]
    if not len(left) or not len(right):
        return None
    peaks = find_peaks(y, prominence=.0001)[0]
    side = peaks[(peaks < left[-1]) | (peaks > right[0])]
    return 20 * np.log10(float(y[side].max())) if len(side) else None


def benchmark(out, device="cpu", edge=False):
    edge = .5 if edge else 0.
    if edge:
        out = out.parent/'aperture'
    m = geometry()
    axial, lateral = [np.stack(cuts) for cuts in zip(
        *(profiles(m, depth, device, edge=edge) for depth in DEPTHS))]
    rows = []
    for i, depth in enumerate(DEPTHS):
        for j, method in enumerate(METHODS):
            a, b = axial[i, j], lateral[i, j]
            rows.append(dict(depth_mm=depth, method=method,
                             axial_fwhm_mm=main_width(AXIAL, a),
                             lateral_fwhm_mm=main_width(LATERAL, b),
                             lateral_psl_db=sidelobe_db(b),
                             axial_peak_mm=AXIAL[a.argmax()],
                             lateral_peak_mm=LATERAL[b.argmax()]))
    out.mkdir(exist_ok=True, parents=True)
    with (out / "psf_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out / "psf_profiles.npz", depths_mm=DEPTHS, methods=METHODS,
                        axial_mm=AXIAL, lateral_mm=LATERAL, axial=axial, lateral=lateral)
    # Superpose real RF before nonlinear processing. Report the first tested
    # spacing with a 6 dB central valley and bilateral peaks near the targets.
    trials = []
    for depth in DEPTHS:
        x = np.arange(-600,601)*.02
        das = DAS(m, x, np.full_like(x,depth), device=device, edge=edge)
        for sep in np.arange(10,101,2)/10:
            rf = point_rf(m, depth, -sep/2)+point_rf(m, depth, sep/2)
            envelopes = abs(compound(das(rf),m["select"]))
            for name, env in zip(METHODS, envelopes):
                left, right = [env[np.abs(x-sign*sep/2)<=sep*.25].max() for sign in (-1,1)]
                dip = 20*np.log10(max(float(env[len(x)//2]),1.e-12)/min(left,right))
                trials.append(dict(depth_mm=depth, method=name, separation_mm=sep,
                                   center_db=dip, resolved=int(dip<=-6)))
    with (out / 'psf_two_points.csv').open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=list(trials[0]))
        writer.writeheader()
        writer.writerows(trials)
    print(f"Saved {len(rows)} static point responses in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "resolution")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--edge", action="store_true", help="Use edge emphasis 0.5 in sibling aperture directory")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    benchmark(**vars(parser.parse_args()))
