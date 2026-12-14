"""Texture autocorrelation and tracking agreement for dense polar IQ.

These metrics depend on tissue structure and processing. They do not measure
the physical point response or displacement error relative to ground truth.
Per-record tables stay local. The aggregate uses view-specific aliases.
"""
import argparse
import csv
import json
from collections import Counter

import numpy as np
from scipy import fft

from evaluate import Cartesian, OUT, save_csv
from tracking import track


ROOT = OUT / "resolution"
METHODS = ("standard", "comp31", "moco31", "cf31")
TRACKED = ("moco31", "cf31")
BANDS = ((45, 65), (65, 90), (90, 115))
ANGLE = np.deg2rad(25)
SIGMA_MM = 3.
COUNTS = ("moco31_vectors", "cf31_vectors", "common_vectors")
MOTION = ("mepd_mm", "moco31_ncc", "cf31_ncc")


def acf_width(lines, spacing):
    """Full width at the first 0.5 crossing of the normalized autocorrelation.

    Each row is a line along the measurement direction. FFTs are zero-padded
    to avoid wraparound. Dot products and overlapping energies are interpolated
    to common physical lags before pooling across rows. Stop at half the
    shortest line to retain at least 50% overlap in every line.
    """
    x = np.asarray(lines, dtype=np.float64)
    n = x.shape[1]
    pitch = np.broadcast_to(spacing, (len(x),))
    if not np.all(np.isfinite(x)) or np.any(pitch <= 0):
        raise ValueError("Nonfinite texture or invalid spacing")
    size = fft.next_fast_len(2*n - 1, real=True)
    spectrum = fft.rfft(x, n=size, axis=1)
    corr = fft.irfft(abs(spectrum)**2, n=size, axis=1)[:, :n]
    energy = np.pad(np.cumsum(x*x, axis=1), ((0, 0), (1, 0)))
    left = energy[:, :0:-1]
    right = energy[:, -1:] - energy[:, :-1]
    if np.ndim(spacing) == 0:
        lag_mm = np.arange(n//2 + 1) * spacing
        dot, a, b = [v[:, :len(lag_mm)].sum(0) for v in (corr, left, right)]
    else:
        lag_mm = np.arange(0., (n//2)*pitch.min(), .05)
        u = lag_mm[None, :] / pitch[:, None]
        i = u.astype(int)
        f = u - i
        row = np.arange(len(x))[:, None]
        dot, a, b = [((1-f)*v[row, i] + f*v[row, i+1]).sum(0)
                     for v in (corr, left, right)]
    denom = np.sqrt(a*b)
    acf = np.divide(dot, denom, out=np.full_like(dot, np.nan), where=denom > 0)
    hits = np.flatnonzero(acf <= .5)
    if not len(hits) or not hits[0] or not np.isfinite(acf[:hits[0]+1]).all():
        raise ValueError("Unresolved autocorrelation width")
    j = hits[0]
    t = (acf[j-1] - .5) / (acf[j-1] - acf[j])
    return 2 * (lag_mm[j-1] + t * (lag_mm[j] - lag_mm[j-1]))


def gain_db(reference, weighted):
    """Median CF/MoCo amplitude change in the lowest and highest MoCo quartiles."""
    use = reference > 0
    if not use.any():
        raise ValueError("Missing reference signal")
    x = reference[use].astype(float)
    low, high = np.quantile(x, [.25, .75])
    with np.errstate(divide="ignore"):
        change = 20 * np.log10(weighted[use]/x)
    return np.median(change[x <= low]), np.median(change[x >= high])


class Texture:
    """Gaussian background on the full sector, followed by fixed ROI cuts."""
    def __init__(self, radius, theta):
        self.dr, self.dt = (float((x[-1]-x[0])/(len(x)-1)) for x in (radius, theta))
        if (radius[0] <= 0 or radius[0] > BANDS[0][0] or radius[-1] < BANDS[-1][1]
                or theta[0] > -ANGLE or theta[-1] < ANGLE
                or any(not np.allclose(np.diff(x), step, rtol=.001)
                       for x, step in ((radius, self.dr), (theta, self.dt)))):
            raise ValueError("Expected uniform polar grid covering the fixed ROI")
        self.radius = radius
        self.cols = np.abs(theta) <= ANGLE
        # A Gaussian in the cosine transform domain reflects image edges.
        # The angular standard deviation varies with depth as sigma_mm / r.
        kr = np.pi*np.arange(len(radius)) / (len(radius)*self.dr)
        kt = np.pi*np.arange(len(theta)) / (len(theta)*self.dt)
        self.radial = np.exp(-.5 * (SIGMA_MM*kr[:, None])**2)
        self.angular = np.exp(-.5 * (SIGMA_MM*kt/radius[:, None])**2)

    def residual(self, envelope):
        a = np.asarray(envelope, dtype=float)
        low = fft.idct(fft.dct(a, axis=0) * self.radial, axis=0)
        low = fft.idct(fft.dct(low, axis=1) * self.angular, axis=1)
        return a - low

    def measure(self, frame, iq):
        env = {key: np.abs(iq[key]) for key in METHODS}
        env["soft31"] = .5*(env["moco31"]+env["cf31"])
        high = {key: self.residual(value) for key, value in env.items()}
        rows = []
        for lo, hi in BANDS:
            band = (self.radius >= lo) & (self.radius < hi)
            roi = np.ix_(band, self.cols)
            row = dict(frame=frame, depth_mm=f"{lo}-{hi}")
            for method in high:
                patch = high[method][roi]
                patch -= patch.mean()
                row[method+"_axial_mm"] = acf_width(patch.T, self.dr)
                row[method+"_lateral_mm"] = acf_width(patch, self.radius[band]*self.dt)
            row["weak_db"], row["strong_db"] = gain_db(env["moco31"][roi], env["cf31"][roi])
            row["soft_weak_db"], row["soft_strong_db"] = gain_db(env["moco31"][roi], env["soft31"][roi])
            rows.append(row)
        return rows


def agreement(frame_from, grid, earlier, later):
    """Use the same Cartesian sector and >=35 mm tracking mask as evaluate.py."""
    a, b = [track(earlier[k], later[k], grid.track_mask, grid.step) for k in TRACKED]
    valid_a, valid_b = np.isfinite(a["ncc"]), np.isfinite(b["ncc"])
    use = valid_a & valid_b
    row = dict(frame_from=frame_from, frame_to=frame_from+1,
               moco31_vectors=int(valid_a.sum()), cf31_vectors=int(valid_b.sum()),
               common_vectors=int(use.sum()))
    if use.any():
        dx, dz = [a[k][use] - b[k][use] for k in ("dx_mm", "dz_mm")]
        row.update(mepd_mm=float(np.hypot(dx, dz).mean()),
                   moco31_ncc=float(np.median(a["ncc"][use])),
                   cf31_ncc=float(np.median(b["ncc"][use])))
    else:
        row.update(dict.fromkeys(MOTION))
    if "soft31" in earlier:
        soft = track(earlier["soft31"], later["soft31"], grid.track_mask, grid.step)
        both = valid_a & np.isfinite(soft["ncc"])
        row.update(soft_common=int(both.sum()), soft_mepd_mm=None, soft_ncc=None)
        if both.any():
            row["soft_mepd_mm"] = float(np.hypot(*[a[k][both]-soft[k][both]
                                                    for k in ("dx_mm","dz_mm")]).mean())
            row["soft_ncc"] = float(np.median(soft["ncc"][both]))
    return row


def metadata(folder):
    path = folder / "settings.json"
    if not path.exists():
        path = folder.parent.parent / folder.name / "metadata.json"
    return json.loads(path.read_text("utf8"))


def evaluate(folder):
    info = metadata(folder)
    rows, motion = [], []
    with np.load(folder / "dense.npz", allow_pickle=False) as data:
        radius, theta, slots = data["radius_mm"], data["theta_rad"], data["slot"]
        if (slots.ndim != 1 or len(slots) < 2 or len(np.unique(slots)) != len(slots)
                or not np.array_equal(slots, info.get("rf_slot_order_inferred", slots))):
            raise ValueError("Dense frames disagree with the inferred RF sequence")
        seq = {key: data[key] for key in METHODS}
        if any(v.shape != (len(slots), len(radius), len(theta)) or v.dtype != np.complex64
               or not np.isfinite(v).all() for v in seq.values()):
            raise ValueError("Invalid dense IQ arrays")
        texture = Texture(radius, theta)
        grid = Cartesian(radius, theta)
        for i in range(len(slots)):
            iq = {k: seq[k][i] for k in METHODS}
            rows.extend(texture.measure(i+1, iq))
            if not info["near_static"]:
                current = {k: grid.envelope(iq[k]) for k in TRACKED}
                current['soft31'] = .5*(current['moco31']+current['cf31'])
                if i:
                    motion.append(agreement(i, grid, previous, current))
                previous = current
    save_csv(folder / "per_frame.csv", rows)
    if motion:
        save_csv(folder / "motion.csv", motion)


def aliases(root):
    """Assign stable, view-specific sequence labels across partial runs."""
    counts = Counter()
    ids = {}
    for folder in sorted({p.parent for p in root.glob("*/dense.npz")}):
        view = folder.name.split("_")[-1].upper()
        if view not in ("A4C", "A2C", "PLAX", "PSAX"):
            view = "SCAN"
        counts[view] += 1
        ids[folder.name] = (f"{view}-{counts[view]:02d}", view)
    return ids


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def summarize(root):
    names = aliases(root)
    results = []
    for f in sorted(root.glob("*/per_frame.csv")):
        folder = f.parent
        label, view = names[folder.name]
        static = metadata(folder)["near_static"]
        frames = read_csv(f)
        pairs = [] if static else read_csv(folder / "motion.csv")
        n = len(frames)//len(BANDS)
        if len(frames) != n*len(BANDS) or len(pairs) != (0 if static else n-1):
            raise ValueError(f"Incomplete frame or pair tables for {label}")
        record = dict(scan=label, view=view, near_static=static, frames=n)
        # Equal weight for the three depth bands and for each frame.
        for key in list(frames[0])[2:]:
            record[key] = np.mean([float(row[key]) for row in frames])
        record["pairs"] = len(pairs)
        for key in COUNTS:
            record[key] = sum(int(row[key]) for row in pairs) if pairs else None
        valid = [p for p in pairs if int(p["common_vectors"]) > 0]
        for key in MOTION:
            record[key] = np.mean([float(p[key]) for p in valid]) if valid else None
        valid_soft = [p for p in pairs if int(p["soft_common"]) > 0]
        record["soft_common"] = sum(int(p["soft_common"]) for p in pairs) if pairs else None
        for key in ("soft_mepd_mm","soft_ncc"):
            record[key] = np.mean([float(p[key]) for p in valid_soft]) if valid_soft else None
        results.append(record)
    if results:
        save_csv(root / "summary.csv", sorted(results, key=lambda row: row["scan"]))
    return results


def main(pattern="*"):
    files = sorted(ROOT.glob(pattern + "/dense.npz"))
    if not files:
        raise FileNotFoundError("No dense reconstructions match the requested pattern")
    labels = aliases(ROOT)
    for path in files:
        evaluate(path.parent)
        print("Evaluated", labels[path.parent.name][0], flush=True)
    print("Summary:", len(summarize(ROOT)), "records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="*")
    parser.add_argument("--edge", action="store_true", help="Evaluate the receive-weighting experiment")
    args = parser.parse_args()
    if args.edge:
        ROOT = OUT / "aperture"
    main(args.pattern)
