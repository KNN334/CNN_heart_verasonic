"""Conservative image-based pairing of asynchronous Verasonics buffers.

Run after reconstruct.py. Only the original ImgData buffer is read from MAT
files. The matching score was computed by beamform.check_display on an
interior grid at 35-120 mm. Matches are estimates without timestamps.
"""
from collections import Counter
import csv
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parent
MIN_CORR = 0.90
MIN_MARGIN = 0.10


def load_device(path):
    """Return pre-display detected ImgData [slot, z, x], x_mm and z_mm.

    Coordinates follow this acquisition's PData grid. The buffer holds
    nonnegative linear values on its own gain scale, before display compression.
    """
    with h5py.File(path, "r") as f:
        src = f[f["ImgData"][0, 0]]
        if src.ndim != 4 or src.shape[1] != 1:
            raise ValueError("Expected a 2-D ImgData buffer")
        images = src[:, 0].transpose(0, 2, 1)
        wavelength = 1.54 / float(f["Trans/frequency"][0, 0])
        start = float(f["P/startDepth"][0, 0])
        end = float(f["P/endDepth"][0, 0])
    _, h, w = images.shape
    if (h != 10 + int(np.ceil((end-start)/.5)) or start != 0 or
            np.iscomplexobj(images) or not np.isfinite(images).all() or
            np.any(images < 0)):
        raise ValueError("Unexpected PData grid or envelope")
    x_mm = (np.arange(w) - w/2) * .875 * wavelength
    z_mm = (start + np.arange(h)*.5) * wavelength
    return images, x_mm, z_mm


def select_matches(corr):
    """Rows in inferred RF order, columns in original ImgData buffer order."""
    corr = np.asarray(corr, dtype=float)
    if (corr.ndim != 2 or min(corr.shape) < 2 or not np.isfinite(corr).all()
            or np.max(np.abs(corr)) > 1 + 1e-8):
        raise ValueError("Expected a finite correlation matrix with alternatives")
    i = np.arange(len(corr))
    j = corr.argmax(axis=1)
    scores = corr[i, j]
    gap_row = scores - np.sort(corr, axis=1)[:, -2]
    mutual = corr.argmax(axis=0)[j] == i
    column_scores = np.sort(corr, axis=0)
    # For a non-mutual candidate the rival is the column winner itself.
    gap_col = scores - np.where(mutual, column_scores[-2, j], column_scores[-1, j])
    keep = (mutual & (scores >= MIN_CORR) &
            (gap_row >= MIN_MARGIN) & (gap_col >= MIN_MARGIN))
    return np.where(keep, j, -1), scores, gap_row, gap_col, mutual


def _read_matches(iq_path):
    with np.load(iq_path, allow_pickle=False) as iq:
        slots, corr = iq["slot"], iq["display_corr"]
    # display_corr was evaluated before reordering the ring buffer.
    expected = np.arange(1, len(corr)+1)
    if slots.dtype.kind not in "iu" or not np.array_equal(np.sort(slots), expected):
        raise ValueError("RF slots must form a 1-based permutation")
    return select_matches(corr[slots-1])


def match_device(iq_path):
    """For each RF frame return (0-based device indices, best row scores).

    An index of -1 means unavailable. Check the index before indexing images.
    A high score alone does not imply an accepted match.
    """
    return _read_matches(iq_path)[:2]


def main():
    out = ROOT/"results"
    counts = Counter()
    rows = []
    for path in sorted(out.glob("*/iq.npz")):
        view = path.parent.name.split("_")[-1].upper()
        if view not in ("A4C", "A2C", "PLAX", "PSAX"):
            view = "SCAN"
        counts[view] += 1
        label = f"{view}-{counts[view]:02d}"
        indices, scores, gap_row, gap_col, mutual = _read_matches(path)
        for k, idx in enumerate(indices):
            # Both frame and accepted device slot are 1-based in the CSV.
            rows.append(dict(scan=label, frame=k+1, device_slot=idx+1 if idx >= 0 else "",
                             best_corr=scores[k], mutual_best=int(mutual[k]),
                             row_gap=gap_row[k], column_gap=gap_col[k]))
        print(label, int((indices >= 0).sum()), "of", len(indices), "matched")
    if not rows:
        raise FileNotFoundError("Run reconstruct.py first")
    with (out/"device_matches.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
