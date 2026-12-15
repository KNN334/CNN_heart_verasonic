"""Check Wang weights against the common DAS and report angular window use."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .describe import write_csv


def audit(folder):
    files = sorted((folder / "DAS").glob("frame_*.mat"))
    if len(files) != 20:
        raise ValueError("Expected 20 frames")
    for index, path in enumerate(files, 1):
        d = loadmat(path, squeeze_me=True)
        v = d["valid"].astype(bool)
        out = dict(view=folder.parents[1].name, case=folder.parent.name, frame=index)
        for method in ("CF", "DCF"):
            data = loadmat(folder / method / path.name, squeeze_me=True)
            if (data["input_sha256"] != d["input_sha256"] or data["method"] != method
                    or data["frame"] != index or d["frame"] != index
                    or not np.array_equal(data["valid"], v)):
                raise ValueError("Mismatched angular data")
            w = data["coherence_factor"]
            if not np.all((w >= 0) & (w <= 1)) or np.any(w[~v]):
                raise ValueError("Invalid weight or support")
            error = np.linalg.norm(data["iq"] - w * d["iq"]) / max(np.linalg.norm(data["iq"]), 1e-20)
            if not error < 1e-5:
                raise ValueError("Weighted IQ is inconsistent with full DAS")
            out[method + "_relative_l2"] = float(error)
            out[method + "_mean_weight"] = float(w[v].mean())
        sigma = data["dcf_sigma"][v]
        delta = (1 - sigma / max(sigma.max(), np.finfo(sigma.dtype).tiny)) ** 2
        np.testing.assert_allclose(delta, data["dcf_delta"][v], atol=1e-6)
        radius = data["dcf_R"][v]
        np.testing.assert_array_equal(radius, np.maximum(2, np.floor(delta * 15.5)))
        out["mean_angle_count"] = float(np.mean(2 * radius + 1))
        for r in range(2, 16):
            out[f"fraction_{2*r+1}_angles"] = float(np.mean(radius == r))
        yield out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    rows = [row for folder in sorted(root.glob("*/*/stage2_raw")) for row in audit(folder)]
    write_csv(root / "angle_windows.csv", rows)
