"""RF diagnostic evidence panels from exact stage-0 source arrays.

Question: are mapped samples present, and what amplitude/angle/frame variation
must be considered before adaptive weighting? Six panels support this one
descriptive claim. Every sequence is a technical recording, not an independent
patient. No method-performance conclusions are inferred.
"""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat


def plot(folder, output, case, qa_directory=None):
    d = loadmat(folder / "diagnostics.mat")
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.titlesize": 8,
                        "axes.spines.top": False, "axes.spines.right": False,
                        "axes.linewidth": .6, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
    fig.subplots_adjust(left=.09, right=.98, bottom=.12, top=.88, wspace=.52, hspace=.58)
    axes = axes.ravel()
    time = d["time_us"].ravel()
    axes[0].plot(time, d["channel_rf"].T, lw=.15, color=".75", alpha=.25)
    axes[0].plot(time, d["typical_rf"].ravel(), lw=.35, color="#186680")
    axes[0].set(xlabel="Acquisition time (us)", ylabel="RF (stored units)", title="Typical receiver")
    bound = np.max(np.abs(d["value"][d["histogram"] > 0]))
    axes[1].imshow(d["channel_rf"], aspect="auto", origin="lower", cmap="gray", rasterized=True,
                   vmin=-bound, vmax=bound,
                   extent=[time.min(), time.max(), .5, meta["receivers"] + .5])
    axes[1].set(xlabel="Acquisition time (us)", ylabel="Receiver element", title="All receivers, frame 1")
    angles = d["angles_deg"].ravel()
    order = angles.argsort()
    energy = d["angle_energy"]
    for row in energy:
        axes[2].plot(angles[order], row[order] / 1e9, color=".7", lw=.35, alpha=.5)
    axes[2].plot(angles[order], energy.mean(0)[order] / 1e9, color="#387A96", lw=1.)
    axes[2].set(xlabel="Transmit steering (deg)", ylabel="RF energy (x 10^9)", title="Angle dependence")
    channel = d["channel_energy"]
    axes[3].plot(np.arange(1, channel.shape[1] + 1), channel.mean(0) / 1e9, color="#387A96", lw=.8)
    axes[3].set(xlabel="Receiver element", ylabel="Mean RF energy (x 10^9)", title="Channel dependence")
    values, hist = d["value"].ravel(), d["histogram"].ravel()
    selected = hist > 0
    axes[4].plot(values[selected], np.log10(hist[selected]), color=".35", lw=.4)
    axes[4].set(xlabel="RF (stored units)", ylabel="log10(sample count)", title="Amplitude endpoints")
    frame_energy = energy.sum(1)
    axes[5].plot(np.arange(1, len(frame_energy) + 1), frame_energy / 1e9, marker=".", markersize=3, color="#387A96", lw=.7)
    axes[5].set(xlabel="Stored frame index", ylabel="RF energy (x 10^9)", title="Across-frame variation")
    for label, ax in zip("abcdef", axes):
        ax.text(-.2, 1.12, label, transform=ax.transAxes, fontsize=9, fontweight="bold")
        ax.tick_params(labelsize=6, width=.6, length=3)
    fig.suptitle(case + "  |  Acquired RF diagnostics", x=.09, ha="left", fontsize=10)
    output.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    if qa_directory:
        sys.path.insert(0, str(qa_directory))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=output / (case + ".alignment.json"),
                                          tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(output / (case + "_rf." + suffix), dpi=450)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--qa-directory", type=Path)
    args = parser.parse_args()
    folders = sorted(args.input_dir.glob("*/*/stage0_describe"))
    if not folders:
        raise FileNotFoundError("No stage-0 arrays")
    for folder in folders:
        plot(folder, args.output_dir, folder.parent.name, args.qa_directory)


if __name__ == "__main__":
    main()
