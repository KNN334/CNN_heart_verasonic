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


def figure_style():
    from matplotlib.font_manager import fontManager
    installed = {f.name for f in fontManager.ttflist}
    options = ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "DengXian", "SimHei")
    family = next((name for name in options if name in installed), None)
    if family is None:
        raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC")
    plt.rcParams.update({"font.family": [family, "Arial", "DejaVu Sans"] if "Arial" in installed else [family, "DejaVu Sans"], "font.size": 10,
                         "axes.titlesize": 12, "axes.labelsize": 10, "axes.titlepad": 12,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#637584", "axes.axisbelow": True,
                         "axes.linewidth": .7, "text.color": "#172736",
                         "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})


def plot(folder, output, case, qa_directory=None):
    d = loadmat(folder / "diagnostics.mat")
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    figure_style()
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    fig.subplots_adjust(left=.08, right=.978, bottom=.106, top=.846, wspace=.38, hspace=.56)
    axes = axes.ravel()
    time = d["time_us"].ravel()
    axes[0].plot(time, d["channel_rf"].T, lw=.15, color=".75", alpha=.25)
    axes[0].plot(time, d["typical_rf"].ravel(), lw=.35, color="#126597")
    axes[0].set(xlabel="采样时间 (μs)", ylabel="RF 幅值（原始单位）", title="第 33 阵元波形")
    bound = np.max(np.abs(d["value"][d["histogram"] > 0]))
    axes[1].imshow(d["channel_rf"], aspect="auto", origin="lower", cmap="gray", interpolation="nearest", rasterized=True,
                   vmin=-bound, vmax=bound,
                   extent=[time.min(), time.max(), .5, meta["receivers"] + .5])
    axes[1].set(xlabel="采样时间 (μs)", ylabel="接收阵元编号", title="第 1 帧全部接收阵元")
    angles = d["angles_deg"].ravel()
    order = angles.argsort()
    energy = d["angle_energy"]
    for row in energy:
        axes[2].plot(angles[order], row[order] / 1e9, color=".7", lw=.35, alpha=.5)
    axes[2].plot(angles[order], energy.mean(0)[order] / 1e9, color="#126597", lw=1.)
    axes[2].set(xlabel="发射偏转角 (°)", ylabel="能量 (10⁹ RF units²)", title="各发射角的能量")
    channel = d["channel_energy"]
    axes[3].plot(np.arange(1, channel.shape[1] + 1), channel.mean(0) / 1e9, color="#126597", lw=.8)
    axes[3].set(xlabel="接收阵元编号", ylabel="平均能量 (10⁹ RF units²)", title="各阵元的平均能量")
    values, hist = d["value"].ravel(), d["histogram"].ravel()
    selected = hist > 0
    axes[4].plot(values[selected], np.log10(hist[selected]), color=".35", lw=.4)
    axes[4].set(xlabel="RF 幅值（原始单位）", ylabel="样本计数的常用对数", title="幅值分布与端点")
    frame_energy = energy.sum(1)
    axes[5].plot(np.arange(1, len(frame_energy) + 1), frame_energy / 1e9, marker=".", markersize=3, color="#126597", lw=.7)
    axes[5].set(xlabel="存储帧号", ylabel="能量 (10⁹ RF units²)", title="逐帧总能量")
    axes[4].set_xticks([-15000, -7500, 0, 7500, 15000])
    axes[5].set_xticks([1, 5, 10, 15, 20])
    for label, ax in zip("abcdef", axes):
        ax.text(-.20, 1.09, label, transform=ax.transAxes, fontsize=14, fontweight="bold")
        ax.tick_params(width=.6, length=3)
        if ax != axes[1]:
            ax.grid(axis="y", color="#E2E9EE", lw=.65)
    fig.suptitle(case + "   /   RF 采集诊断", x=.03, y=.976, ha="left", fontsize=16, fontweight="bold")
    fig.text(.97, .95, "前两图为第 1 帧 0° 发射    ·    角度能量的灰线为逐帧值，蓝线为 20 帧均值",
             ha="right", fontsize=10)
    output.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    if qa_directory:
        sys.path.insert(0, str(qa_directory))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=output / (case + ".alignment.json"),
                                          tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True, require_panel_labels=True)
    for suffix in (".svg", ".pdf", ".png"):
        fig.savefig(output / (case + "_rf" + suffix), dpi=450)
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
