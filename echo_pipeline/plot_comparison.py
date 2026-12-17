"""Presentation of existing full-sequence metrics, one table and stability plots per view."""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from . import VIEWS
from .plot_stage0 import figure_style

METHODS = ("DAS", "CF", "DCF", "JCF")
COLORS = ("#126597", "#C75508", "#008368", "#86529C")
MARKERS = ("o", "s", "^", "D")
STYLES = ("-", "-", (0, (3, 2)), (0, (5, 2, 1, 2)))
KEYS = ("lateral_sharpness_per_mm", "axial_sharpness_per_mm", "floor_fraction")


def series(rows, stats, case, method):
    subset = [r for r in rows if r["case"] == case and r["method"] == method]
    if [int(r["frame"]) for r in subset] != list(range(1, 21)):
        raise ValueError("Expected 20 ordered paired frames")
    data = np.array([[float(r[k]) for r in subset] for k in KEYS])
    saved = [stats[case, method, k] for k in KEYS]
    mean = [float(r["mean"]) for r in saved]
    cv = [float(r["coefficient_of_variation"]) for r in saved[:2]]
    if not np.allclose(data.mean(1), mean, rtol=1e-10, atol=1e-12):
        raise ValueError("Saved frame and summary tables disagree")
    return data, [*mean[:2], *cv, mean[2]]


def legend(fig):
    handles = [Line2D([], [], label=m, color=COLORS[j], ls=STYLES[j], marker=MARKERS[j],
                      ms=5, lw=1.55, mfc="white" if j == 1 else COLORS[j])
               for j, m in enumerate(METHODS)]
    fig.legend(handles=handles, ncol=4, loc="center right", bbox_to_anchor=(.974, .958),
              borderaxespad=0, frameon=False, handlelength=2, handletextpad=.4,
              columnspacing=1.6, fontsize=11)


def comparison_table(ax, values):
    """Medians of saved sequence statistics in their own units, without ranking."""
    ax.set(xlim=(0, 1), ylim=(0, 5.25))
    ax.axis("off")
    columns = [.015, .257, .442, .603, .764, .988]
    headers = ("方法", "横向锐度", "轴向锐度", "横向 CV", "轴向 CV", "触底比例")
    for x, label in zip(columns, headers):
        ax.text(x, 4.69, label, ha="left" if x == columns[0] else "right",
                va="center", weight="bold", fontsize=11)
    for y in (0, 1, 2, 3, 4, 5.25):
        major = y in (0, 4, 5.25)
        ax.axhline(y, color="#8295A5" if major else "#D9E1E8",
                   lw=.9 if major else .55, clip_on=False)
    for j, (method, row) in enumerate(zip(METHODS, values)):
        y = 3.5 - j
        ax.plot(columns[0]+.008, y, marker=MARKERS[j], ms=6, color=COLORS[j],
                mfc="white" if j == 1 else COLORS[j], mew=1.2)
        ax.text(.046, y, method, va="center", weight="bold", fontsize=11)
        for k, (x, value) in enumerate(zip(columns[1:], row)):
            label = f"{value:.5f}" if k < 2 else f"{value:.2%}"
            ax.text(x, y, label, ha="right", va="center", fontsize=11)


def boxes(ax, data, summary):
    deviations = 100 * (data[:, :, :2] / summary[:, :, :2, None] - 1)
    for j, color in enumerate(COLORS):
        ax.boxplot(deviations[:, j].transpose(0, 2, 1).reshape(-1, 2),
                   positions=np.array([1, 2])+(j-1.5)*.205, widths=.15, patch_artist=True,
                   boxprops=dict(facecolor=color+"50", edgecolor=color, lw=1.4),
                   whiskerprops=dict(color=color), capprops=dict(color=color),
                   medianprops=dict(color="black", lw=1.5),
                   flierprops=dict(marker=MARKERS[j], markersize=3, markeredgecolor=color,
                                   markerfacecolor="none"))
    ax.set_xticks([1, 2], ["横向", "轴向"])
    ax.set(xlim=(.45, 2.55), ylabel="相对序列均值的偏差 (%)")
    ax.grid(axis="y", color="#E2E9EE", lw=.65)



def trends(ax, data, direction, limit):
    # Display only. No padding, pooling across acquisitions or writes to metrics.
    x = np.arange(1, 21)
    for j, y in enumerate(data):
        lo, mid, hi = np.array([np.percentile(y[max(0, t-2):t+3], [25, 50, 75])
                                for t in range(len(y))]).T
        ax.fill_between(x, lo, hi, color=COLORS[j], alpha=.16, lw=0)
        ax.plot(x, mid, color=COLORS[j], ls=STYLES[j], lw=1.55)
        ax.plot(x, y, ls="none", marker=MARKERS[j], ms=4.8 if j == 1 else 3,
                mec=COLORS[j], mfc="none" if j == 1 else COLORS[j], mew=.85)
    ax.set(xticks=[1, 5, 10, 15, 20], xlim=(.4, 20.6), ylim=(0, limit),
           ylabel=direction+"锐度 (1/mm)")
    ax.grid(axis="y", color="#E2E9EE", lw=.65)


def plot(rows, stats, view, out, qa):
    cases = sorted({r["case"] for r in rows})
    if cases != [f"{view}-{i:02d}" for i in range(1, 4)] or len(rows) != 240:
        raise ValueError("Expected 3 paired recordings per view")
    pairs = [[series(rows, stats, c, m) for m in METHODS] for c in cases]
    data = np.array([[p[0] for p in row] for row in pairs])
    summary = np.array([[p[1] for p in row] for row in pairs])
    fig = plt.figure(figsize=(14, 9.6))
    spec = fig.add_gridspec(3, 3, height_ratios=[1.42, 1, 1], left=.072, right=.974,
                            top=.812, bottom=.11, wspace=.30, hspace=.68)
    table = fig.add_subplot(spec[0, :2])
    spread = fig.add_subplot(spec[0, 2])
    fig.text(.036, .949, view+"   /   复合成像的锐度与帧间波动", fontsize=17, weight="bold")
    legend(fig)
    comparison_table(table, np.median(summary, axis=0))
    boxes(spread, data, summary)
    for ax, label, title, note in (
        (table, "a", "四种方法对比", "每列取三份采集的中位数，锐度单位为 1/mm。CNR、gCNR 均为 N/A。"),
        (spread, "b", "帧间相对波动", "每箱 60 帧，连续帧非独立样本。"),
    ):
        left = ax.get_position().x0
        fig.text(left-.035, .879, label, fontsize=14, weight="bold")
        fig.text(left, .879, title, fontsize=12, weight="bold")
        fig.text(left, .839, note, fontsize=9.5, color="#496071")
    for j, case in enumerate(cases):
        for k, direction in enumerate(("横向", "轴向")):
            ax = fig.add_subplot(spec[k+1, j])
            trends(ax, data[j, :, k], direction, data[:, :, k].max()*1.12)
            if k == 0:
                left, top = ax.get_position().x0, ax.get_position().y1
                fig.text(left-.035, top+.026, "cde"[j], fontsize=14, weight="bold")
                fig.text(left, top+.026, case, fontsize=12, weight="bold")
            else:
                ax.set_xlabel("存储帧号")
    fig.text(.5, .023, "点为各帧原始值，线为居中 5 帧中位数，色带为第 25 至第 75 百分位。"
             "端点仅使用已有帧。", ha="center", fontsize=10)
    out.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    if qa:
        sys.path.insert(0, str(qa))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=out/(view+".alignment.json"),
                                           tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    # Keep sans-serif text editable in both vector formats.
    with plt.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
        for ext in (".png", ".svg", ".pdf"):
            path = out / (view+"_comparison"+ext)
            fig.savefig(path, dpi=450)
            if ext == ".svg":
                lines = path.read_text(encoding="utf-8").splitlines()
                path.write_text("".join(line.rstrip()+"\n" for line in lines), encoding="utf-8")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--qa-directory", type=Path)
    args = p.parse_args()
    figure_style()
    with (args.root/"metrics.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with (args.root/"stability.csv").open(encoding="utf-8-sig") as f:
        stats = {(r["case"], r["method"], r["metric"]): r for r in csv.DictReader(f)}
    for view in VIEWS:
        plot([r for r in rows if r["view"] == view], stats, view, args.root/"figures", args.qa_directory)
