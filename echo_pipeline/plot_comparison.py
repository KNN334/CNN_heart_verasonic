"""Presentation of existing full-sequence metrics, one six-panel figure per view."""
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


def legend(ax, y):
    handles = [Line2D([], [], label=m, color=COLORS[j], ls=STYLES[j], marker=MARKERS[j],
                      ms=5, lw=1.55, mfc="white" if j == 1 else COLORS[j])
               for j, m in enumerate(METHODS)]
    ax.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(.5, y),
              borderaxespad=0, frameon=False, handlelength=2, handletextpad=.4,
              columnspacing=1, fontsize=9)


def heatmap(ax, values):
    # Colors only. Original units and unscaled values are retained as cell text.
    span = np.ptp(values, axis=0)
    relative = np.divide(values-values.min(0), span, out=np.full_like(values, .5), where=span > 0)
    relative[:, 2:] = 1-relative[:, 2:]
    image = ax.imshow(np.c_[relative, np.full((4, 2), np.nan)], cmap="Blues",
                      vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(7), ["横向\n锐度 ↑", "轴向\n锐度 ↑", "横向\nCV ↓", "轴向\nCV ↓",
                             "触底\n比例 ↓", "CNR", "gCNR"])
    ax.set_yticks(range(4), METHODS)
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)
    for j, tick in enumerate(ax.get_yticklabels()):
        tick.set_color(COLORS[j])
        tick.set_weight("bold")
        for k in range(7):
            label = "N/A" if k >= 5 else (f"{values[j,k]:.4f}" if k < 2 else f"{100*values[j,k]:.2f}")
            dark = k < 5 and relative[j,k] > .57
            ax.text(k, j, label, ha="center", va="center", fontsize=9,
                    color="white" if dark else ("#687786" if k >= 5 else "#14202E"))
    cax = ax.inset_axes([.08, -.31, .84, .04], label="<colorbar>")
    bar = ax.figure.colorbar(image, cax=cax, orientation="horizontal", ticks=[0, .5, 1])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, labelsize=8.5)
    ax.text(.5, -.435, "列内归一化（无量纲）   ↑ 越大越优    ↓ 越小越优",
            transform=ax.transAxes, ha="center", va="top", fontsize=9)


def radar(ax, summary):
    # Keep the established within-recording sharpness ratios and 1-CV axes.
    sharp = summary[:, :, :2]
    scores = np.concatenate((sharp / sharp.max(1, keepdims=True), 1-summary[:, :, 2:4]), 2)
    vertices = np.array([[0, 1], [1, 0], [0, -1], [-1, 0], [0, 1]])
    for r in (.25, .5, .75, 1):
        ax.plot(*(r * vertices).T, color="#CAD5DF", lw=.8)
    for pt in vertices[:-1]:
        ax.plot([0, pt[0]], [0, pt[1]], color="#D6DEE5", lw=.7)
    for j, values in enumerate(np.median(scores, axis=0)):
        ax.plot(*(vertices * np.r_[values, values[0]][:, None]).T,
                color=COLORS[j], ls=STYLES[j], marker=MARKERS[j], lw=1.6,
                ms=8 if j == 1 else 5, mfc="none" if j == 1 else COLORS[j])
    for x, y, text, align in [(0, 1.17, "横向锐度", "center"), (1.14, 0, "轴向锐度", "left"),
                              (0, -1.21, "1 − 横向 CV", "center"), (-1.14, 0, "1 − 轴向 CV", "right")]:
        ax.text(x, y, text, ha=align, va="center", fontsize=10)
    ax.set(xlim=(-2.02, 2.02), ylim=(-1.16, 1.16))
    ax.axis("off")
    legend(ax, -.36)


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
    legend(ax, -.36)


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
    fig, grid = plt.subplots(3, 3, figsize=(15, 10.6), gridspec_kw={"height_ratios": [1.38, 1, 1]})
    fig.subplots_adjust(left=.063, right=.977, top=.85, bottom=.115, wspace=.27, hspace=.93)
    fig.text(.026, .963, view+"   /   四种方法的锐度与帧间波动", fontsize=17, weight="bold")
    fig.text(.976, .965, "31 角复合    ·    3 份采集 × 20 帧    ·    共享 DAS 参考    ·    −60 至 0 dB",
             ha="right", fontsize=10)
    titles = ["三份采集的中位数", "锐度与稳定性", "帧间相对波动"]
    for j, title in enumerate(titles):
        ax = grid[0, j]
        ax.text(.5, 1.29, title, transform=ax.transAxes, ha="center", weight="bold", fontsize=12)
        ax.text(.5, 1.15, ["锐度 (1/mm)    CV 与触底比例 (%)", "内向外每圈 0.25，外圈为 1",
                            "每箱 60 帧，连续帧非独立样本"][j],
                transform=ax.transAxes, ha="center", fontsize=9, color="#496071")
    heatmap(grid[0, 0], np.median(summary, axis=0))
    radar(grid[0, 1], summary)
    boxes(grid[0, 2], data, summary)
    for j, case in enumerate(cases):
        grid[1, j].text(.5, 1.10, case, transform=grid[1, j].transAxes,
                        ha="center", weight="bold", fontsize=12)
        for k, direction in enumerate(("横向", "轴向")):
            trends(grid[1+k, j], data[j, :, k], direction, data[:, :, k].max()*1.12)
        grid[2, j].set_xlabel("存储帧号")
        legend(grid[2, j], 1.22)
    for label, ax in zip("abcdef", grid[:2].flat):
        ax.text(-.13, 1.29 if label in "abc" else 1.10, label, transform=ax.transAxes, fontsize=14, weight="bold")
    fig.text(.5, .023, "标记为原始帧值，线为居中 5 帧中位数，色带为第 25 至第 75 百分位。"
             "端点使用已有帧。连续帧相关，60 帧不视为独立样本。", ha="center", fontsize=10)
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
            fig.savefig(out / (view+"_comparison"+ext), dpi=450)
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
