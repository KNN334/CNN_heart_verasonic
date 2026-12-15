"""Plots from the paired CSV tables. Example images stay in local results."""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt

OUT = Path("results/diffusion")
INK, MUTED, TEAL, RUST, BLUE = "#142f46", "#536a7f", "#007f73", "#b65223", "#315e9a"


def read(path):
    with path.open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def draw(data=OUT, prefix=""):
    """Plot case-level deltas, not individual frames or pseudo-replicates."""
    rows = read(data/(prefix+"camus_test.csv"))
    stats = read(data/(prefix+"camus_summary.csv"))
    points = read(data/(prefix+"points.csv"))
    fig = plt.figure(figsize=(12, 7), facecolor="white")
    gs = fig.add_gridspec(2, 3, left=.09, right=.96, bottom=.15, top=.81,
                          height_ratios=[1, 1.02], wspace=.53, hspace=.75)
    fig.text(.047, .93, "CAMUS   /   Restoration and left ventricular segmentation",
             color=INK, fontsize=18, weight="bold")
    fig.text(.047, .878, "19 test cases   ·   ED and ES averaged per case   ·   Changes relative to the same degraded input",
             color=MUTED, fontsize=11)
    def prepare(ax, title):
        ax.set_title(title, loc="left", color=INK, fontsize=11, weight="bold", pad=10)
        ax.tick_params(labelsize=9, colors=MUTED)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#b6c2cc")
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=.5, color="#dce5ea")
    for j, (key, title) in enumerate([("psnr_db", "a    PSNR change (dB)"),
            ("dice", "b    Dice change"), ("hd95_mm", "c    HD95 change (mm)")]):
        ax = fig.add_subplot(gs[0, j])
        prepare(ax, title)
        ax.axvline(0, lw=.95, color="#62758a")
        for k, (method, color) in enumerate([("diffusion", TEAL), ("unsharp", RUST)]):
            def values(m):
                return np.array([np.mean([float(r[key]) for r in rows if
                    int(r["case"]) == n and r["method"] == m]) for n in range(76, 95)])
            d = values(method)-values("input")
            r = next(s for s in stats if s["method"] == method and s["metric"] == key)
            y = 1-k
            ax.scatter(d, y+.13+np.linspace(-.13,.13,len(d)), s=18, facecolor="none",
                       edgecolor=color, alpha=.68, lw=.85)
            ax.plot([float(r["lo95"]), float(r["hi95"])], [y-.21]*2, lw=2, c=color)
            ax.plot(float(r["paired_delta"]), y-.21,"D",ms=5,c=color)
        ax.set(yticks=[1,0], yticklabels=["Diffusion","Unsharp"], ylim=(-.45,1.48))
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax = fig.add_subplot(gs[1, :2])
    prepare(ax, "d    Simulated two-point response at 100 mm   /   Single point at −6 dB")
    for method, name, color, marker, style in [("comp31","31 angles", BLUE,"o","-"),
            ("diffusion","Diffusion",TEAL,"s","--"),("unsharp","Unsharp",RUST,"^",":")]:
        sel = [r for r in points if r["method"] == method and int(r["level_db"])==-6
               and 4.5 <= float(r["gap_mm"]) <= 7.5]
        xx = sorted(set(float(r["gap_mm"]) for r in sel))
        yy = [np.mean([float(r["dip_db"]) for r in sel if float(r["gap_mm"]) == x]) for x in xx]
        ax.plot(xx, yy, marker=marker, ls=style, lw=1.5, ms=4.5, color=color, label=name, mfc="none")
    ax.set_ylabel("Valley depth (dB)", color=MUTED, fontsize=10)
    ax.set_xlabel("Lateral separation (mm)", color=MUTED, fontsize=10)
    ax.axhline(-6, color=MUTED, lw=1, ls="--")
    ax.legend(frameon=False, fontsize=8.6, loc="lower left", ncol=3, handlelength=2)
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    ax.text(0, 1.07, "Reading the panels", fontsize=11, color=INK, weight="bold")
    ax.text(0,.93,"a–c   Each circle is one case.\nThe diamond and bar show the\nmean and its 95% bootstrap interval.\nHigher PSNR and Dice are better.\nLower HD95 is better.",
            va="top", fontsize=9.5, color=MUTED, linespacing=1.48)
    ax.text(0,.21,"d   The dashed horizontal line is the\n−6 dB criterion. Curves overlap where\nmethods have the same response.",
            va="top", color=MUTED, fontsize=9.5, linespacing=1.4)
    fig.text(.047,.025, "CAMUS uses synthetic degradation. The static targets use simulated RF. Neither measures resolution in living tissue.",
             color=MUTED, fontsize=9.5)
    fig.savefig(OUT/"transfer.png", dpi=240)
    plt.close(fig)


def local():
    d = np.load(OUT/"camus_local.npz")
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), constrained_layout=True)
    for j, (method, name) in enumerate([(0,"Native"), (1,"Degraded"), (3,"Diffusion"), (4,"ED PCA + diffusion")]):
        for k, phase in enumerate(("ED", "ES")):
            a = axes[k, j]
            a.imshow(d["images"][method,k], vmin=0, vmax=1, cmap="gray")
            a.contour(d["masks"][method,k], [.5], colors="#ffbd54", linewidths=1.3)
            a.contour(d["lv"][k], [.5], colors="#54f8e0", linewidths=1.2, linestyles="dashed")
            a.set(xticks=[], yticks=[])
            if k == 0:
                a.set_title(name)
            if j == 0:
                a.set_ylabel(phase)
    fig.suptitle("CAMUS 0076   /   Cyan dashes = supplied LV label     ·     Gold = frozen model", color=INK)
    fig.savefig(OUT/"camus_overlay.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--published", action="store_true", help="Read docs/data without training")
    parser.add_argument("--local", action="store_true", help="Also render the private example")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.published:
        draw(Path("docs/data"), "diffusion_")
    else:
        draw()
    if args.local:
        local()
