"""Draws the system block diagram (results/figures/architecture.png)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, INK2 = "#191919", "#666666"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
OUT = Path(__file__).resolve().parents[1] / "results" / "figures"


def box(ax, x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=1.6, edgecolor=color, facecolor=color + "14"))
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=9.5, weight="bold", color=INK)
    ax.text(x + w / 2, y + h - 0.48, body, ha="center", va="top", fontsize=7.6, color=INK2, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, label=None, color=INK2, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, linewidth=1.3,
                                 color=color, connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, label, ha="center", va="bottom", fontsize=7, color=INK2)


def poly(ax, pts, color=INK2, label=None, lpos=None):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=color, linewidth=1.3)
    arrow(ax, xs[-2], ys[-2], xs[-1], ys[-1], color=color)
    if label:
        ax.text(*lpos, label, fontsize=7.2, color=color)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13, 8.2), dpi=200)
    ax.set_xlim(0, 13.1)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    # ---------------- row A: preprocessing
    ax.text(0.1, 8.05, "A. Big-data preprocessing (Spark DataFrames + driver)", fontsize=10, weight="bold", color=BLUE)
    W, H, Y = 2.35, 1.25, 6.6
    box(ax, 0.1, Y, W, H, "SNAP edge list", "com-orkut.ungraph.txt.gz\n117 M edges, 447 MB gz\n+ top-5000 ground truth", BLUE)
    box(ax, 2.75, Y, W, H, "Spark preprocessing", "parse, drop self-loops,\n(min,max) canonical, distinct,\ndense relabel -> Parquet", BLUE)
    box(ax, 5.40, Y, W, H, "CSR + statistics", "numba CSR on driver,\ndegrees, exact triangle\noracle (for evaluation)", BLUE)
    box(ax, 8.05, Y, W, H, "LDG partitioner", "streaming, edge-balanced\n(BFS order, eps = 5 %)\ncut / ghost / halo metrics", BLUE)
    box(ax, 10.70, Y, W, H, "Partition stores", "per partition .npy (mmap):\nowned adjacency, ghosts,\nmirrors - never shuffled", BLUE)
    for x in (2.45, 5.10, 7.75, 10.40):
        arrow(ax, x, Y + H / 2, x + 0.30, Y + H / 2)

    # ---------------- row B: BSP
    ax.text(0.1, 6.2, "B. D-LazyFox supersteps on Spark executors (state RDD co-partitioned, only messages shuffled)",
            fontsize=10, weight="bold", color=ORANGE)
    Y2, H2 = 4.2, 1.6
    box(ax, 0.1, Y2, 2.35, H2, "T: triangles", "exact inside partition;\nghost-ghost pairs estimated\nfrom local closure rate\n-> CC and global order", ORANGE)
    box(ax, 2.75, Y2, 2.35, H2, "I: greedy init", "parallel LFMIS sweeps:\nseed = no higher-ranked\nseed neighbour\n(identical to LazyFox)", ORANGE)
    box(ax, 5.40, Y2, 2.65, H2, "A: decide + apply", "batch = rank slice r of R\nscore joins / leaves in\nO(deg x) from sketches;\nsend moved boundary nodes", ORANGE)
    box(ax, 8.45, Y2, 2.45, H2, "B: recompute", "k(y,C) of owned nodes;\nsend changed boundary\nnodes; sketch partials\n(s, 2E, T-1, T0, T+1)", ORANGE)
    box(ax, 11.2, Y2, 1.7, H2, "Converged?", "relative gain\nin WCC-hat < 1 %\nor no moves", ORANGE)
    for x0, x1 in ((2.45, 2.75), (5.10, 5.40), (10.90, 11.2)):
        arrow(ax, x0, Y2 + H2 / 2, x1, Y2 + H2 / 2)
    arrow(ax, 8.05, Y2 + H2 / 2, 8.45, Y2 + H2 / 2)
    ax.text(8.25, Y2 + H2 / 2 + 0.28, "shuffle", fontsize=7, color=INK2, ha="center")
    poly(ax, [(11.85, Y), (11.85, 6.05), (1.27, 6.05), (1.27, Y2 + H2)], color=BLUE,
         label="every stage memory-maps its partition store", lpos=(4.6, 6.12))

    # ---------------- row C: driver aggregator
    ax.text(0.1, 3.75, "C. Driver (Pregel-style aggregator) and output", fontsize=10, weight="bold", color=AQUA)
    Y3, H3 = 2.35, 1.2
    box(ax, 5.40, Y3, 5.5, H3, "Driver: reduce sketch partials per community",
        "S, 2E, T-1, T0, T+1  ->  broadcast to the next round\nexact WCC-hat of the current cover", AQUA)
    arrow(ax, 9.7, Y2, 9.7, Y3 + H3, color=AQUA)
    arrow(ax, 6.7, Y3 + H3, 6.7, Y2, color=AQUA)
    ax.text(6.8, Y3 + H3 + 0.25, "broadcast,\nnext round", fontsize=7, color=AQUA)
    ax.text(9.8, Y3 + H3 + 0.25, "partials", fontsize=7, color=AQUA)
    poly(ax, [(12.05, Y2), (12.05, 1.95), (1.27, 1.95), (1.27, 1.55)], color=INK2,
         label="yes (else next iteration)", lpos=(9.0, 1.99))

    # ---------------- row D: outputs
    Y4, H4 = 0.15, 1.4
    box(ax, 0.1, Y4, 2.35, H4, "Collect cover", "drop communities < 2,\nmap dense -> SNAP ids", AQUA)
    box(ax, 2.75, Y4, 3.2, H4, "Evaluation", "ONMI (McDaid; max, LFK),\naverage F1 vs top-5000 truth,\nagreement with LazyFox C++", AQUA)
    box(ax, 6.25, Y4, 3.2, H4, "Cost metrics", "runtime per phase, Spark\nshuffle bytes, message bytes,\nstrong scaling", AQUA)
    box(ax, 9.75, Y4, 3.15, H4, "Results / paper", "results/runs/*.json\nfigures, SUMMARY.md,\nWord paper + review", AQUA)
    for x0, x1 in ((2.45, 2.75), (5.95, 6.25), (9.45, 9.75)):
        arrow(ax, x0, Y4 + H4 / 2, x1, Y4 + H4 / 2)
    fig.savefig(OUT / "architecture.png", bbox_inches="tight", facecolor="white")
    print(OUT / "architecture.png")


if __name__ == "__main__":
    main()
