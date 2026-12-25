"""Generate 10 publication-grade plots for the multi-machine AWS + Laptop WSL2 runs.

    python experiments/make_cluster_figures.py

Saves 10 PNGs into ``results/cluster_figures/``.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "cluster_figures"
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID = "#191919", "#555555", "#e6e6e6"
C1, C2, C3, C4, C5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#8e44ad"

plt.rcParams.update({
    "font.size": 9.5,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "axes.titleweight": "bold",
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "figure.dpi": 220,
})


def load_run(dataset: str, tag: str) -> dict:
    p = RES / "runs" / dataset / tag
    log_path = p / "log.json"
    return {
        "eval": json.loads((p / "eval.json").read_text()),
        "log": json.loads(log_path.read_text()) if log_path.exists() else {},
    }


def save(fig, name: str):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def main():
    dblp_c = load_run("dblp", "cluster_aws_dblp_P8")
    amaz_c = load_run("amazon", "cluster_aws_amazon_P8")

    dblp_s = load_run("dblp", "spark_ldg_P8_R16_estimate_c4")
    amaz_s = load_run("amazon", "spark_ldg_P8_R16_estimate_c4")

    dblp_l = load_run("dblp", "local_ldg_P8_R16_estimate")
    amaz_l = load_run("amazon", "local_ldg_P8_R16_estimate")

    dblp_lf = load_run("dblp", "lazyfox_q19817_t8")
    amaz_lf = load_run("amazon", "lazyfox_q20928_t8")

    iters_d = [it["iteration"] for it in dblp_c["log"]["iterations"]]
    iters_a = [it["iteration"] for it in amaz_c["log"]["iterations"]]

    # 1. WCC Convergence
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    wcc_d = [dblp_c["log"]["phases"]["init"]["wcc"]] + [it["wcc"] for it in dblp_c["log"]["iterations"]]
    wcc_a = [amaz_c["log"]["phases"]["init"]["wcc"]] + [it["wcc"] for it in amaz_c["log"]["iterations"]]
    xs = [-1] + iters_d
    ax.plot(xs, [w / 1e3 for w in wcc_d], marker="o", lw=2.2, color=C1, label="DBLP (2-node cluster)")
    ax.plot(xs, [w / 1e3 for w in wcc_a], marker="s", lw=2.2, color=C2, label="Amazon (2-node cluster)")
    ax.set_xticks(xs, ["Init"] + [f"Iter {i}" for i in iters_d])
    ax.set_ylabel("Total WCC^ (thousands)")
    ax.set_title("01 · WCC Objective Convergence (Laptop WSL2 + AWS EC2)")
    ax.legend(loc="lower right")
    save(fig, "01_wcc_convergence.png")

    # 2. Relative WCC Gain per Iteration (Log Scale)
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    rel_d = [it["relative_change"] for it in dblp_c["log"]["iterations"]]
    rel_a = [it["relative_change"] for it in amaz_c["log"]["iterations"]]
    ax.semilogy(iters_d, rel_d, marker="o", lw=2.2, color=C1, label="DBLP")
    ax.semilogy(iters_a, rel_a, marker="s", lw=2.2, color=C2, label="Amazon")
    ax.axhline(0.01, ls="--", lw=1.4, color=C3, label="Convergence threshold (0.01)")
    ax.set_xticks(iters_d, [f"Iter {i}" for i in iters_d])
    ax.set_ylabel("Relative WCC Change (log scale)")
    ax.set_title("02 · Relative WCC Gain & Convergence Threshold")
    ax.legend(loc="upper right")
    save(fig, "02_relative_wcc_improvement.png")

    # 3. Boundary-Node Message Volume per Iteration
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    msg_d = [it["msg_bytes"] / 1e6 for it in dblp_c["log"]["iterations"]]
    msg_a = [it["msg_bytes"] / 1e6 for it in amaz_c["log"]["iterations"]]
    w = 0.36
    x = np.arange(len(iters_d))
    b1 = ax.bar(x - w / 2, msg_d, w, color=C1, label="DBLP")
    b2 = ax.bar(x + w / 2, msg_a, w, color=C2, label="Amazon")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, [f"Iter {i}" for i in iters_d])
    ax.set_ylabel("Boundary-Node Messages (MB)")
    ax.set_title("03 · Boundary-Node Message Volume per Iteration")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    save(fig, "03_boundary_messages_per_iter.png")

    # 4. Node Move Dynamics per Iteration
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, ds_name, run in ((axes[0], "DBLP", dblp_c), (axes[1], "Amazon", amaz_c)):
        its = run["log"]["iterations"]
        xs_i = np.arange(len(its))
        copy_k = np.array([it["copy"] for it in its]) / 1e3
        leave_k = np.array([it["leave"] for it in its]) / 1e3
        trans_k = np.array([it["transfer"] for it in its]) / 1e3
        ax.bar(xs_i, copy_k, color=C1, label="Copy (join)")
        ax.bar(xs_i, leave_k, bottom=copy_k, color=C2, label="Leave")
        ax.bar(xs_i, trans_k, bottom=copy_k + leave_k, color=C4, label="Transfer")
        ax.set_xticks(xs_i, [f"I{i}" for i in range(len(its))])
        ax.set_title(f"{ds_name} Node Moves")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Moves (thousands)")
    axes[1].legend(loc="upper right")
    fig.suptitle("04 · Node Move Dynamics Across Iterations", fontsize=11, fontweight="bold", y=1.02)
    save(fig, "04_node_move_dynamics.png")

    # 5. Wall Time vs Pure Compute Time per Iteration
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, ds_name, run in ((axes[0], f"DBLP ({dblp_c['log']['stage_count']} stages)", dblp_c),
                             (axes[1], f"Amazon ({amaz_c['log']['stage_count']} stages)", amaz_c)):
        its = run["log"]["iterations"]
        xs_i = np.arange(len(its))
        wall = [it["secs"] for it in its]
        comp = [it["compute_secs_a"] + it["compute_secs_b"] for it in its]
        w = 0.38
        ax.bar(xs_i - w / 2, wall, w, color=C1, label="Wall time (incl. WAN shuffle)")
        ax.bar(xs_i + w / 2, comp, w, color=C3, label="Pure Numba compute")
        ax.set_xticks(xs_i, [f"I{i}" for i in range(len(its))])
        ax.set_title(ds_name)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Seconds per Iteration")
    axes[1].legend(loc="upper right")
    fig.suptitle("05 · Iteration Wall Time vs. Pure Numba Compute Time", fontsize=11, fontweight="bold", y=1.02)
    save(fig, "05_stage_time_vs_compute.png")

    # 6. Quality Metrics Comparison
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    metrics = [("f1", "Average F1"), ("onmi_max", "ONMI (max)"), ("onmi_lfk", "ONMI (LFK)")]
    systems = [
        ("2-node cluster", C1, dblp_c, amaz_c),
        ("Single Spark (c4)", C3, dblp_s, amaz_s),
        ("LazyFox C++", C2, dblp_lf, amaz_lf),
    ]
    x = np.arange(2)
    w = 0.25
    for ax, (mkey, mtitle) in zip(axes, metrics):
        for idx, (sname, col, d_run, a_run) in enumerate(systems):
            vals = [d_run["eval"][mkey], a_run["eval"][mkey]]
            bars = ax.bar(x + (idx - 1) * w, vals, w * 0.92, color=col, label=sname)
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x, ["DBLP", "Amazon"])
        ax.set_ylim(0, 0.85)
        ax.set_title(mtitle)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left", fontsize=7.5)
    fig.suptitle("06 · Community Quality: 2-Node Cluster vs. Baselines", fontsize=11, fontweight="bold", y=1.02)
    save(fig, "06_quality_metrics_comparison.png")

    # 7. Average F1 (Yang-Leskovec): best-match F1 in each direction, not precision / recall
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    cats = ["F1\n(truth → detected)", "F1\n(detected → truth)", "Average F1"]
    d_vals = [dblp_c["eval"]["f1_truth_to_detected"], dblp_c["eval"]["f1_detected_to_truth"], dblp_c["eval"]["f1"]]
    a_vals = [amaz_c["eval"]["f1_truth_to_detected"], amaz_c["eval"]["f1_detected_to_truth"], amaz_c["eval"]["f1"]]
    x = np.arange(len(cats))
    w = 0.35
    b1 = ax.bar(x - w / 2, d_vals, w, color=C1, label="DBLP")
    b2 = ax.bar(x + w / 2, a_vals, w, color=C2, label="Amazon")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, cats)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("07 · Average F1 by Matching Direction")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    save(fig, "07_f1_precision_recall_breakdown.png")

    # 8. Runtime & Shuffle Comparison
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    # Panel A: Runtime (minutes)
    x = np.arange(2)
    w = 0.25
    rt_local = [dblp_l["log"]["total_secs"] / 60, amaz_l["log"]["total_secs"] / 60]
    rt_spark1 = [dblp_s["log"]["total_secs"] / 60, amaz_s["log"]["total_secs"] / 60]
    rt_clus2 = [dblp_c["log"]["total_secs"] / 60, amaz_c["log"]["total_secs"] / 60]
    for idx, (lbl, col, vals) in enumerate([
        ("Local Engine", C3, rt_local),
        ("Single Spark (c4)", C4, rt_spark1),
        ("2-Node Cluster (WSL2+EC2)", C1, rt_clus2),
    ]):
        bars = axes[0].bar(x + (idx - 1) * w, vals, w * 0.92, color=col, label=lbl)
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}m", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(x, ["DBLP", "Amazon"])
    axes[0].set_ylabel("Wall Time (minutes)")
    axes[0].set_title("Wall Time Comparison")
    axes[0].legend(loc="upper right", fontsize=7.5)
    axes[0].grid(axis="x", visible=False)

    # Panel B: Spark Shuffle Bytes (MB)
    sh_spark1 = [dblp_s["log"]["shuffle_bytes"] / 1e6, amaz_s["log"]["shuffle_bytes"] / 1e6]
    sh_clus2 = [dblp_c["log"]["shuffle_bytes"] / 1e6, amaz_c["log"]["shuffle_bytes"] / 1e6]
    w2 = 0.34
    b1 = axes[1].bar(x - w2 / 2, sh_spark1, w2, color=C4, label="Single Spark (c4)")
    b2 = axes[1].bar(x + w2 / 2, sh_clus2, w2, color=C1, label="2-Node Cluster (WSL2+EC2)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f} MB", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xticks(x, ["DBLP", "Amazon"])
    axes[1].set_ylabel("Total Spark Shuffle (MB)")
    axes[1].set_title("Spark Shuffle Volume")
    axes[1].set_ylim(0, 1.3 * max(sh_spark1 + sh_clus2))
    axes[1].legend(loc="upper right", fontsize=7.5)
    axes[1].grid(axis="x", visible=False)
    fig.suptitle("08 · Execution Time & Shuffle Overhead", fontsize=11, fontweight="bold", y=1.02)
    save(fig, "08_runtime_and_shuffle_comparison.png")

    # 9. Phase Time Breakdown
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    ds_labels = [f"{nm}\n({r['log']['total_secs']:.0f}s total)" for nm, r in (("DBLP", dblp_c), ("Amazon", amaz_c))]
    tri_s = np.array([dblp_c["log"]["phases"]["triangles"]["secs"], amaz_c["log"]["phases"]["triangles"]["secs"]]) / 60
    ini_s = np.array([dblp_c["log"]["phases"]["init"]["secs"], amaz_c["log"]["phases"]["init"]["secs"]]) / 60
    itr_s = np.array([dblp_c["log"]["phases"]["iterate"]["secs"], amaz_c["log"]["phases"]["iterate"]["secs"]]) / 60
    x = np.arange(2)
    ax.barh(x, tri_s, height=0.45, color=C3, label="Triangles")
    ax.barh(x, ini_s, left=tri_s, height=0.45, color=C4, label="LFMIS Init")
    ax.barh(x, itr_s, left=tri_s + ini_s, height=0.45, color=C1, label="WCC Iterate (7 iters)")
    ax.set_yticks(x, ds_labels)
    ax.set_xlabel("Time (minutes)")
    ax.set_title("09 · End-to-End Phase Time Breakdown (2-Node Cluster)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    save(fig, "09_phase_time_breakdown.png")

    # 10. Cover & Overlap Statistics
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    x = np.arange(2)
    w = 0.34
    cov = [dblp_c["eval"]["coverage"] * 100, amaz_c["eval"]["coverage"] * 100]
    ovl = [
        dblp_c["eval"]["overlapping_nodes"] / dblp_c["eval"]["covered_nodes"] * 100,
        amaz_c["eval"]["overlapping_nodes"] / amaz_c["eval"]["covered_nodes"] * 100,
    ]
    b1 = axes[0].bar(x - w / 2, cov, w, color=C1, label="Node Coverage (%)")
    b2 = axes[0].bar(x + w / 2, ovl, w, color=C5, label="Overlapping / Covered (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x, ["DBLP", "Amazon"])
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title("Node Coverage & Overlap Share")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].grid(axis="x", visible=False)

    m_det = [dblp_c["eval"]["memberships_per_covered_node"], amaz_c["eval"]["memberships_per_covered_node"]]
    s_mean = [dblp_c["eval"]["size_mean"], amaz_c["eval"]["size_mean"]]
    b3 = axes[1].bar(x - w / 2, m_det, w, color=C3, label="Memberships / Covered Node")
    b4 = axes[1].bar(x + w / 2, s_mean, w, color=C2, label="Mean Community Size")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x, ["DBLP", "Amazon"])
    axes[1].set_ylim(0, 8)
    axes[1].set_ylabel("Count")
    axes[1].set_title("Memberships & Community Size")
    axes[1].legend(loc="upper left", fontsize=8)
    axes[1].grid(axis="x", visible=False)
    fig.suptitle("10 · Detected Community & Overlap Statistics", fontsize=11, fontweight="bold", y=1.02)
    save(fig, "10_cover_and_overlap_stats.png")

    print(f"Generated 10 plots in {OUT}")


if __name__ == "__main__":
    main()
