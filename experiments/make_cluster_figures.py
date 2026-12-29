"""Generate 11 publication-grade plots for the multi-machine AWS + Laptop WSL2 runs
(DBLP, Amazon, and LiveJournal), including single-machine vs. multi-machine equivalence.

    python experiments/make_cluster_figures.py

Saves 11 PNGs into ``results/cluster_figures/``.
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
    lj_c = load_run("lj", "cluster_aws_lj_P16")

    dblp_s = load_run("dblp", "spark_ldg_P8_R16_estimate_c4")
    amaz_s = load_run("amazon", "spark_ldg_P8_R16_estimate_c4")

    dblp_l = load_run("dblp", "local_ldg_P8_R16_estimate")
    amaz_l = load_run("amazon", "local_ldg_P8_R16_estimate")
    lj_l = load_run("lj", "local_ldg_P8_R16_estimate")

    dblp_lf = load_run("dblp", "lazyfox_q19817_t8")
    amaz_lf = load_run("amazon", "lazyfox_q20928_t8")

    # 1. WCC Convergence (2 panels: DBLP/Amazon vs LiveJournal)
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
    for ds_lbl, col, mk, run in (("DBLP", C1, "o", dblp_c), ("Amazon", C2, "s", amaz_c)):
        its = run["log"]["iterations"]
        wcc = [run["log"]["phases"]["init"]["wcc"]] + [it["wcc"] for it in its]
        xs = [-1] + [it["iteration"] for it in its]
        axes[0].plot(xs, [w / 1e3 for w in wcc], marker=mk, lw=2.2, color=col, label=ds_lbl)
    axes[0].set_xticks(range(-1, 7), ["Init"] + [f"I{i}" for i in range(7)])
    axes[0].set_ylabel("Total WCC^ (thousands)")
    axes[0].set_title("DBLP & Amazon (7 iters)")
    axes[0].legend(loc="lower right")

    its_lj = lj_c["log"]["iterations"]
    wcc_lj = [lj_c["log"]["phases"]["init"]["wcc"]] + [it["wcc"] for it in its_lj]
    xs_lj = [-1] + [it["iteration"] for it in its_lj]
    axes[1].plot(xs_lj, [w / 1e6 for w in wcc_lj], marker="^", lw=2.2, color=C3, label="LiveJournal (34.7M edges)")
    axes[1].set_xticks(xs_lj, ["Init"] + [f"I{i}" for i in range(len(its_lj))])
    axes[1].set_ylabel("Total WCC^ (millions)")
    axes[1].set_title("LiveJournal (11 iters)")
    axes[1].legend(loc="lower right")
    fig.suptitle("01 · WCC Objective Convergence (Laptop WSL2 + AWS EC2)", fontsize=11, fontweight="bold", y=1.02)
    save(fig, "01_wcc_convergence.png")

    # 2. Relative WCC Gain per Iteration (Log Scale)
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    for ds_lbl, col, mk, run in (("DBLP", C1, "o", dblp_c), ("Amazon", C2, "s", amaz_c), ("LiveJournal", C3, "^", lj_c)):
        its = run["log"]["iterations"]
        ax.semilogy([it["iteration"] for it in its], [it["relative_change"] for it in its],
                    marker=mk, lw=2.2, color=col, label=ds_lbl)
    ax.axhline(0.01, ls="--", lw=1.4, color=C5, label="Convergence threshold (0.01)")
    ax.set_xticks(range(len(its_lj)), [f"Iter {i}" for i in range(len(its_lj))])
    ax.set_ylabel("Relative WCC Change (log scale)")
    ax.set_title("02 · Relative WCC Gain & Convergence Threshold")
    ax.legend(loc="upper right")
    save(fig, "02_relative_wcc_improvement.png")

    # 3. Boundary-Node Message Volume per Iteration (2 panels)
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
    xs7 = np.arange(7)
    w = 0.36
    b1 = axes[0].bar(xs7 - w / 2, [it["msg_bytes"] / 1e6 for it in dblp_c["log"]["iterations"]], w, color=C1, label="DBLP")
    b2 = axes[0].bar(xs7 + w / 2, [it["msg_bytes"] / 1e6 for it in amaz_c["log"]["iterations"]], w, color=C2, label="Amazon")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.1f}", ha="center", va="bottom", fontsize=7)
    axes[0].set_xticks(xs7, [f"I{i}" for i in range(7)])
    axes[0].set_ylabel("Boundary Messages (MB)")
    axes[0].set_title("DBLP & Amazon (P=8)")
    axes[0].legend(loc="upper right")
    axes[0].grid(axis="x", visible=False)

    xs11 = np.arange(len(its_lj))
    b3 = axes[1].bar(xs11, [it["msg_bytes"] / 1e6 for it in its_lj], 0.6, color=C3, label="LiveJournal (P=16)")
    for bar in b3:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 8, f"{h:.0f}", ha="center", va="bottom", fontsize=7)
    axes[1].set_xticks(xs11, [f"I{i}" for i in range(len(its_lj))])
    axes[1].set_ylabel("Boundary Messages (MB)")
    axes[1].set_title("LiveJournal (P=16)")
    axes[1].legend(loc="upper right")
    axes[1].grid(axis="x", visible=False)
    fig.suptitle("03 · Boundary-Node Message Volume per Iteration", fontsize=11, fontweight="bold", y=1.02)
    save(fig, "03_boundary_messages_per_iter.png")

    # 4. Node Move Dynamics per Iteration (3 panels)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    for ax, ds_name, run, unit, div in (
        (axes[0], "DBLP", dblp_c, "Moves (thousands)", 1e3),
        (axes[1], "Amazon", amaz_c, "", 1e3),
        (axes[2], "LiveJournal", lj_c, "Moves (millions)", 1e6),
    ):
        its = run["log"]["iterations"]
        xs_i = np.arange(len(its))
        copy_v = np.array([it["copy"] for it in its]) / div
        leave_v = np.array([it["leave"] for it in its]) / div
        trans_v = np.array([it["transfer"] for it in its]) / div
        ax.bar(xs_i, copy_v, color=C1, label="Copy (join)")
        ax.bar(xs_i, leave_v, bottom=copy_v, color=C2, label="Leave")
        ax.bar(xs_i, trans_v, bottom=copy_v + leave_v, color=C4, label="Transfer")
        ax.set_xticks(xs_i, [f"I{i}" for i in range(len(its))])
        if unit:
            ax.set_ylabel(unit)
        ax.set_title(ds_name)
        ax.grid(axis="x", visible=False)
    axes[2].legend(loc="upper right", fontsize=8)
    fig.suptitle("04 · Node Move Dynamics Across Iterations", fontsize=11, fontweight="bold", y=1.02)
    save(fig, "04_node_move_dynamics.png")

    # 5. Wall Time vs Pure Compute Time per Iteration (3 panels)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    for ax, ds_name, run in (
        (axes[0], "DBLP (284 stages)", dblp_c),
        (axes[1], "Amazon (243 stages)", amaz_c),
        (axes[2], "LiveJournal (847 stages)", lj_c),
    ):
        its = run["log"]["iterations"]
        xs_i = np.arange(len(its))
        wall = [it["secs"] for it in its]
        comp = [it["compute_secs_a"] + it["compute_secs_b"] for it in its]
        w = 0.38
        ax.bar(xs_i - w / 2, wall, w, color=C1, label="Wall time (incl. WAN)")
        ax.bar(xs_i + w / 2, comp, w, color=C3, label="Pure Numba compute")
        ax.set_xticks(xs_i, [f"I{i}" for i in range(len(its))])
        ax.set_title(ds_name)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Seconds per Iteration")
    axes[2].legend(loc="upper left", fontsize=7.5)
    fig.suptitle("05 · Iteration Wall Time vs. Pure Numba Compute Time", fontsize=11, fontweight="bold", y=1.02)
    save(fig, "05_stage_time_vs_compute.png")

    # 6. Quality Metrics Comparison across all 3 datasets
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8))
    metrics = [("f1", "Average F1"), ("onmi_max", "ONMI (max)"), ("onmi_lfk", "ONMI (LFK)")]
    x = np.arange(3)
    w = 0.26
    clus_runs = [dblp_c, amaz_c, lj_c]
    single_runs = [dblp_s, amaz_s, lj_l]
    lf_runs = [dblp_lf, amaz_lf, None]
    for ax, (mkey, mtitle) in zip(axes, metrics):
        v_clus = [r["eval"][mkey] for r in clus_runs]
        v_sing = [r["eval"][mkey] for r in single_runs]
        b1 = ax.bar(x - w, v_clus, w * 0.92, color=C1, label="2-Node Cluster (Yours)")
        b2 = ax.bar(x, v_sing, w * 0.92, color=C3, label="Single-Machine Ref")
        for i, r in enumerate(lf_runs):
            if r is not None:
                val = r["eval"][mkey]
                b3 = ax.bar(x[i] + w, val, w * 0.92, color=C2, label="LazyFox C++" if i == 0 else None)
                ax.text(x[i] + w, val + 0.01, f"{val:.3f}", ha="center", va="bottom", fontsize=6.8)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=6.8)
        ax.set_xticks(x, ["DBLP", "Amazon", "LiveJournal"])
        ax.set_ylim(0, 0.85)
        ax.set_title(mtitle)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper right", fontsize=7.2)
    fig.suptitle("06 · Community Quality Across All 3 Datasets", fontsize=11, fontweight="bold", y=1.02)
    save(fig, "06_quality_metrics_comparison.png")

    # 7. F1 Precision / Recall Decomposition (all 3 datasets)
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    cats = ["F1 (Truth→Detected)\n[Recall]", "F1 (Detected→Truth)\n[Precision]", "Average F1\n[Symmetric]"]
    x = np.arange(len(cats))
    w = 0.25
    for idx, (lbl, col, r) in enumerate([("DBLP", C1, dblp_c), ("Amazon", C2, amaz_c), ("LiveJournal", C3, lj_c)]):
        vals = [r["eval"]["f1_truth_to_detected"], r["eval"]["f1_detected_to_truth"], r["eval"]["f1"]]
        bars = ax.bar(x + (idx - 1) * w, vals, w * 0.92, color=col, label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x, cats)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Score")
    ax.set_title("07 · F1 Decomposition: Recall vs. Precision")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    save(fig, "07_f1_precision_recall_breakdown.png")

    # 8. Runtime & Shuffle Comparison (all 3 datasets)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))
    x = np.arange(3)
    w = 0.34
    rt_local = [dblp_l["log"]["total_secs"] / 60, amaz_l["log"]["total_secs"] / 60, lj_l["log"]["total_secs"] / 60]
    rt_clus = [dblp_c["log"]["total_secs"] / 60, amaz_c["log"]["total_secs"] / 60, lj_c["log"]["total_secs"] / 60]
    b1 = axes[0].bar(x - w / 2, rt_local, w, color=C3, label="Single-Machine Local")
    b2 = axes[0].bar(x + w / 2, rt_clus, w, color=C1, label="2-Node Cluster (WSL2+EC2)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 3, f"{h:.1f}m", ha="center", va="bottom", fontsize=7.2)
    axes[0].set_xticks(x, ["DBLP", "Amazon", "LiveJournal"])
    axes[0].set_ylabel("Wall Time (minutes)")
    axes[0].set_title("Wall Time Comparison")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].grid(axis="x", visible=False)

    sh_clus = [dblp_c["log"]["shuffle_bytes"] / 1e6, amaz_c["log"]["shuffle_bytes"] / 1e6, lj_c["log"]["shuffle_bytes"] / 1e6]
    bars_sh = axes[1].bar(x, sh_clus, 0.5, color=[C1, C2, C3])
    for bar in bars_sh:
        h = bar.get_height()
        lbl = f"{h / 1000:.2f} GB" if h >= 1000 else f"{h:.1f} MB"
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 40, lbl, ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x, ["DBLP (284 stg)", "Amazon (243 stg)", "LiveJournal (847 stg)"])
    axes[1].set_ylabel("Total Spark Shuffle (MB)")
    axes[1].set_title("Spark Shuffle Volume (2-Node Cluster)")
    axes[1].grid(axis="x", visible=False)
    fig.suptitle("08 · Execution Time & Spark Shuffle Volume", fontsize=11, fontweight="bold", y=1.02)
    save(fig, "08_runtime_and_shuffle_comparison.png")

    # 9. Phase Time Breakdown (Normalized %)
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    runs_ph = [("DBLP\n(28.4 min)", dblp_c), ("Amazon\n(18.6 min)", amaz_c), ("LiveJournal\n(229.5 min)", lj_c)]
    tri_p, ini_p, itr_p = [], [], []
    for _, r in runs_ph:
        ph = r["log"]["phases"]
        tot = ph["triangles"]["secs"] + ph["init"]["secs"] + ph["iterate"]["secs"]
        tri_p.append(100 * ph["triangles"]["secs"] / tot)
        ini_p.append(100 * ph["init"]["secs"] / tot)
        itr_p.append(100 * ph["iterate"]["secs"] / tot)
    y = np.arange(len(runs_ph))
    ax.barh(y, tri_p, height=0.48, color=C3, label="Triangles")
    ax.barh(y, ini_p, left=tri_p, height=0.48, color=C4, label="LFMIS Init")
    ax.barh(y, itr_p, left=np.array(tri_p) + np.array(ini_p), height=0.48, color=C1, label="WCC Iterate")
    for i in range(len(runs_ph)):
        ax.text(tri_p[i] + ini_p[i] + itr_p[i] / 2, y[i], f"{itr_p[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
    ax.set_yticks(y, [lbl for lbl, _ in runs_ph])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of Runtime (%)")
    ax.set_title("09 · End-to-End Phase Time Breakdown (2-Node Cluster)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    save(fig, "09_phase_time_breakdown.png")

    # 10. Cover & Overlap Statistics (all 3 datasets)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    x = np.arange(3)
    w = 0.34
    runs_all = [dblp_c, amaz_c, lj_c]
    cov = [r["eval"]["coverage"] * 100 for r in runs_all]
    ovl = [r["eval"]["overlapping_nodes"] / r["eval"]["covered_nodes"] * 100 for r in runs_all]
    b1 = axes[0].bar(x - w / 2, cov, w, color=C1, label="Node Coverage (%)")
    b2 = axes[0].bar(x + w / 2, ovl, w, color=C5, label="Overlapping / Covered (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(x, ["DBLP", "Amazon", "LiveJournal"])
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title("Node Coverage & Overlap Share")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(axis="x", visible=False)

    m_det = [r["eval"]["memberships_per_covered_node"] for r in runs_all]
    s_mean = [r["eval"]["size_mean"] for r in runs_all]
    b3 = axes[1].bar(x - w / 2, m_det, w, color=C3, label="Memberships / Covered Node")
    b4 = axes[1].bar(x + w / 2, s_mean, w, color=C2, label="Mean Community Size")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xticks(x, ["DBLP", "Amazon", "LiveJournal"])
    axes[1].set_ylim(0, 10)
    axes[1].set_ylabel("Count")
    axes[1].set_title("Memberships & Community Size")
    axes[1].legend(loc="upper left", fontsize=8)
    axes[1].grid(axis="x", visible=False)
    fig.suptitle("10 · Detected Community & Overlap Statistics", fontsize=11, fontweight="bold", y=1.02)
    save(fig, "10_cover_and_overlap_stats.png")

    # 11. Single-Machine vs Multi-Machine Equivalence Proof
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))
    # Panel A: Quality Parity (F1, ONMI max, ONMI LFK)
    ds_names = ["DBLP", "Amazon", "LiveJournal"]
    pairs = [(dblp_s, dblp_c), (amaz_s, amaz_c), (lj_l, lj_c)]
    x = np.arange(3)
    w = 0.34
    # Plot F1 and ONMI(LFK) side by side as parity check
    f1_s = [s["eval"]["f1"] for s, _ in pairs]
    f1_m = [m["eval"]["f1"] for _, m in pairs]
    onmi_s = [s["eval"]["onmi_lfk"] for s, _ in pairs]
    onmi_m = [m["eval"]["onmi_lfk"] for _, m in pairs]
    axes[0].bar(x - w / 2, f1_s, w, color=C3, label="Single-Machine F1")
    axes[0].bar(x + w / 2, f1_m, w, color=C1, label="2-Node Cluster F1")
    axes[0].plot(x - w / 2, onmi_s, "o--", color=C2, lw=1.8, label="Single-Machine ONMI(LFK)")
    axes[0].plot(x + w / 2, onmi_m, "s-", color=C5, lw=1.8, label="2-Node Cluster ONMI(LFK)")
    for i in range(3):
        diff_f1 = abs(f1_m[i] - f1_s[i])
        axes[0].text(x[i], max(f1_s[i], f1_m[i]) + 0.02, f"ΔF1={diff_f1:.4f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[0].set_xticks(x, ds_names)
    axes[0].set_ylim(0, 0.85)
    axes[0].set_ylabel("Metric Score")
    axes[0].set_title("Quality Parity (Single vs. 2-Node Cluster)")
    axes[0].legend(loc="upper right", fontsize=7.3)
    axes[0].grid(axis="x", visible=False)

    # Panel B: Community Count Parity (log scale)
    c_s = [s["eval"]["communities"] for s, _ in pairs]
    c_m = [m["eval"]["communities"] for _, m in pairs]
    b1 = axes[1].bar(x - w / 2, c_s, w, color=C3, label="Single-Machine")
    b2 = axes[1].bar(x + w / 2, c_m, w, color=C1, label="2-Node Cluster")
    axes[1].set_yscale("log")
    for i in range(3):
        axes[1].text(x[i] - w / 2, c_s[i] * 1.12, f"{c_s[i]:,}", ha="center", va="bottom", fontsize=6.8, rotation=15)
        axes[1].text(x[i] + w / 2, c_m[i] * 1.12, f"{c_m[i]:,}", ha="center", va="bottom", fontsize=6.8, rotation=15)
    axes[1].set_xticks(x, ds_names)
    axes[1].set_ylim(1e4, 3e6)
    axes[1].set_ylabel("Detected Communities (log scale)")
    axes[1].set_title("Community Count Equivalence")
    axes[1].legend(loc="upper left", fontsize=8)
    axes[1].grid(axis="x", visible=False)
    fig.suptitle("11 · Single-Machine vs. Multi-Machine Result Equivalence", fontsize=11, fontweight="bold", y=1.02)
    save(fig, "11_single_vs_multi_machine_equivalence.png")

    print(f"Generated 11 plots in {OUT}")


if __name__ == "__main__":
    main()
