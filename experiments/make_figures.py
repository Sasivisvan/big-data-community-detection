"""Aggregate results/**.json into results/summary.json, results/SUMMARY.md and figures.

    python experiments/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
ORDER = ["eu", "amazon", "dblp", "lj", "orkut"]
NAMES = {"eu": "Eu-core", "amazon": "Amazon", "dblp": "DBLP", "lj": "LiveJournal", "orkut": "Orkut"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 200})


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def collect():
    runs = {}
    for ev in sorted(RES.glob("runs/*/*/eval.json")):
        e = load(ev)
        lg = load(ev.parent / "log.json") or {}
        runs.setdefault(e["dataset"], {})[e["tag"]] = {"eval": e, "log": lg}
    data = {"datasets": {d: load(RES / "datasets" / f"{d}.json") for d in ORDER if (RES / "datasets" / f"{d}.json").exists()},
            "triangles": {p.stem: load(p) for p in sorted((RES / "triangles").glob("*.json"))},
            "partitions": {p.stem: load(p) for p in sorted((RES / "partitions").glob("*.json"))},
            "runs": runs}
    return data


def main_tag(runs_ds):
    for t in ("spark_ldg_P8_R16_estimate_c4", "spark_ldg_P8_R986_estimate_c4"):
        if t in runs_ds:
            return t
    return None


def lazyfox_tag(runs_ds):
    t = [k for k in runs_ds if k.startswith("lazyfox_")]
    return t[0] if t else None


def fig_quality(data):
    ds = [d for d in ORDER if d in data["runs"] and main_tag(data["runs"][d])]
    if not ds:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, key, title in ((axes[0], "f1", "Average F1 vs ground truth"), (axes[1], "onmi_max", "Overlapping NMI (max)")):
        w = 0.38
        for i, d in enumerate(ds):
            r = data["runs"][d]
            ours = r[main_tag(r)]["eval"][key]
            lf = r.get(lazyfox_tag(r) or "", {}).get("eval", {}).get(key)
            ax.bar(i - w / 2, ours, w * 0.92, color=C1, label="D-LazyFox (Spark)" if i == 0 else None)
            if lf is not None:
                ax.bar(i + w / 2, lf, w * 0.92, color=C2, label="LazyFox C++" if i == 0 else None)
            ax.text(i - w / 2, ours + 0.01, f"{ours:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
            if lf is not None:
                ax.text(i + w / 2, lf + 0.01, f"{lf:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_xticks(range(len(ds)), [NAMES[d] for d in ds], fontsize=8)
        ax.set_title(title, fontsize=9, color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "quality.png", facecolor="white")
    plt.close(fig)


def fig_scaling(data):
    series = []
    for d in ("lj", "orkut"):
        r = data["runs"].get(d, {})
        pts = sorted((int(t.rsplit("_c", 1)[1]), v["eval"]["total_secs"]) for t, v in r.items()
                     if t.startswith("spark_ldg_P8_R16_estimate_c"))
        if len(pts) >= 2:
            series.append((d, pts))
    if not series:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for (d, pts), col in zip(series, (C1, C2)):
        c, t = zip(*pts)
        axes[0].plot(c, [x / 60 for x in t], marker="o", color=col, linewidth=2, markersize=5, label=NAMES[d])
        base = t[0] * c[0]
        axes[1].plot(c, [base / x for x in t], marker="o", color=col, linewidth=2, markersize=5, label=NAMES[d])
    allc = sorted({c for _, p in series for c, _ in p})
    axes[1].plot(allc, allc, color=INK2, linestyle=":", linewidth=1, label="ideal")
    axes[0].set(xlabel="Spark cores (local[k])", ylabel="runtime (min)", xticks=allc)
    axes[1].set(xlabel="Spark cores (local[k])", ylabel="speed-up vs. 1 core", xticks=allc)
    axes[0].set_title("Strong scaling: runtime", fontsize=9)
    axes[1].set_title("Strong scaling: speed-up", fontsize=9)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "scaling.png", facecolor="white")
    plt.close(fig)


def fig_convergence(data):
    ds = [d for d in ("dblp", "lj", "orkut") if d in data["runs"] and main_tag(data["runs"][d])]
    if not ds:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for d, col in zip(ds, (C1, C2, C3)):
        its = data["runs"][d][main_tag(data["runs"][d])]["log"].get("iterations", [])
        if not its:
            continue
        w = [x["wcc"] for x in its]
        mv = [x["copy"] + x["transfer"] + x["leave"] for x in its]
        n = data["runs"][d][main_tag(data["runs"][d])]["log"].get("n", 1)
        axes[0].plot(range(1, len(w) + 1), [x / w[-1] for x in w], marker="o", markersize=4, color=col,
                     linewidth=2, label=NAMES[d])
        axes[1].plot(range(1, len(mv) + 1), [100 * x / n for x in mv], marker="o", markersize=4, color=col,
                     linewidth=2, label=NAMES[d])
    axes[0].set(xlabel="iteration", ylabel="WCC-hat / final")
    axes[1].set(xlabel="iteration", ylabel="nodes moved (% of n)")
    axes[0].set_title("Objective per iteration", fontsize=9)
    axes[1].set_title("Membership changes per iteration", fontsize=9)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "convergence.png", facecolor="white")
    plt.close(fig)


def fig_partition(data):
    rows = []
    for d in ("lj", "orkut"):
        r = data["runs"].get(d, {})
        for tag, lab in (("spark_hash_P8_R16_estimate_c4", "hash P=8"), ("spark_ldg_P8_R16_estimate_c4", "LDG P=8")):
            if tag in r:
                lg, ev = r[tag]["log"], r[tag]["eval"]
                pm = lg.get("partition_metrics") or {}
                msg = sum(i["msg_bytes"] for i in lg.get("iterations", [])) / 1e6
                rows.append((f"{NAMES[d]}\n{lab}", pm.get("cut_fraction", 0) * 100, msg,
                             max(lg.get("shuffle_bytes", 0), 0) / 1e6, ev["total_secs"] / 60))
    if len(rows) < 2:
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
    labels = [r[0] for r in rows]
    cols = [C2 if "hash" in l else C1 for l in labels]
    for ax, idx, title, unit in ((axes[0], 1, "Edge cut", "% of edges"), (axes[1], 3, "Spark shuffle volume", "MB"),
                                 (axes[2], 4, "Runtime", "min")):
        vals = [r[idx] for r in rows]
        ax.bar(range(len(rows)), vals, 0.6, color=cols)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(rows)), labels, fontsize=6.5)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel(unit)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "partitioning.png", facecolor="white")
    plt.close(fig)


def fig_rounds(data):
    ds = []
    for d in ("amazon", "dblp", "lj"):
        r = data["runs"].get(d, {})
        pts = []
        for t, v in r.items():
            if t.startswith("local_ldg_P8_R") and t.endswith("_estimate"):
                pts.append((int(t.split("_R")[1].split("_")[0]), v["eval"]["f1"], v["eval"]["total_secs"]))
        if len(pts) >= 3:
            ds.append((d, sorted(pts)))
    if not ds:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for (d, pts), col in zip(ds, (C1, C2, C3)):
        R, f1, t = zip(*pts)
        axes[0].plot(R, f1, marker="o", color=col, linewidth=2, markersize=5, label=NAMES[d])
        axes[1].plot(R, t, marker="o", color=col, linewidth=2, markersize=5, label=NAMES[d])
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("rounds per iteration R  (queue size = n / R)")
    axes[0].set(ylabel="average F1")
    axes[1].set(ylabel="runtime (s, local engine)")
    axes[1].set_yscale("log")
    axes[0].set_title("Quality vs. synchronisation granularity", fontsize=9)
    axes[1].set_title("Cost vs. synchronisation granularity", fontsize=9)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "rounds.png", facecolor="white")
    plt.close(fig)


def fmt_secs(s):
    return f"{s / 60:.1f} min" if s >= 120 else f"{s:.1f} s"


def summary_md(data):
    L = ["# BD-34 results summary", "", "Generated by `experiments/make_figures.py` from `results/**.json`.", ""]
    L += ["## Datasets", "", "| Dataset | n | m | triangles | avg CC | GT comms (top-5000) |", "|---|---|---|---|---|---|"]
    for d, s in data["datasets"].items():
        L.append(f"| {NAMES[d]} | {s['n']:,} | {s['m']:,} | {s['triangles']:,} | {s['avg_cc']:.3f} | {s.get('truth_communities', '')} |")
    L += ["", "## All runs", "", "| Dataset | Run | Time | Iter | Communities | F1 | ONMI(max) | ONMI(LFK) | Agreement ONMI w/ LazyFox |",
          "|---|---|---|---|---|---|---|---|---|"]
    for d in ORDER:
        for tag, v in sorted(data["runs"].get(d, {}).items()):
            e, lg = v["eval"], v["log"]
            it = len(lg.get("iterations", [])) or e.get("iterations", "")
            ag = e.get("agreement_with_lazyfox", {}).get("onmi_max")
            L.append(f"| {NAMES[d]} | `{tag}` | {fmt_secs(e['total_secs'])} | {it} | {e['communities']:,} | "
                     f"{e['f1']:.3f} | {e['onmi_max']:.3f} | {e['onmi_lfk']:.3f} | {'' if ag is None else f'{ag:.4f}'} |")
    L += ["", "## Partition-aware triangle estimation", "",
          "| Store | cut | ghost-pair share | total rel. err | Spearman(CC) | Spearman(order) | halo (exact mode) |",
          "|---|---|---|---|---|---|---|"]
    for k, t in data["triangles"].items():
        L.append(f"| {k} | {t['cut_fraction']:.1%} | {t['ghost_pair_fraction']:.1%} | {t['total_rel_error']:.2%} | "
                 f"{t['spearman_cc']:.4f} | {t['spearman_order']:.4f} | {t['halo_bytes_exact_mode'] / 1e6:,.0f} MB |")
    L += ["", "## Partitions", "", "| Store | P | cut | replication | edge balance | store |", "|---|---|---|---|---|---|"]
    for k, p in data["partitions"].items():
        L.append(f"| {k} | {p['P']} | {p['cut_fraction']:.1%} | {p['replication_factor']:.2f} | "
                 f"{p['edge_balance']:.2f} | {p.get('store_bytes', 0) / 1e6:,.0f} MB |")
    (RES / "SUMMARY.md").write_text("\n".join(L) + "\n")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    data = collect()
    (RES / "summary.json").write_text(json.dumps(data, indent=1, default=str))
    for f in (fig_quality, fig_scaling, fig_convergence, fig_partition, fig_rounds):
        try:
            f(data)
        except Exception as ex:  # keep going: partial results are normal while experiments run
            print(f"{f.__name__}: {ex}")
    summary_md(data)
    print("wrote", RES / "SUMMARY.md", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
