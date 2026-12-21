"""E6: accuracy and cost of partition-aware triangle estimation.

For a dataset and partition store, compare per-node triangle counts / LazyFox CC from
(a) the exact single-machine oracle and (b) the partition-local estimator (no halo),
and report what an exact distributed count would have to replicate (ghost-ghost
adjacency = halo).

    python experiments/triangle_accuracy.py --dataset lj --P 8 --partitioner ldg
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from bd34 import engine as E
from bd34 import graph as G
from bd34 import graph_io as io
from bd34.cli import DATA, RESULTS, store_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--P", type=int, default=8)
    ap.add_argument("--partitioner", default="ldg")
    a = ap.parse_args()
    src, dst, _, meta = io.load_processed(DATA, a.dataset)
    n = meta["n"]
    ip, ix = G.build_csr(src, dst, n)
    del src, dst
    t0 = time.perf_counter()
    exact = G.triangle_counts(ip, ix).astype(np.float64)
    t_exact = time.perf_counter() - t0
    deg = np.diff(ip)
    del ix
    sdir = store_dir(a.dataset, a.partitioner, a.P)
    eng = E.LocalEngine(sdir, a.P)
    t0 = time.perf_counter()
    aggs = eng.stage("triangles", {"mode": "estimate"})
    t_est = time.perf_counter() - t0
    est = np.zeros(n)
    for g in aggs:
        est[g["gid"]] = g["tri"]
    cc_e, cc_x = G.lazyfox_cc(est, deg), G.lazyfox_cc(exact, deg)
    pos_e = G.rank_positions(G.lazyfox_order(cc_e, deg))
    pos_x = G.rank_positions(G.lazyfox_order(cc_x, deg))
    mask = deg > 1
    pm = json.loads((sdir / "partition_metrics.json").read_text())
    rel_err = np.abs(est[mask] - exact[mask]) / np.maximum(exact[mask], 1)
    out = {
        "dataset": a.dataset, "P": a.P, "partitioner": a.partitioner,
        "triangles_exact": float(exact.sum() / 3), "triangles_estimated": float(est.sum() / 3),
        "total_rel_error": float(abs(est.sum() - exact.sum()) / exact.sum()),
        "node_median_rel_error": float(np.median(rel_err)),
        "node_mean_abs_cc_error": float(np.abs(cc_e - cc_x)[mask].mean()),
        "nodes_exact_fraction": float((np.abs(est - exact) < 1e-9).mean()),
        "spearman_cc": float(spearmanr(cc_e[mask], cc_x[mask]).statistic),
        "spearman_order": float(spearmanr(pos_e, pos_x).statistic),
        "ghost_pair_fraction": float(sum(g["ghost_pairs"] for g in aggs) / max(sum(g["pairs"] for g in aggs), 1)),
        "cut_fraction": pm["cut_fraction"],
        "halo_bytes_exact_mode": pm["halo_bytes_int32"],
        "store_bytes": pm.get("store_bytes"),
        "secs_exact_single_machine": t_exact, "secs_estimate_partitions_sequential": t_est,
    }
    od = RESULTS / "triangles"
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{a.dataset}_{a.partitioner}_P{a.P}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
