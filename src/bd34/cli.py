"""Command line interface:  python -m bd34 <command> ...

    download    fetch SNAP files into data/raw (any OS)
    preprocess  raw SNAP file -> processed Parquet graph (Spark or local engine)
    partition   build a partition store (hash | ldg, optional halo for exact triangles)
    run         run D-LazyFox (Spark or local engine), evaluate, write results
    lazyfox     run the official LazyFox C++ baseline on the same processed graph
    stats       dataset statistics (n, m, triangles, ground truth)

Every run writes ``results/runs/<dataset>/<tag>/{log.json,eval.json}``; covers go to
``data/outputs`` (not committed, they can be large).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("BD34_DATA", ROOT / "data"))
# BD34_RESULTS keeps the results of another machine apart from the committed ones (experiments/run_big.sh)
RESULTS = Path(os.environ.get("BD34_RESULTS", ROOT / "results"))

SNAP = "https://snap.stanford.edu/data/"
DOWNLOADS = {
    "eu": ["email-Eu-core.txt.gz", "email-Eu-core-department-labels.txt.gz"],
    "amazon": ["bigdata/communities/com-amazon.ungraph.txt.gz", "bigdata/communities/com-amazon.top5000.cmty.txt.gz"],
    "dblp": ["bigdata/communities/com-dblp.ungraph.txt.gz", "bigdata/communities/com-dblp.top5000.cmty.txt.gz"],
    "lj": ["bigdata/communities/com-lj.ungraph.txt.gz", "bigdata/communities/com-lj.top5000.cmty.txt.gz"],
    "orkut": ["bigdata/communities/com-orkut.ungraph.txt.gz", "bigdata/communities/com-orkut.top5000.cmty.txt.gz"],
}

DATASETS = {
    "eu":     {"raw": "email-Eu-core.txt.gz", "gt": "email-Eu-core-department-labels.txt.gz", "gt_type": "labels",
               "url": "https://snap.stanford.edu/data/email-Eu-core.html"},
    "amazon": {"raw": "com-amazon.ungraph.txt.gz", "gt": "com-amazon.top5000.cmty.txt.gz", "gt_type": "cmty",
               "url": "https://snap.stanford.edu/data/com-Amazon.html"},
    "dblp":   {"raw": "com-dblp.ungraph.txt.gz", "gt": "com-dblp.top5000.cmty.txt.gz", "gt_type": "cmty",
               "url": "https://snap.stanford.edu/data/com-DBLP.html"},
    "lj":     {"raw": "com-lj.ungraph.txt.gz", "gt": "com-lj.top5000.cmty.txt.gz", "gt_type": "cmty",
               "url": "https://snap.stanford.edu/data/com-LiveJournal.html"},
    "orkut":  {"raw": "com-orkut.ungraph.txt.gz", "gt": "com-orkut.top5000.cmty.txt.gz", "gt_type": "cmty",
               "url": "https://snap.stanford.edu/data/com-Orkut.html"},
}


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items() if not isinstance(v, np.ndarray) or v.size < 64}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def store_dir(ds, partitioner, P, halo=False):
    return DATA / "stores" / f"{ds}_{partitioner}_P{P}{'_halo' if halo else ''}"


def load_truth(ds, node_ids):
    from . import graph_io as io
    spec = DATASETS[ds]
    path = DATA / "raw" / spec["gt"]
    if spec["gt_type"] == "labels":
        return io.read_labels_as_cover(path, node_ids)
    return io.read_communities(path, node_ids)


def machine_info():
    import multiprocessing
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "cpus": multiprocessing.cpu_count(), "machine": platform.machine()}
    try:
        if sys.platform == "darwin":
            info["ram_gb"] = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 2**30
            info["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"]).decode().strip()
        elif sys.platform.startswith("linux"):
            mem = next(l for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal"))
            info["ram_gb"] = round(int(mem.split()[1]) / 2**20, 1)
            info["cpu"] = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                                if l.startswith("model name")), None)
    except Exception:
        pass
    return info


# -------------------------------------------------------------------------- commands
def cmd_download(a):
    """Cross-platform (Windows/macOS/Linux) resumable download of the SNAP files."""
    import gzip
    import urllib.request
    raw = DATA / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for rel in DOWNLOADS[a.dataset]:
        url, f = SNAP + rel, raw / Path(rel).name
        try:
            with gzip.open(f) as g:
                while g.read(1 << 24):
                    pass
            print(f"[skip] {f.name}")
            continue
        except Exception:
            pass
        have = f.stat().st_size if f.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        print(f"[get ] {url}")
        with urllib.request.urlopen(req, timeout=60) as r, open(f, "ab" if have and r.status == 206 else "wb") as o:
            done = 0
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                o.write(b)
                done += len(b)
                if done % (50 << 20) < (1 << 20):
                    print(f"       {done >> 20} MiB")
        print(f"[ok  ] {f.name} {f.stat().st_size >> 20} MiB")


def cmd_preprocess(a):
    from . import graph_io as io
    raw = DATA / "raw" / DATASETS[a.dataset]["raw"]
    if a.engine == "spark":
        from .spark_preprocess import preprocess_spark
        from .spark_utils import get_spark
        spark = get_spark(a.master, app=f"bd34-preprocess-{a.dataset}", driver_memory=a.driver_memory,
                          local_dir=str(DATA / "spark-tmp"))
        meta = preprocess_spark(spark, str(raw), str(DATA), a.dataset)
        spark.stop()
    else:
        meta = io.preprocess_local(raw, DATA, a.dataset)
    print(json.dumps(meta, indent=1))


def cmd_partition(a):
    from . import graph as G
    from . import graph_io as io
    from . import partition as PT
    t0 = time.perf_counter()
    src, dst, ids, meta = io.load_processed(DATA, a.dataset)
    ip, ix = G.build_csr(src, dst, meta["n"])
    del src, dst
    t1 = time.perf_counter()
    part = PT.make_partition(a.partitioner, ip, ix, a.P)
    t2 = time.perf_counter()
    metrics = PT.partition_metrics(ip, ix, part, a.P)
    out = store_dir(a.dataset, a.partitioner, a.P, a.halo)
    smeta = PT.build_store(out, ip, ix, part, a.P, halo=a.halo)
    metrics.update({"csr_secs": t1 - t0, "partition_secs": t2 - t1,
                    "store_secs": time.perf_counter() - t2, "store_bytes": smeta["store_bytes"],
                    "dataset": a.dataset, "partitioner": a.partitioner})
    (out / "partition_metrics.json").write_text(json.dumps(metrics, indent=1))
    dst_ = RESULTS / "partitions"
    dst_.mkdir(parents=True, exist_ok=True)
    (dst_ / f"{out.name}.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))


def cmd_run(a):
    from . import engine as E
    from . import graph_io as io
    from . import metrics as M
    meta = json.loads((DATA / "processed" / a.dataset / "meta.json").read_text())
    n = meta["n"]
    sdir = store_dir(a.dataset, a.partitioner, a.P, a.triangles == "exact")
    if not sdir.exists():
        raise SystemExit(f"store {sdir} missing: run `python -m bd34 partition` first")
    oracle = None
    if a.triangles == "oracle":
        from . import graph as G
        src, dst, _, _ = io.load_processed(DATA, a.dataset)
        ip, ix = G.build_csr(src, dst, n)
        oracle = G.triangle_counts(ip, ix)
        del ip, ix, src, dst
    cfg = E.Config(rounds=a.rounds, threshold=a.threshold, max_iter=a.max_iter, triangles=a.triangles,
                   queue_size=a.queue_size)
    spark = None
    t0 = time.perf_counter()
    if a.engine == "spark":
        from .spark_utils import get_spark
        spark = get_spark(a.master, app=f"bd34-{a.dataset}", driver_memory=a.driver_memory,
                          executor_memory=a.executor_memory, task_threads=a.task_threads,
                          local_dir=str(DATA / "spark-tmp"), driver_host=a.driver_host)
        eng = E.SparkEngine(spark, sdir, a.P)
    else:
        eng = E.LocalEngine(sdir, a.P)
    t_start = time.perf_counter()
    res = E.run_dlazyfox(eng, n, cfg, oracle_tri=oracle)
    t_total = time.perf_counter() - t_start
    stage_times = getattr(eng, "stage_times", [])
    eng.close()
    if spark is not None:
        spark.stop()
    tag = a.tag or f"{a.engine}_{a.partitioner}_P{a.P}_R{a.rounds}_{a.triangles}" + (
        f"_c{a.master.split('[')[-1].rstrip(']')}" if a.engine == "spark" else "")
    out = RESULTS / "runs" / a.dataset / tag
    out.mkdir(parents=True, exist_ok=True)
    node_ids = np.load(DATA / "processed" / a.dataset / "node_ids.npy")
    cover_path = DATA / "outputs" / a.dataset / f"{tag}.cmty.txt"
    cover_path.parent.mkdir(parents=True, exist_ok=True)
    io.write_cover(cover_path, res.cover, node_ids)
    log = res.log
    log.pop("tri", None)
    log.update({"dataset": a.dataset, "n": n, "m": meta["m"], "tag": tag, "master": a.master if spark else None,
                "total_secs": t_total, "wall_secs_incl_startup": time.perf_counter() - t0,
                "stage_count": len(stage_times), "spark_state_mode": getattr(eng, "state_mode", None),
                "stage_secs_total": float(sum(s for _, s in stage_times)), "machine": machine_info(),
                "partition_metrics": json.loads((sdir / "partition_metrics.json").read_text())
                if (sdir / "partition_metrics.json").exists() else None,
                "cover_sha256": file_sha256(cover_path),   # equal hashes = identical communities
                "cover_file": str(cover_path.relative_to(ROOT)) if cover_path.is_relative_to(ROOT) else str(cover_path)})
    (out / "log.json").write_text(json.dumps(_jsonable(log), indent=1))
    ev = {"tag": tag, "dataset": a.dataset, "total_secs": t_total}
    ev.update(M.cover_stats(res.cover, n))
    truth = load_truth(a.dataset, node_ids)
    ev.update({"truth_" + k: v for k, v in M.cover_stats(truth).items()})
    ev.update(M.evaluate(res.cover, truth))
    lf = _latest_lazyfox_cover(a.dataset)
    if lf is not None:
        ev["agreement_with_lazyfox"] = M.onmi(res.cover, lf[0]).as_dict()
        ev["agreement_with_lazyfox"]["f1"] = M.avg_f1(res.cover, lf[0])["f1"]
        ev["lazyfox_reference"] = lf[1]
    (out / "eval.json").write_text(json.dumps(_jsonable(ev), indent=1))
    print(json.dumps(_jsonable(ev), indent=1))


def _latest_lazyfox_cover(ds):
    from . import graph_io as io
    files = sorted(glob.glob(str(DATA / "outputs" / ds / "lazyfox_*.cmty.dense.txt")), key=os.path.getmtime)
    if not files:
        return None
    return [c for c in io.read_communities(files[-1]) if len(c) >= 2], Path(files[-1]).name


def cmd_lazyfox(a):
    """Run the official LazyFox binary on the dense-relabelled processed graph."""
    from . import graph_io as io
    from . import metrics as M
    src, dst, node_ids, meta = io.load_processed(DATA, a.dataset)
    n = meta["n"]
    work = DATA / "lazyfox" / a.dataset
    work.mkdir(parents=True, exist_ok=True)
    ef = work / "edges_dense.txt"
    if not ef.exists():
        np.savetxt(ef, np.stack([src, dst], 1), fmt="%d", delimiter="\t")
    del src, dst
    q = a.queue_size or max(1, n // a.rounds)
    outd = work / f"q{q}_t{a.threads}"
    binary = ROOT / "bin" / ("LazyFox.exe" if os.name == "nt" else "LazyFox")
    cmd = [str(binary), "--input-graph", str(ef), "--output-dir", str(outd), "--queue-size", str(q),
           "--thread-count", str(a.threads), "--wcc-threshold", str(a.threshold), "--disable-dumping"]
    if sys.platform == "darwin":
        cmd = ["/usr/bin/time", "-l"] + cmd        # records peak memory (max RSS)
    elif sys.platform.startswith("linux") and os.path.exists("/usr/bin/time"):
        cmd = ["/usr/bin/time", "-v"] + cmd
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    secs = time.perf_counter() - t0
    import re
    mrss = re.search(r"(\d+)\s+maximum resident set size", proc.stderr or "")
    max_rss = int(mrss.group(1)) if mrss else None   # bytes on macOS
    if max_rss is None:                              # GNU time reports kilobytes
        mrss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", proc.stderr or "")
        max_rss = int(mrss.group(1)) * 1024 if mrss else None
    if proc.returncode != 0:
        print(proc.stdout[-2000:], proc.stderr[-2000:])
        raise SystemExit("LazyFox failed")
    files = sorted(glob.glob(str(outd / "*" / "iterations" / "*clusters.txt")), key=os.path.getmtime)
    cover = [c for c in io.read_communities(files[-1]) if len(c) >= 2]
    iters = proc.stdout.count("iteration ")
    dense_out = DATA / "outputs" / a.dataset / f"lazyfox_q{q}_t{a.threads}.cmty.dense.txt"
    dense_out.parent.mkdir(parents=True, exist_ok=True)
    io.write_cover(dense_out, cover)
    ev = {"tag": f"lazyfox_q{q}_t{a.threads}", "dataset": a.dataset, "total_secs": secs, "queue_size": q,
          "threads": a.threads, "iterations": iters, "max_rss_bytes": max_rss, "machine": machine_info()}
    ev.update(M.cover_stats(cover, n))
    truth = load_truth(a.dataset, node_ids)
    ev.update(M.evaluate(cover, truth))
    out = RESULTS / "runs" / a.dataset / ev["tag"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.json").write_text(json.dumps(_jsonable(ev), indent=1))
    (out / "stdout_tail.txt").write_text("\n".join(l for l in proc.stdout.splitlines()
                                                   if "Processing Chunk" not in l)[-5000:])
    print(json.dumps(_jsonable(ev), indent=1))


def cmd_stats(a):
    from . import graph as G
    from . import graph_io as io
    from . import metrics as M
    src, dst, node_ids, meta = io.load_processed(DATA, a.dataset)
    n = meta["n"]
    ip, ix = G.build_csr(src, dst, n)
    del src, dst
    t0 = time.perf_counter()
    tri = G.triangle_counts(ip, ix)
    tsecs = time.perf_counter() - t0
    deg = np.diff(ip)
    cc = G.lazyfox_cc(tri, deg)
    truth = load_truth(a.dataset, node_ids)
    st = {"dataset": a.dataset, "url": DATASETS[a.dataset]["url"], "n": n, "m": meta["m"],
          "raw_edge_lines": meta.get("raw_edge_lines"), "avg_degree": 2 * meta["m"] / n,
          "max_degree": int(deg.max()), "triangles": int(tri.sum() // 3), "avg_cc": float(cc.mean()),
          "exact_triangle_secs_single_machine": tsecs, "preprocess": meta}
    st.update({"truth_" + k: v for k, v in M.cover_stats(truth).items()})
    out = RESULTS / "datasets"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.dataset}.json").write_text(json.dumps(_jsonable(st), indent=1))
    print(json.dumps(_jsonable(st), indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(prog="bd34", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--dataset", required=True, choices=sorted(DATASETS))

    sp = sub.add_parser("download"); common(sp)
    sp.set_defaults(fn=cmd_download)

    sp = sub.add_parser("preprocess"); common(sp)
    sp.add_argument("--engine", choices=["spark", "local"], default="spark")
    sp.add_argument("--master", default="local[*]")
    sp.add_argument("--driver-memory", default="4g")
    sp.set_defaults(fn=cmd_preprocess)

    sp = sub.add_parser("partition"); common(sp)
    sp.add_argument("--P", type=int, default=8)
    sp.add_argument("--partitioner", choices=["hash", "ldg"], default="ldg")
    sp.add_argument("--halo", action="store_true", help="store ghost-ghost edges (exact triangles)")
    sp.set_defaults(fn=cmd_partition)

    sp = sub.add_parser("run"); common(sp)
    sp.add_argument("--engine", choices=["spark", "local"], default="spark")
    sp.add_argument("--master", default="local[*]")
    sp.add_argument("--driver-host", default=None, help="this machine's LAN IP (cluster mode)")
    sp.add_argument("--P", type=int, default=8)
    sp.add_argument("--partitioner", choices=["hash", "ldg"], default="ldg")
    sp.add_argument("--rounds", type=int, default=16, help="rounds per iteration (queue = n/R)")
    sp.add_argument("--queue-size", type=int, default=0)
    sp.add_argument("--threshold", type=float, default=0.01)
    sp.add_argument("--max-iter", type=int, default=50)
    sp.add_argument("--triangles", choices=["estimate", "exact", "oracle"], default="estimate")
    sp.add_argument("--driver-memory", default="3g")
    sp.add_argument("--executor-memory", default="3g")
    sp.add_argument("--task-threads", type=int, default=1)
    sp.add_argument("--tag", default=None)
    sp.set_defaults(fn=cmd_run)

    sp = sub.add_parser("lazyfox"); common(sp)
    sp.add_argument("--threads", type=int, default=8)
    sp.add_argument("--rounds", type=int, default=16)
    sp.add_argument("--queue-size", type=int, default=0)
    sp.add_argument("--threshold", type=float, default=0.01)
    sp.set_defaults(fn=cmd_lazyfox)

    sp = sub.add_parser("stats"); common(sp)
    sp.set_defaults(fn=cmd_stats)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
