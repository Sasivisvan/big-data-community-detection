"""Unit and equivalence tests (fast; run with `pytest -q`)."""
import gzip

import networkx as nx
import numpy as np
import pytest

from bd34 import engine as E
from bd34 import graph as G
from bd34 import graph_io as io
from bd34 import metrics as M
from bd34 import partition as PT


def _lfr_like(seed=1):
    """Small planted-partition graph with overlaps (deterministic)."""
    rng = np.random.default_rng(seed)
    n, k = 240, 8
    comms = [np.arange(i * 30, (i + 1) * 30) for i in range(k)]
    # 20 overlapping nodes join a second community
    for v in rng.choice(n, 20, replace=False):
        comms[rng.integers(k)] = np.union1d(comms[rng.integers(k)], [v])
    edges = set()
    for c in comms:
        for i in range(len(c)):
            for j in range(i + 1, len(c)):
                if rng.random() < 0.3:
                    edges.add((int(c[i]), int(c[j])))
    for _ in range(300):
        u, v = rng.integers(n, size=2)
        if u != v:
            edges.add((int(min(u, v)), int(max(u, v))))
    e = np.array(sorted(edges))
    src, dst, ids = io.canonicalize(e[:, 0], e[:, 1])
    return src, dst, ids, comms


def test_parser_and_canonicalize(tmp_path):
    p = tmp_path / "g.txt.gz"
    with gzip.open(p, "wt") as f:
        f.write("# comment\n10\t20\n20\t10\n5 5\n30\t10\n")
    u, v = io.read_snap_edges(p)
    assert u.tolist() == [10, 20, 5, 30] and v.tolist() == [20, 10, 5, 10]
    src, dst, ids = io.canonicalize(u, v)
    assert ids.tolist() == [10, 20, 30]
    assert sorted(zip(src.tolist(), dst.tolist())) == [(0, 1), (0, 2)]


def test_triangles_match_networkx():
    src, dst, ids, _ = _lfr_like()
    n = len(ids)
    ip, ix = G.build_csr(src, dst, n)
    tri = G.triangle_counts(ip, ix)
    g = nx.Graph(list(zip(src.tolist(), dst.tolist())))
    ref = nx.triangles(g)
    assert all(tri[v] == ref.get(v, 0) for v in range(n))


def test_onmi_f1_identity_and_disjoint():
    a = [np.array([0, 1, 2, 3]), np.array([3, 4, 5, 6])]
    assert M.onmi(a, a).onmi_max == pytest.approx(1.0)
    assert M.avg_f1(a, a)["f1"] == pytest.approx(1.0)
    b = [np.array([0, 4]), np.array([1, 5]), np.array([2, 6])]
    assert M.onmi(a, b).onmi_max < 0.5


@pytest.mark.parametrize("P,partitioner", [(2, "hash"), (3, "ldg"), (4, "hash"), (4, "ldg"), (8, "hash"), (8, "ldg")])
def test_distributed_equals_single_partition(tmp_path, P, partitioner):
    """BSP execution on P partitions must give exactly the single-partition result
    (exact triangles => identical node order and decisions)."""
    src, dst, ids, _ = _lfr_like()
    n = len(ids)
    ip, ix = G.build_csr(src, dst, n)
    PT.build_store(tmp_path / "one", ip, ix, np.zeros(n, np.int16), 1, halo=True)
    part = PT.make_partition(partitioner, ip, ix, P)
    PT.build_store(tmp_path / "many", ip, ix, part, P, halo=True)
    cfg = E.Config(rounds=8, verbose=False, triangles="exact")
    r1 = E.run_dlazyfox(E.LocalEngine(tmp_path / "one", 1), n, cfg)
    rP = E.run_dlazyfox(E.LocalEngine(tmp_path / "many", P), n, cfg)
    A = sorted(tuple(c.tolist()) for c in r1.cover)
    B = sorted(tuple(c.tolist()) for c in rP.cover)
    assert A == B and len(A) > 0


def test_spark_engine_equals_local_engine(tmp_path):
    """The Spark engine must return exactly the in-process engine's cover."""
    pytest.importorskip("pyspark")
    from bd34.spark_utils import get_spark
    src, dst, ids, _ = _lfr_like()
    n = len(ids)
    ip, ix = G.build_csr(src, dst, n)
    PT.build_store(tmp_path / "s", ip, ix, PT.make_partition("ldg", ip, ix, 2), 2)
    cfg = E.Config(rounds=2, verbose=False, max_iter=3)
    local = E.run_dlazyfox(E.LocalEngine(tmp_path / "s", 2), n, cfg)
    spark = get_spark("local[2]", app="bd34-test", driver_memory="1g", local_dir=str(tmp_path / "tmp"),
                      extra={"spark.ui.port": "0"})
    try:
        eng = E.SparkEngine(spark, tmp_path / "s", 2)
        dist = E.run_dlazyfox(eng, n, cfg)
        eng.close()
    finally:
        spark.stop()
    assert [c.tolist() for c in dist.cover] == [c.tolist() for c in local.cover] and len(dist.cover) > 0
    assert dist.log["final_wcc"] == local.log["final_wcc"]


def test_sketch_matches_bruteforce_wcc():
    """Driver WCC-hat from sketches equals LazyFox's direct per-community sum."""
    src, dst, ids, _ = _lfr_like(3)
    n = len(ids)
    ip, ix = G.build_csr(src, dst, n)
    tri = G.triangle_counts(ip, ix)
    deg = np.diff(ip)
    PT.build_store(_tmp := __import__("tempfile").mkdtemp(), ip, ix, np.zeros(n, np.int16), 1)
    r = E.run_dlazyfox(E.LocalEngine(_tmp, 1), n, E.Config(rounds=4, verbose=False, triangles="estimate"))
    cc = float(G.lazyfox_cc(tri, deg).astype(np.float64).mean())
    nbrs = [set(ix[ip[v]:ip[v + 1]].tolist()) for v in range(n)]
    total = 0.0
    for c in r.cover:
        cs = set(c.tolist())
        s = len(cs)
        k = {v: len(nbrs[v] & cs) for v in cs}
        rho = (sum(k.values()) / 2) / (s * (s - 1) / 2)
        for v in cs:
            d = deg[v]
            if d <= 1:
                continue
            et = k[v] * (k[v] - 1) / 2 * rho
            eg = d * (d - 1) / 2 * cc
            total += et / eg * d / (s - 1 + d - k[v])
    assert total == pytest.approx(r.log["final_wcc"], rel=1e-9)
