"""D-LazyFox: partition-centric BSP execution of LazyFox on Spark.

Design
------
* The graph is split into P partitions (hash or LDG). Each partition owns a set of
  nodes and keeps an immutable *static store* on local disk (owned adjacency, ghost
  list, mirrors; see ``partition.py``). Executors memory-map it, so the topology is
  never shuffled - like GraphX's static edge partitions.
* The mutable *state* of a partition (memberships of owned + ghost nodes, ranks) is
  a small Python object in a Spark RDD keyed by partition id. Messages to other
  partitions are a second RDD keyed by destination; ``union`` of two RDDs with the
  same partitioner is co-partitioned, so per superstep only messages are shuffled.
* Global per-community sketches (size, 2E, T_-1, T_0, T_+1) are reduced on the driver
  and broadcast, like Pregel aggregators.

One LazyFox iteration = R rounds. In a round the nodes whose global rank falls into
the round's slice of the order are scored against one snapshot (LazyFox's queue of
size n/R), and all moves are applied together:

    stage_a : integrate ghost updates, decide + apply moves, send moved boundary nodes
    stage_b : recompute k_yC for owned nodes, send changed boundary nodes, sketch partials

The same stage functions run under ``LocalEngine`` (in-process, used for tests and as
the single-machine reference) and ``SparkEngine``.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numba as nb
import numpy as np

from . import graph as G
from . import kernels as K

# ============================================================== static partition store
_STATIC_CACHE: dict = {}


class Static:
    """Read-only arrays of one partition, memory-mapped from the store."""

    FIELDS = ("own_gid", "ghost_gid", "ghost_pid", "adj_ptr", "adj_idx", "deg", "mir_ptr", "mir_pid")

    def __init__(self, d: Path):
        for f in self.FIELDS:
            setattr(self, f, np.load(d / f"{f}.npy", mmap_mode="r"))
        hp = d / "halo_ptr.npy"
        if hp.exists():
            self.halo_ptr = np.load(hp, mmap_mode="r")
            self.halo_idx = np.load(d / "halo_idx.npy", mmap_mode="r")
        else:
            self.halo_ptr = np.zeros(1, np.int64)
            self.halo_idx = np.zeros(0, np.int32)
        self.no = len(self.own_gid)
        self.ng = len(self.ghost_gid)
        self.L = self.no + self.ng
        self.gid = np.concatenate([np.asarray(self.own_gid), np.asarray(self.ghost_gid)]).astype(np.int64)
        self.mir_count = np.diff(np.asarray(self.mir_ptr))
        self.boundary = self.mir_count > 0


def load_static(store_dir, pid) -> Static:
    key = (str(store_dir), pid)
    st = _STATIC_CACHE.get(key)
    if st is None:
        st = Static(Path(store_dir) / f"part-{pid:04d}")
        _STATIC_CACHE.clear()  # one partition per task; keep memory bounded
        _STATIC_CACHE[key] = st
    return st


# ===================================================================== membership store
@nb.njit(cache=True)
def _rebuild(L, node, comm, d):
    cnt = np.zeros(L + 1, dtype=np.int64)
    for i in range(len(node)):
        cnt[node[i] + 1] += 1
    for v in range(L):
        cnt[v + 1] += cnt[v]
    ptr = cnt.copy()
    fill = cnt[:-1].copy()
    oc = np.empty(len(node), dtype=np.int32)
    od = np.empty(len(node), dtype=np.int32)
    for i in range(len(node)):
        v = node[i]
        oc[fill[v]] = comm[i]
        od[fill[v]] = d[i]
        fill[v] += 1
    for v in range(L):  # insertion sort each (short) row by community id
        for a in range(ptr[v] + 1, ptr[v + 1]):
            c, x = oc[a], od[a]
            b = a - 1
            while b >= ptr[v] and oc[b] > c:
                oc[b + 1] = oc[b]
                od[b + 1] = od[b]
                b -= 1
            oc[b + 1] = c
            od[b + 1] = x
    return ptr, oc, od


def _rows_node(ptr):
    return np.repeat(np.arange(len(ptr) - 1, dtype=np.int32), np.diff(ptr))


def _payload_bytes(outbox) -> int:
    tot = 0
    for p in outbox.values():
        for a in p.values():
            tot += getattr(a, "nbytes", 0)
    return int(tot)


def _route(st: Static, nodes: np.ndarray, payload_fn):
    """Build {dest_pid: payload} for owned ``nodes`` sent to every mirror partition."""
    nodes = nodes[st.boundary[nodes]]
    if len(nodes) == 0:
        return {}
    mir_ptr = np.asarray(st.mir_ptr)
    reps = st.mir_count[nodes]
    node_rep = np.repeat(nodes, reps)
    dest, _ = K.gather_rows(nodes.astype(np.int64), mir_ptr, np.asarray(st.mir_pid))
    order = np.argsort(dest, kind="stable")
    dest, node_rep = dest[order], node_rep[order]
    cuts = np.flatnonzero(np.diff(dest)) + 1
    out = {}
    for seg_d, seg_n in zip(np.split(dest, cuts), np.split(node_rep, cuts)):
        out[int(seg_d[0])] = payload_fn(seg_n)
    return out


def _membership_payload(st, state, with_d):
    def fn(nodes):
        comm, lens = K.gather_rows(nodes.astype(np.int64), state["m_ptr"], state["m_comm"])
        p = {"gid": st.gid[nodes].astype(np.int32), "len": lens, "comm": comm}
        if with_d:
            p["d"], _ = K.gather_rows(nodes.astype(np.int64), state["m_ptr"], state["m_d"])
        return p
    return fn


def _replace_ghost_lists(st: Static, state, inbox):
    """Overwrite the membership lists of ghosts named in ``inbox`` and apply
    per-entry k updates (delta messages)."""
    msgs = [m for m in inbox if m and len(m.get("gid", ())) > 0]
    upd = [m for m in inbox if m and len(m.get("ugid", ())) > 0]
    if msgs:
        _replace_lists(st, state, msgs)
    if upd:
        ug = np.concatenate([m["ugid"] for m in upd])
        loc = np.searchsorted(np.asarray(st.ghost_gid), ug).astype(np.int64) + st.no
        miss = K.apply_updates(state["m_ptr"], state["m_comm"], state["m_d"], loc,
                               np.concatenate([m["ucomm"] for m in upd]), np.concatenate([m["ud"] for m in upd]))
        if miss:
            raise AssertionError(f"{miss} delta updates for unknown ghost memberships")


def _replace_lists(st, state, msgs):
    gids = np.concatenate([m["gid"] for m in msgs])
    lens = np.concatenate([m["len"] for m in msgs])
    comm = np.concatenate([m["comm"] for m in msgs])
    dd = np.concatenate([m["d"] if "d" in m else np.zeros(len(m["comm"]), np.int32) for m in msgs])
    loc = np.searchsorted(np.asarray(st.ghost_gid), gids).astype(np.int32) + st.no
    node = _rows_node(state["m_ptr"])
    kill = np.zeros(st.L, dtype=bool)
    kill[loc] = True
    keep = ~kill[node]
    node = np.concatenate([node[keep], np.repeat(loc, lens)])
    c = np.concatenate([state["m_comm"][keep], comm])
    d = np.concatenate([state["m_d"][keep], dd])
    state["m_ptr"], state["m_comm"], state["m_d"] = _rebuild(st.L, node, c, d)


def _drop_comms(st, state, dead):
    if dead is None:
        return
    keep = ~dead[state["m_comm"]]
    if keep.all():
        return
    node = _rows_node(state["m_ptr"])[keep]
    state["m_ptr"], state["m_comm"], state["m_d"] = _rebuild(
        st.L, node, state["m_comm"][keep], state["m_d"][keep])


def _reduce_by_comm(comm, *vals):
    if len(comm) == 0:
        return (np.empty(0, np.int32),) + tuple(np.empty(0) for _ in vals)
    order = np.argsort(comm, kind="stable")
    c = comm[order]
    starts = np.concatenate([[0], np.flatnonzero(np.diff(c)) + 1])
    return (c[starts],) + tuple(np.add.reduceat(v[order], starts) for v in vals)


# ================================================================== stage functions
def stage_triangles(st: Static, state, inbox, params):
    use_halo = params["mode"] == "exact"
    if use_halo and len(st.halo_ptr) != st.ng + 1:
        raise RuntimeError("exact triangle mode needs a store built with --halo")
    t, tk, pk, gp = K.local_triangles(st.no, st.L, np.asarray(st.adj_ptr), np.asarray(st.adj_idx),
                                       np.asarray(st.halo_ptr), np.asarray(st.halo_idx), use_halo)
    if not use_halo:
        rate = tk.sum() / pk.sum() if pk.sum() > 0 else 0.0
        t = K.estimate_triangles(tk, pk, gp, rate)
    agg = {"gid": np.asarray(st.own_gid), "tri": t, "deg": np.asarray(st.deg[: st.no]),
           "ghost_pairs": float(gp.sum()), "pairs": float((pk + gp).sum())}
    return {"pid": params["pid"]}, {}, agg


def _apply_capt(st, state, inbox):
    msgs = [m for m in inbox if m]
    if msgs:
        gids = np.concatenate([m["gid"] for m in msgs])
        capt = np.concatenate([m["capt"] for m in msgs])
        loc = np.searchsorted(np.asarray(st.ghost_gid), gids) + st.no
        state["capt"][loc] = capt


def stage_lfmis(st: Static, state, inbox, params):
    if "capt" not in state:
        pos = params["pos"]
        state["pos"] = pos[st.gid].astype(np.int32)
        state["capt"] = np.full(st.L, -1, dtype=np.int64)
        state["order"] = np.argsort(state["pos"][: st.no], kind="stable").astype(np.int64)
    _apply_capt(st, state, inbox)
    newly = K.lfmis_sweep(state["order"], np.asarray(st.adj_ptr), np.asarray(st.adj_idx),
                          state["pos"], state["capt"])
    nodes = np.flatnonzero(newly)
    out = _route(st, nodes, lambda ns: {"gid": st.gid[ns].astype(np.int32), "capt": state["capt"][ns]})
    own_capt = state["capt"][: st.no]
    seeds = state["pos"][nodes][state["capt"][nodes] == state["pos"][nodes]]
    agg = {"undecided": int((own_capt == -1).sum()), "seeds": seeds, "msg_bytes": _payload_bytes(out)}
    return state, out, agg


def stage_init_finalize(st: Static, state, inbox, params):
    seeds = params["seeds"]
    _apply_capt(st, state, inbox)
    assert (state["capt"] >= 0).all(), "LFMIS not finished"
    comm = np.searchsorted(seeds, state["capt"]).astype(np.int32)
    state["m_ptr"] = np.arange(st.L + 1, dtype=np.int64)
    state["m_comm"] = comm
    state["m_d"] = np.zeros(st.L, dtype=np.int32)
    for k in ("capt", "order"):
        state.pop(k, None)
    _snapshot(st, state)
    c, cnt = _reduce_by_comm(comm[: st.no], np.ones(st.no))
    return state, {}, {"comm": c, "cnt": cnt}


def _snapshot(st, state):
    p = state["m_ptr"]
    end = p[st.no]
    state["prev"] = (p[: st.no + 1].copy(), state["m_comm"][:end].copy(), state["m_d"][:end].copy())


def stage_a(st: Static, state, inbox, params):
    t0 = time.perf_counter()
    _replace_ghost_lists(st, state, inbox)
    _drop_comms(st, state, params.get("dead"))
    _snapshot(st, state)
    pos_own = state["pos"][: st.no]
    batch = np.flatnonzero((pos_own >= params["lo"]) & (pos_own < params["hi"])).astype(np.int64)
    leave, join, gl, gj = K.decide(batch, np.asarray(st.adj_ptr), np.asarray(st.adj_idx), np.asarray(st.deg),
                                   state["m_ptr"], state["m_comm"], state["m_d"],
                                   params["S"], params["E2"], params["Tm"], params["T0"], params["Tp"],
                                   params["cc"], params["rtol"])
    lv, jn = leave >= 0, join >= 0
    movers = batch[lv | jn]
    counts = {"stay": int((~lv & ~jn).sum()), "copy": int((~lv & jn).sum()),
              "transfer": int((lv & jn).sum()), "leave": int((lv & ~jn).sum())}
    if len(movers):
        node = _rows_node(state["m_ptr"])
        kill_key = np.full(st.L, -1, dtype=np.int64)
        kill_key[batch[lv]] = leave[lv]
        keep = state["m_comm"] != kill_key[node]
        node = np.concatenate([node[keep], batch[jn].astype(np.int32)])
        comm = np.concatenate([state["m_comm"][keep], join[jn]])
        d = np.concatenate([state["m_d"][keep], np.zeros(int(jn.sum()), np.int32)])
        state["m_ptr"], state["m_comm"], state["m_d"] = _rebuild(st.L, node, comm, d)
    out = _route(st, movers, _membership_payload(st, state, with_d=False))
    dc = np.concatenate([join[jn], leave[lv]]).astype(np.int32)
    dv = np.concatenate([np.ones(int(jn.sum())), -np.ones(int(lv.sum()))])
    c, delta = _reduce_by_comm(dc, dv)
    agg = {"comm": c, "delta": delta, "counts": counts, "batch": int(len(batch)),
           "msg_bytes": _payload_bytes(out), "secs": time.perf_counter() - t0}
    return state, out, agg


def stage_b(st: Static, state, inbox, params):
    t0 = time.perf_counter()
    _replace_ghost_lists(st, state, inbox)
    m_d = state["m_d"].copy()
    K.recompute_d(st.no, np.asarray(st.adj_ptr), np.asarray(st.adj_idx), state["m_ptr"], state["m_comm"], m_d)
    state["m_d"] = m_d
    pp, pc, pd = state.pop("prev")
    end = state["m_ptr"][st.no]
    bnodes = np.flatnonzero(st.boundary).astype(np.int64)
    full, un, uc, ud = K.diff_rows(bnodes, pp, pc, pd, state["m_ptr"], state["m_comm"], m_d)
    # moved nodes: whole (community, k) list; others: only the entries whose k changed
    out = _route(st, bnodes[full], _membership_payload(st, state, with_d=True))
    if len(un):
        uptr = np.zeros(st.no + 1, dtype=np.int64)
        np.add.at(uptr, un + 1, 1)
        np.cumsum(uptr, out=uptr)

        def upd_payload(nodes):
            c, lens = K.gather_rows(nodes.astype(np.int64), uptr, uc)
            dd, _ = K.gather_rows(nodes.astype(np.int64), uptr, ud)
            return {"ugid": np.repeat(st.gid[nodes].astype(np.int32), lens), "ucomm": c, "ud": dd}

        for dest, pl in _route(st, np.unique(un), upd_payload).items():
            out.setdefault(dest, {}).update(pl)
    ch = full.sum() + len(np.unique(un))
    comm, kk, tm, t0_, tp = K.sketch_terms(st.no, np.asarray(st.deg), state["m_ptr"], state["m_comm"],
                                           m_d, params["S"], params["cc"])
    c, cnt, sk, stm, st0, stp = _reduce_by_comm(comm, np.ones(len(comm)), kk, tm, t0_, tp)
    agg = {"comm": c, "cnt": cnt, "k": sk, "tm": stm, "t0": st0, "tp": stp,
           "changed": int(ch), "msg_bytes": _payload_bytes(out), "secs": time.perf_counter() - t0}
    return state, out, agg


def stage_collect(st: Static, state, inbox, params):
    _replace_ghost_lists(st, state, inbox)
    _drop_comms(st, state, params.get("dead"))
    end = state["m_ptr"][st.no]
    node = _rows_node(state["m_ptr"][: st.no + 1])
    return state, {}, {"gid": st.gid[node], "comm": state["m_comm"][:end].copy()}


STAGES = {"triangles": stage_triangles, "lfmis": stage_lfmis, "init_finalize": stage_init_finalize,
          "stage_a": stage_a, "stage_b": stage_b, "collect": stage_collect}


# ============================================================================ engines
class LocalEngine:
    """Runs all partitions in-process, routing messages in memory."""

    name = "local"

    def __init__(self, store_dir, P):
        self.store_dir, self.P = str(store_dir), P
        self.states = [None] * P
        self.inbox = [[] for _ in range(P)]
        self.statics = [Static(Path(store_dir) / f"part-{p:04d}") for p in range(P)]

    def stage(self, name, params):
        fn = STAGES[name]
        new_inbox = [[] for _ in range(self.P)]
        aggs = []
        for p in range(self.P):
            prm = dict(params, pid=p)
            state = self.states[p] if self.states[p] is not None else {"pid": p}
            state, out, agg = fn(self.statics[p], state, self.inbox[p], prm)
            self.states[p] = state
            for dest, payload in out.items():
                new_inbox[dest].append(payload)
            aggs.append(agg)
        self.inbox = new_inbox
        return aggs

    def shuffle_bytes(self):
        return 0

    def close(self):
        pass


def _load_state(val):
    """State records are either the state dict itself (cluster mode) or the path of a
    pickle written by the previous superstep on the shared local disk (local mode)."""
    if isinstance(val, str):
        import pickle
        with open(val, "rb") as fh:
            return pickle.load(fh)
    return val


def _store_state(state, state_dir, step, idx):
    if state_dir is None:
        return state
    import pickle
    fn = os.path.join(state_dir, f"s{step:06d}_p{idx:04d}.pkl")
    with open(fn + ".tmp", "wb") as fh:
        pickle.dump(state, fh, protocol=5)
    os.replace(fn + ".tmp", fn)
    return fn


def _spark_runner(name, bc, store_ref, cluster, state_dir=None, step=0):
    def run(idx, it):
        state, inbox = None, []
        for _key, (tag, val) in it:
            if tag == "S":
                state = _load_state(val)
            else:
                inbox.append(val)
        if cluster:
            # Either every worker holds an identical store built locally
            # (BD34_STORE_ROOT, see README) or the store was shipped with addFile.
            root = os.environ.get("BD34_STORE_ROOT")
            if root:
                store = os.path.join(root, store_ref)
            else:
                from pyspark import SparkFiles
                store = SparkFiles.get(store_ref)
        else:
            store = store_ref
        st = load_static(store, idx)
        params = dict(bc.value, pid=idx)
        fp = params.get("_fingerprint")
        if fp and name == "triangles":
            have = json.loads((Path(store) / "store.json").read_text()).get("fingerprint")
            if have != fp:
                raise RuntimeError(f"partition store on this worker ({store}) differs from the driver's; "
                                   "rebuild it with the same dataset / partitioner / P")
        if state is None:
            state = {"pid": idx}
        state, out, agg = STAGES[name](st, state, inbox, params)
        yield ("S", idx, _store_state(state, state_dir, step, idx))
        for dest, payload in out.items():
            yield ("M", dest, payload)
        yield ("A", idx, agg)
    return run


class SparkEngine:
    """Partition-centric BSP on Spark RDDs (state co-partitioned, messages shuffled)."""

    name = "spark"

    def __init__(self, spark, store_dir, P, state_mode: str = "auto"):
        from pyspark import StorageLevel  # noqa: F401
        self.spark, self.sc, self.P = spark, spark.sparkContext, P
        master = self.sc.master
        self.cluster = not master.startswith("local")
        # "files": partition state lives in pickles on the (shared) local disk and the RDD
        # carries only their paths - far less JVM<->Python socket traffic, which matters
        # on a memory-starved laptop. "rdd": state travels inside the RDD (any cluster).
        if state_mode == "auto":
            state_mode = "rdd" if self.cluster else "files"
        self.state_mode = state_mode
        self.state_dir = None
        if state_mode == "files":
            root = self.sc.getConf().get("spark.local.dir", None) or "/tmp"
            self.state_dir = os.path.join(root.split(",")[0], f"bd34-state-{self.sc.applicationId}")
            os.makedirs(self.state_dir, exist_ok=True)
        if self.cluster:
            self.store_ref = Path(store_dir).name
            if not os.environ.get("BD34_SHARED_STORE"):
                self.sc.addFile(str(store_dir), recursive=True)
        else:
            self.store_ref = str(store_dir)
        sj = Path(store_dir) / "store.json"
        self.fingerprint = json.loads(sj.read_text()).get("fingerprint") if sj.exists() else None
        self.state = self.sc.parallelize([(p, ("S", None)) for p in range(P)], P).partitionBy(P)
        self.msgs = None
        self._prev = []
        self._bcs = []
        self.stage_times = []
        self._n = 0

    def stage(self, name, params):
        t0 = time.perf_counter()
        aggs = self._stage(name, params)
        self.stage_times.append((name, time.perf_counter() - t0))
        return aggs

    def _stage(self, name, params):
        if name == "triangles":
            params = dict(params, _fingerprint=self.fingerprint)
        bc = self.sc.broadcast(params)
        rdd = self.state if self.msgs is None else self.state.union(self.msgs)
        out = rdd.mapPartitionsWithIndex(_spark_runner(name, bc, self.store_ref, self.cluster,
                                                       self.state_dir, self._n),
                                         preservesPartitioning=True)
        # persist() stops PySpark from pipelining the filters below into this stage's
        # function (which would recompute every previous superstep); localCheckpoint()
        # then truncates the lineage so the DAG stays one superstep deep.
        from pyspark import StorageLevel
        out.persist(StorageLevel.MEMORY_AND_DISK)
        out.localCheckpoint()
        aggs = out.filter(lambda r: r[0] == "A").map(lambda r: (r[1], r[2])).collect()
        aggs = [a for _, a in sorted(aggs, key=lambda x: x[0])]
        self.state = out.filter(lambda r: r[0] == "S").map(lambda r: (r[1], ("S", r[2])),
                                                           preservesPartitioning=True)
        self.msgs = out.filter(lambda r: r[0] == "M").map(lambda r: (r[1], ("M", r[2]))).partitionBy(self.P)
        # release what the next stage no longer needs
        for old in self._prev[:-1]:
            old.unpersist(blocking=False)
        self._prev = self._prev[-1:] + [out]
        for b in self._bcs:
            b.unpersist(blocking=False)
        self._bcs = [bc]
        # Old supersteps are unreachable after localCheckpoint, but Spark deletes their
        # shuffle files only when the driver JVM garbage-collects them. Without this,
        # hundreds of supersteps fill the local disk.
        if self.state_dir is not None and self._n >= 1:
            # the previous superstep's state is no longer an input of anything: the next
            # superstep (and its retries) reads only the state written by this one
            import glob as _glob
            for fn in _glob.glob(os.path.join(self.state_dir, f"s{self._n - 1:06d}_p*.pkl")):
                os.remove(fn)
        self._n += 1
        if self._n % 8 == 0:
            self.sc._jvm.System.gc()
        return aggs

    def shuffle_bytes(self):
        return spark_shuffle_bytes(self.sc)

    def close(self):
        for old in self._prev:
            old.unpersist(blocking=False)
        if self.state_dir is not None:
            import shutil
            shutil.rmtree(self.state_dir, ignore_errors=True)


def spark_shuffle_bytes(sc) -> int:
    """Total shuffle-write bytes of all completed stages, from the Spark REST API."""
    import urllib.request
    url = sc.uiWebUrl
    if not url:
        return -1
    try:
        with urllib.request.urlopen(f"{url}/api/v1/applications/{sc.applicationId}/stages?status=complete",
                                    timeout=10) as r:
            stages = json.loads(r.read())
        return int(sum(s.get("shuffleWriteBytes", 0) for s in stages))
    except Exception:
        return -1


# ======================================================================= driver loop
@dataclass
class Config:
    rounds: int = 16              # R: rounds per iteration (LazyFox queue size = n / R)
    threshold: float = 0.01       # relative WCC-hat improvement to stop (LazyFox default)
    max_iter: int = 50
    triangles: str = "estimate"   # "estimate" (partition-aware) | "exact" (halo) | "oracle"
    rtol: float = 1e-9
    verbose: bool = True
    queue_size: int = 0           # if > 0: batches of exactly q nodes (overrides rounds)
    lazyfox_compat: bool = False  # reproduce LazyFox's skipping of the last n mod q nodes


@dataclass
class Result:
    cover: list
    log: dict = field(default_factory=dict)


def _sketch_reduce(aggs, n_comm):
    c = np.concatenate([a["comm"] for a in aggs]).astype(np.int64)
    out = []
    for key in ("cnt", "k", "tm", "t0", "tp"):
        out.append(np.bincount(c, weights=np.concatenate([a[key] for a in aggs]), minlength=n_comm))
    return out


def total_wcc(S, E2, T0):
    S = S.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.where(S >= 2, E2 / (S * (S - 1.0)), 0.0)
    return float((rho * T0).sum())


def run_dlazyfox(engine, n: int, cfg: Config, oracle_tri: np.ndarray | None = None) -> Result:
    log = {"engine": engine.name, "P": engine.P, "config": cfg.__dict__.copy(), "phases": {},
           "iterations": []}
    say = print if cfg.verbose else (lambda *a, **k: None)
    T = time.perf_counter
    sh0 = engine.shuffle_bytes()

    # ---- 1. triangles -> CC -> global order
    t0 = T()
    mode = "estimate" if cfg.triangles in ("estimate", "oracle") else "exact"
    aggs = engine.stage("triangles", {"mode": mode})
    tri = np.zeros(n)
    deg = np.zeros(n, dtype=np.int64)
    for a in aggs:
        tri[a["gid"]] = a["tri"]
        deg[a["gid"]] = a["deg"]
    if cfg.triangles == "oracle":
        tri = oracle_tri.astype(np.float64)
    cc32 = G.lazyfox_cc(tri, deg)
    order = G.lazyfox_order(cc32, deg)
    pos = G.rank_positions(order)
    cc = float(cc32.astype(np.float64).mean())
    log["phases"]["triangles"] = {"secs": T() - t0, "global_cc": cc,
                                  "ghost_pair_fraction": sum(a["ghost_pairs"] for a in aggs) /
                                  max(sum(a["pairs"] for a in aggs), 1)}
    log["tri"] = tri
    say(f"[triangles] {T() - t0:.1f}s  cc={cc:.4f}")

    # ---- 2. parallel greedy initial clustering (LFMIS)
    t0 = T()
    params = {"pos": pos}
    seeds, sweeps, ibytes = [], 0, 0
    while True:
        aggs = engine.stage("lfmis", params)
        params = {}
        sweeps += 1
        seeds.extend(a["seeds"] for a in aggs)
        ibytes += sum(a["msg_bytes"] for a in aggs)
        und = sum(a["undecided"] for a in aggs)
        if und == 0:
            break
        if sweeps > 100000:
            raise RuntimeError("LFMIS did not converge")
    seeds = np.sort(np.concatenate(seeds)).astype(np.int64)
    n_comm = len(seeds)
    aggs = engine.stage("init_finalize", {"seeds": seeds})
    c = np.concatenate([a["comm"] for a in aggs]).astype(np.int64)
    S = np.bincount(c, weights=np.concatenate([a["cnt"] for a in aggs]), minlength=n_comm).astype(np.int64)
    aggs = engine.stage("stage_b", {"S": S, "cc": cc})
    cnt, E2, Tm, T0_, Tp = _sketch_reduce(aggs, n_comm)
    W = total_wcc(S, E2, T0_)
    log["phases"]["init"] = {"secs": T() - t0, "sweeps": sweeps, "communities": n_comm, "wcc": W,
                             "msg_bytes": ibytes + sum(a["msg_bytes"] for a in aggs)}
    say(f"[init] {T() - t0:.1f}s  sweeps={sweeps} communities={n_comm} WCC^={W:.2f}")

    # ---- 3. LazyFox iterations
    t_iter0 = T()
    dead = None
    if cfg.queue_size > 0:
        q = cfg.queue_size
        nb_full = n // q
        bounds = [(k * q, (k + 1) * q) for k in range(nb_full)]
        if not cfg.lazyfox_compat and nb_full * q < n:
            bounds.append((nb_full * q, n))
    else:
        R = max(1, min(cfg.rounds, n))
        bounds = [((r * n) // R, ((r + 1) * n) // R) for r in range(R)]
    R = len(bounds)
    log["rounds_per_iteration"] = R
    for it in range(cfg.max_iter):
        ti = T()
        W_start = W
        counts = {"stay": 0, "copy": 0, "transfer": 0, "leave": 0}
        mbytes = 0
        secs_a = secs_b = 0.0
        for r in range(R):
            lo, hi = bounds[r]
            prm = {"S": S, "E2": E2, "Tm": Tm, "T0": T0_, "Tp": Tp, "cc": cc, "rtol": cfg.rtol,
                   "lo": lo, "hi": hi, "dead": dead if r == 0 else None}
            aggs = engine.stage("stage_a", prm)
            for a in aggs:
                for k_ in counts:
                    counts[k_] += a["counts"][k_]
            mbytes += sum(a["msg_bytes"] for a in aggs)
            secs_a += max(a["secs"] for a in aggs)
            dc = np.concatenate([a["comm"] for a in aggs]).astype(np.int64)
            S = S + np.bincount(dc, weights=np.concatenate([a["delta"] for a in aggs]),
                                minlength=n_comm).astype(np.int64)
            if dead is not None and r == 0:
                S[dead] = 0
            aggs = engine.stage("stage_b", {"S": S, "cc": cc})
            mbytes += sum(a["msg_bytes"] for a in aggs)
            secs_b += max(a["secs"] for a in aggs)
            cnt, E2, Tm, T0_, Tp = _sketch_reduce(aggs, n_comm)
            if not np.array_equal(cnt.astype(np.int64), S):
                raise AssertionError("community size bookkeeping diverged")
        W = total_wcc(S, E2, T0_)
        rel = (W - W_start) / W_start if W_start > 0 else 0.0
        dead = (S <= 1) & (S > 0)
        S = np.where(S <= 1, 0, S)
        moves = counts["copy"] + counts["transfer"] + counts["leave"]
        rec = {"iteration": it, "secs": T() - ti, "wcc": W, "relative_change": rel, "msg_bytes": mbytes,
               "compute_secs_a": secs_a, "compute_secs_b": secs_b,
               "communities": int((S >= 2).sum()), **counts}
        log["iterations"].append(rec)
        say(f"[iter {it}] {rec['secs']:.1f}s WCC^={W:.2f} rel={rel:.4f} moves={moves} "
            f"(copy {counts['copy']} transfer {counts['transfer']} leave {counts['leave']}) "
            f"msgs={mbytes / 1e6:.1f}MB comms={rec['communities']}")
        if moves == 0 or rel < cfg.threshold:
            break
    log["phases"]["iterate"] = {"secs": T() - t_iter0, "iterations": len(log["iterations"])}

    # ---- 4. collect cover
    aggs = engine.stage("collect", {"dead": dead})
    gid = np.concatenate([a["gid"] for a in aggs])
    comm = np.concatenate([a["comm"] for a in aggs])
    order_ = np.lexsort((gid, comm))
    gid, comm = gid[order_], comm[order_]
    cuts = np.flatnonzero(np.diff(comm)) + 1
    cover = [g for g in np.split(gid, cuts) if len(g) >= 2]
    log["shuffle_bytes"] = engine.shuffle_bytes() - sh0 if sh0 >= 0 else -1
    log["communities"] = len(cover)
    log["final_wcc"] = W
    return Result(cover=cover, log=log)
