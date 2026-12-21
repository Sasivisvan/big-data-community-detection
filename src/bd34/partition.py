"""Graph partitioning and per-partition static stores.

Partitioners
------------
* ``hash``  - multiplicative hash of the node id (Spark/GraphX default style).
* ``ldg``   - Linear Deterministic Greedy streaming partitioner (Stanton & Kliot, KDD'12),
              edge-balanced variant, nodes streamed in BFS order. One pass, O(m + nP).

Partition store (one directory per partition, plain ``.npy`` so executors can
memory-map them)::

    own_gid    int32[no]          owned nodes (sorted global ids)        local ids 0..no-1
    ghost_gid  int32[ng]          1-hop neighbours owned elsewhere       local ids no..no+ng-1
    ghost_pid  int16[ng]          owner partition of each ghost
    adj_ptr    int64[no+1]        CSR of owned rows, column = local id, sorted
    adj_idx    int32[...]
    deg        int32[no+ng]       global degree of every known node
    mir_ptr    int64[no+1]        for owned nodes: partitions holding a ghost copy
    mir_pid    int16[...]
    halo_ptr   int64[ng+1]        (exact mode only) ghost rows restricted to known nodes
    halo_idx   int32[...]
"""
from __future__ import annotations

import json
from pathlib import Path

import numba as nb
import numpy as np


# ------------------------------------------------------------------- partitioners
def hash_partition(n: int, P: int, seed: int = 17) -> np.ndarray:
    x = (np.arange(n, dtype=np.uint64) * np.uint64(2654435761) + np.uint64(seed)) & np.uint64(0xFFFFFFFF)
    x ^= x >> np.uint64(15)
    return (x % np.uint64(P)).astype(np.int16)


@nb.njit(cache=True)
def _bfs_order(indptr, indices, n):
    order = np.empty(n, dtype=np.int64)
    seen = np.zeros(n, dtype=np.bool_)
    head = 0
    tail = 0
    for s in range(n):
        if seen[s]:
            continue
        seen[s] = True
        order[tail] = s
        tail += 1
        while head < tail:
            u = order[head]
            head += 1
            for j in range(indptr[u], indptr[u + 1]):
                v = indices[j]
                if not seen[v]:
                    seen[v] = True
                    order[tail] = v
                    tail += 1
    return order


@nb.njit(cache=True)
def _ldg(indptr, indices, order, P, cap):
    n = len(indptr) - 1
    part = np.full(n, -1, dtype=np.int16)
    load = np.zeros(P, dtype=np.float64)
    cnt = np.zeros(P, dtype=np.float64)
    for t in range(n):
        v = order[t]
        for p in range(P):
            cnt[p] = 0.0
        for j in range(indptr[v], indptr[v + 1]):
            q = part[indices[j]]
            if q >= 0:
                cnt[q] += 1.0
        best = -1
        best_score = -1.0
        for p in range(P):
            w = 1.0 - load[p] / cap
            if w < 0.0:
                w = 0.0
            sc = cnt[p] * w
            if sc > best_score or (sc == best_score and load[p] < load[best]):
                best_score = sc
                best = p
        part[v] = best
        load[best] += max(1, indptr[v + 1] - indptr[v])
    return part


def ldg_partition(indptr, indices, P: int, eps: float = 0.05) -> np.ndarray:
    n = len(indptr) - 1
    order = _bfs_order(indptr, indices, n)
    total = float(np.maximum(np.diff(indptr), 1).sum())
    cap = (1.0 + eps) * total / P
    return _ldg(indptr, indices, order, P, cap)


def make_partition(name: str, indptr, indices, P: int, **kw) -> np.ndarray:
    if P == 1:
        return np.zeros(len(indptr) - 1, dtype=np.int16)
    if name == "hash":
        return hash_partition(len(indptr) - 1, P, **kw)
    if name == "ldg":
        return ldg_partition(indptr, indices, P, **kw)
    raise ValueError(f"unknown partitioner {name}")


# ------------------------------------------------------------------------ metrics
@nb.njit(cache=True)
def _mirror_masks(indptr, indices, part):
    """bit p set <=> node has a neighbour in partition p != own partition (P <= 64)."""
    n = len(indptr) - 1
    mask = np.zeros(n, dtype=np.uint64)
    for v in range(n):
        pv = part[v]
        m = np.uint64(0)
        for j in range(indptr[v], indptr[v + 1]):
            q = part[indices[j]]
            if q != pv:
                m |= np.uint64(1) << np.uint64(q)
        mask[v] = m
    return mask


@nb.njit(cache=True)
def _halo_edges(indptr, indices, part, mask, P):
    """Per partition p: number of directed ghost->ghost adjacencies among p's ghosts
    (the extra data exact triangle counting would have to replicate)."""
    out = np.zeros(P, dtype=np.int64)
    one = np.uint64(1)
    for v in range(len(indptr) - 1):
        mv = mask[v]
        if mv == 0:
            continue
        for p in range(P):
            if (mv >> np.uint64(p)) & one:
                c = 0
                for j in range(indptr[v], indptr[v + 1]):
                    u = indices[j]
                    if part[u] != p and (mask[u] >> np.uint64(p)) & one:
                        c += 1
                out[p] += c
    return out


def _popcount64(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64)
    c = np.zeros(len(x), dtype=np.int64)
    for b in range(64):
        c += ((x >> np.uint64(b)) & np.uint64(1)).astype(np.int64)
    return c


def partition_metrics(indptr, indices, part, P) -> dict:
    deg = np.diff(indptr)
    src_part = np.repeat(part, deg)
    dst_part = part[indices]
    cut = int((src_part != dst_part).sum() // 2)
    m = int(len(indices) // 2)
    mask = _mirror_masks(indptr, indices, part) if P > 1 else np.zeros(len(deg), np.uint64)
    copies = _popcount64(mask) if P > 1 else np.zeros(len(deg), np.int64)
    n_nodes = np.bincount(part, minlength=P)
    n_edges = np.bincount(part, weights=deg, minlength=P)
    ghosts = np.zeros(P, dtype=np.int64)
    if P > 1:
        for p in range(P):
            ghosts[p] = int(((mask >> np.uint64(p)) & np.uint64(1)).sum())
    halo = _halo_edges(indptr, indices, part, mask, P) if P > 1 else np.zeros(P, np.int64)
    return {
        "P": int(P),
        "edges": m,
        "cut_edges": cut,
        "cut_fraction": cut / max(m, 1),
        "node_balance": float(n_nodes.max() / max(n_nodes.mean(), 1)),
        "edge_balance": float(n_edges.max() / max(n_edges.mean(), 1)),
        "ghosts_total": int(ghosts.sum()),
        "replication_factor": float((len(deg) + copies.sum()) / max(len(deg), 1)),
        "boundary_nodes": int((copies > 0).sum()),
        "halo_ghost_ghost_entries": int(halo.sum()),
        "halo_bytes_int32": int(halo.sum() * 4),
    }


# ------------------------------------------------------------------ store builder
@nb.njit(cache=True)
def _local_rows(indptr, indices, own, g2l):
    no = len(own)
    ptr = np.zeros(no + 1, dtype=np.int64)
    for i in range(no):
        u = own[i]
        ptr[i + 1] = ptr[i] + (indptr[u + 1] - indptr[u])
    idx = np.empty(ptr[no], dtype=np.int32)
    for i in range(no):
        u = own[i]
        k = ptr[i]
        for j in range(indptr[u], indptr[u + 1]):
            idx[k] = g2l[indices[j]]
            k += 1
        idx[ptr[i]:ptr[i + 1]] = np.sort(idx[ptr[i]:ptr[i + 1]])
    return ptr, idx


@nb.njit(cache=True)
def _halo_rows(indptr, indices, ghosts, g2l):
    ng = len(ghosts)
    ptr = np.zeros(ng + 1, dtype=np.int64)
    for i in range(ng):
        u = ghosts[i]
        c = 0
        for j in range(indptr[u], indptr[u + 1]):
            if g2l[indices[j]] >= 0:
                c += 1
        ptr[i + 1] = ptr[i] + c
    idx = np.empty(ptr[ng], dtype=np.int32)
    for i in range(ng):
        u = ghosts[i]
        k = ptr[i]
        for j in range(indptr[u], indptr[u + 1]):
            l = g2l[indices[j]]
            if l >= 0:
                idx[k] = l
                k += 1
        idx[ptr[i]:ptr[i + 1]] = np.sort(idx[ptr[i]:ptr[i + 1]])
    return ptr, idx


def build_store(out_dir, indptr, indices, part, P, halo: bool = False) -> dict:
    """Write one directory per partition (see module docstring). Returns metadata."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(indptr) - 1
    deg = np.diff(indptr).astype(np.int32)
    mask = _mirror_masks(indptr, indices, part) if P > 1 else np.zeros(n, np.uint64)
    g2l = np.full(n, -1, dtype=np.int32)
    info = []
    for p in range(P):
        own = np.flatnonzero(part == p).astype(np.int32)
        ghosts = (np.flatnonzero((mask >> np.uint64(p)) & np.uint64(1)).astype(np.int32)
                  if P > 1 else np.empty(0, np.int32))
        no, ng = len(own), len(ghosts)
        g2l[own] = np.arange(no, dtype=np.int32)
        g2l[ghosts] = np.arange(no, no + ng, dtype=np.int32)
        adj_ptr, adj_idx = _local_rows(indptr, indices, own, g2l)
        # mirrors of owned nodes
        om = mask[own]
        bits = [((om >> np.uint64(q)) & np.uint64(1)).astype(bool) for q in range(P)] if P > 1 else []
        mcount = np.zeros(no, dtype=np.int64)
        for q in range(len(bits)):
            mcount += bits[q]
        mir_ptr = np.zeros(no + 1, dtype=np.int64)
        np.cumsum(mcount, out=mir_ptr[1:])
        mir_pid = np.empty(mir_ptr[-1], dtype=np.int16)
        fill = mir_ptr[:-1].copy()
        for q in range(len(bits)):
            sel = np.flatnonzero(bits[q])
            mir_pid[fill[sel]] = q
            fill[sel] += 1
        d = out_dir / f"part-{p:04d}"
        d.mkdir(exist_ok=True)
        arrays = {
            "own_gid": own, "ghost_gid": ghosts, "ghost_pid": part[ghosts].astype(np.int16),
            "adj_ptr": adj_ptr, "adj_idx": adj_idx,
            "deg": np.concatenate([deg[own], deg[ghosts]]).astype(np.int32),
            "mir_ptr": mir_ptr, "mir_pid": mir_pid,
        }
        if halo:
            hp, hi = _halo_rows(indptr, indices, ghosts, g2l)
            arrays["halo_ptr"], arrays["halo_idx"] = hp, hi
        nbytes = 0
        for k, a in arrays.items():
            np.save(d / f"{k}.npy", a)
            nbytes += a.nbytes
        info.append({"pid": p, "owned": no, "ghosts": ng, "adj_entries": int(len(adj_idx)),
                     "bytes": int(nbytes)})
        g2l[own] = -1
        g2l[ghosts] = -1
    import hashlib
    fp = hashlib.sha1(np.ascontiguousarray(part).tobytes() + np.ascontiguousarray(indptr).tobytes()).hexdigest()
    meta = {"P": P, "n": n, "halo": halo, "partitions": info, "fingerprint": fp,
            "store_bytes": int(sum(i["bytes"] for i in info))}
    (out_dir / "store.json").write_text(json.dumps(meta, indent=1))
    return meta
