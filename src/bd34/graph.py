"""In-memory graph kernels (numba): CSR, exact triangle counts, LazyFox node order.

These run on a single machine and serve as (a) the driver-side preprocessing used to
build partitions and (b) the exact oracle against which the partition-aware triangle
estimator is evaluated.
"""
from __future__ import annotations

import numba as nb
import numpy as np


# ------------------------------------------------------------------------------ CSR
@nb.njit(cache=True)
def _fill_csr(src, dst, indptr, indices):
    pos = indptr[:-1].copy()
    for e in range(len(src)):
        u, v = src[e], dst[e]
        indices[pos[u]] = v
        pos[u] += 1
        indices[pos[v]] = u
        pos[v] += 1


@nb.njit(parallel=True, cache=True)
def _sort_rows(indptr, indices):
    for u in nb.prange(len(indptr) - 1):
        indices[indptr[u]:indptr[u + 1]] = np.sort(indices[indptr[u]:indptr[u + 1]])


def build_csr(src: np.ndarray, dst: np.ndarray, n: int):
    """Symmetric CSR (indptr int64, indices int32, rows sorted) of an undirected graph
    given as canonical edges (each undirected edge once)."""
    deg = np.bincount(src, minlength=n) + np.bincount(dst, minlength=n)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(deg, out=indptr[1:])
    indices = np.empty(indptr[-1], dtype=np.int32)
    _fill_csr(src, dst, indptr, indices)
    _sort_rows(indptr, indices)
    return indptr, indices


def degrees(indptr):
    return np.diff(indptr).astype(np.int32)


# ------------------------------------------------------------------------ triangles
@nb.njit(cache=True)
def _forward_lists(indptr, indices, deg):
    """Orient each edge from lower to higher (degree, id) rank."""
    n = len(indptr) - 1
    fdeg = np.zeros(n, dtype=np.int64)
    for u in range(n):
        du = deg[u]
        for j in range(indptr[u], indptr[u + 1]):
            v = indices[j]
            dv = deg[v]
            if du < dv or (du == dv and u < v):
                fdeg[u] += 1
    fptr = np.zeros(n + 1, dtype=np.int64)
    for u in range(n):
        fptr[u + 1] = fptr[u] + fdeg[u]
    fidx = np.empty(fptr[n], dtype=np.int32)
    for u in range(n):
        du = deg[u]
        k = fptr[u]
        for j in range(indptr[u], indptr[u + 1]):
            v = indices[j]
            dv = deg[v]
            if du < dv or (du == dv and u < v):
                fidx[k] = v
                k += 1
    return fptr, fidx


@nb.njit(parallel=True, cache=True)
def _count_forward(fptr, fidx, n):
    nt = nb.get_num_threads()
    counts = np.zeros((nt, n), dtype=np.int64)
    stamp = np.zeros((nt, n), dtype=np.int32)
    for u in nb.prange(n):
        tid = nb.get_thread_id()
        mark = u + 1
        for j in range(fptr[u], fptr[u + 1]):
            stamp[tid, fidx[j]] = mark
        for j in range(fptr[u], fptr[u + 1]):
            v = fidx[j]
            for k in range(fptr[v], fptr[v + 1]):
                w = fidx[k]
                if stamp[tid, w] == mark:
                    counts[tid, u] += 1
                    counts[tid, v] += 1
                    counts[tid, w] += 1
    out = np.zeros(n, dtype=np.int64)
    for t in range(nt):
        out += counts[t]
    return out


def triangle_counts(indptr, indices):
    """Exact number of triangles through every node (forward algorithm, O(m^1.5))."""
    n = len(indptr) - 1
    deg = np.diff(indptr)
    fptr, fidx = _forward_lists(indptr, indices, deg)
    return _count_forward(fptr, fidx, n)


# ----------------------------------------------------------------- LazyFox ordering
def lazyfox_cc(tri: np.ndarray, deg: np.ndarray) -> np.ndarray:
    """Local clustering coefficient exactly as LazyFox computes it (float32):
    CC = k / (d (d-1)) with k = 2 * triangles; 0 for d <= 1."""
    tri = np.asarray(tri)
    deg = np.asarray(deg)
    out = np.zeros(len(deg), dtype=np.float32)
    ok = deg > 1
    k = (2.0 * tri[ok]).astype(np.float32)
    d = deg[ok].astype(np.float32)
    out[ok] = k / (d * (d - np.float32(1.0)))
    return out


def lazyfox_order(cc: np.ndarray, deg: np.ndarray) -> np.ndarray:
    """Node processing order of LazyFox: CC desc, then degree desc, then id asc
    (two std::stable_sort passes in the reference C++)."""
    ids = np.arange(len(cc), dtype=np.int64)
    return np.lexsort((ids, -deg.astype(np.int64), -cc.astype(np.float32)))


def rank_positions(order: np.ndarray) -> np.ndarray:
    pos = np.empty(len(order), dtype=np.int64)
    pos[order] = np.arange(len(order), dtype=np.int64)
    return pos
