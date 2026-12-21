"""Quality metrics for overlapping covers.

A *cover* is a list of communities; each community is a 1-D array of node ids.

Implemented metrics
-------------------
* ``onmi``  - overlapping NMI of McDaid, Greene & Hurley (2011), returning both the
  ``max`` normalisation (used by the ``onmi`` tool and by LazyFox) and the original
  Lancichinetti-Fortunato-Kertesz (LFK) normalisation.
* ``avg_f1`` - average F1 score of Yang & Leskovec (2013/2015), the symmetric
  best-match F1 used in the SNAP ground-truth literature.
* ``cover_stats`` - size / overlap / coverage descriptives.

All pairwise intersections are computed with one sparse matrix product, so the
metrics scale to covers with hundreds of thousands of communities.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


# ----------------------------------------------------------------------------- helpers
def _membership_matrix(cover, node_index: dict | None, n_nodes: int | None):
    """Return a CSR (n_nodes x n_comms) boolean membership matrix."""
    rows, cols = [], []
    for j, comm in enumerate(cover):
        comm = np.unique(np.asarray(comm, dtype=np.int64))
        if node_index is not None:
            comm = np.fromiter((node_index[v] for v in comm if v in node_index), dtype=np.int64)
        rows.append(comm)
        cols.append(np.full(len(comm), j, dtype=np.int64))
    r = np.concatenate(rows) if rows else np.empty(0, np.int64)
    c = np.concatenate(cols) if cols else np.empty(0, np.int64)
    m = sp.csr_matrix((np.ones(len(r), dtype=np.float64), (r, c)), shape=(n_nodes, len(cover)))
    m.data[:] = 1.0  # duplicates collapse to 1
    return m


def restrict_cover(cover, universe):
    """Keep only nodes in ``universe`` and drop communities that become empty
    (standard protocol when comparing against SNAP top-5000 ground truth)."""
    universe = np.unique(np.asarray(universe, dtype=np.int64))
    out = []
    for comm in cover:
        c = np.intersect1d(np.asarray(comm, dtype=np.int64), universe, assume_unique=False)
        if len(c):
            out.append(c)
    return out


def _h(w, n):
    """h(w, n) = -w log2(w / n), with h(0, n) = 0. Vectorised."""
    w = np.asarray(w, dtype=np.float64)
    out = np.zeros_like(w)
    nz = w > 0
    out[nz] = -w[nz] * np.log2(w[nz] / n)
    return out


def _cond_entropy(sizes_x, sizes_y, inter: sp.csr_matrix, n):
    """For every community X_k return min_l H(X_k | Y_l) restricted to valid
    overlapping pairs (McDaid et al. 2011), plus H(X_k)."""
    sx = np.asarray(sizes_x, dtype=np.float64)
    hx = _h(sx, n) + _h(n - sx, n)  # H(X_k)
    best = hx.copy()
    coo = inter.tocoo()
    if coo.nnz:
        k, l, d = coo.row, coo.col, coo.data.astype(np.float64)
        c = sx[k] - d                       # in X_k only
        b = np.asarray(sizes_y, dtype=np.float64)[l] - d  # in Y_l only
        a = n - b - c - d                   # in neither
        ha, hb, hc, hd = _h(a, n), _h(b, n), _h(c, n), _h(d, n)
        valid = (ha + hd) >= (hb + hc)
        hcond = ha + hb + hc + hd - _h(b + d, n) - _h(a + c, n)
        hcond = np.where(valid, hcond, hx[k])
        np.minimum.at(best, k, hcond)
    return best, hx


@dataclass
class OnmiResult:
    onmi_max: float
    onmi_lfk: float

    def as_dict(self):
        return {"onmi_max": self.onmi_max, "onmi_lfk": self.onmi_lfk}


def onmi(cover_x, cover_y, universe=None) -> OnmiResult:
    """Overlapping NMI between two covers.

    ``universe``: node ids defining N. Defaults to the union of nodes in both covers
    (this is what McDaid's reference ``onmi`` tool does).
    """
    cover_x = [np.asarray(c, dtype=np.int64) for c in cover_x if len(c)]
    cover_y = [np.asarray(c, dtype=np.int64) for c in cover_y if len(c)]
    if not cover_x or not cover_y:
        return OnmiResult(0.0, 0.0)
    if universe is None:
        universe = np.unique(np.concatenate(cover_x + cover_y))
    universe = np.unique(np.asarray(universe, dtype=np.int64))
    n = float(len(universe))
    # map node ids to 0..n-1 via searchsorted (fast, no dict)
    def remap(cover):
        out = []
        for c in cover:
            c = np.unique(c)
            pos = np.searchsorted(universe, c)
            ok = (pos < len(universe)) & (universe[np.minimum(pos, len(universe) - 1)] == c)
            out.append(pos[ok])
        return out
    cx, cy = remap(cover_x), remap(cover_y)
    mx = _membership_matrix(cx, None, int(n))
    my = _membership_matrix(cy, None, int(n))
    sizes_x = np.asarray(mx.sum(axis=0)).ravel()
    sizes_y = np.asarray(my.sum(axis=0)).ravel()
    inter = (mx.T @ my).tocsr()
    hxy, hx = _cond_entropy(sizes_x, sizes_y, inter, n)
    hyx, hy = _cond_entropy(sizes_y, sizes_x, inter.T.tocsr(), n)
    HX, HY = hx.sum(), hy.sum()
    mutual = 0.5 * (HX - hxy.sum() + HY - hyx.sum())
    nmi_max = mutual / max(HX, HY) if max(HX, HY) > 0 else 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        rx = np.where(hx > 0, hxy / hx, 0.0)
        ry = np.where(hy > 0, hyx / hy, 0.0)
    nmi_lfk = 1.0 - 0.5 * (rx.mean() + ry.mean())
    return OnmiResult(float(nmi_max), float(nmi_lfk))


def avg_f1(detected, truth) -> dict:
    """Average F1 (Yang & Leskovec): mean of best-match F1 in both directions."""
    detected = [np.unique(np.asarray(c, dtype=np.int64)) for c in detected if len(c)]
    truth = [np.unique(np.asarray(c, dtype=np.int64)) for c in truth if len(c)]
    if not detected or not truth:
        return {"f1": 0.0, "f1_truth_to_detected": 0.0, "f1_detected_to_truth": 0.0}
    universe = np.unique(np.concatenate(detected + truth))
    remap = lambda cov: [np.searchsorted(universe, c) for c in cov]
    md = _membership_matrix(remap(detected), None, len(universe))
    mt = _membership_matrix(remap(truth), None, len(universe))
    sd = np.asarray(md.sum(axis=0)).ravel()
    st = np.asarray(mt.sum(axis=0)).ravel()
    inter = (mt.T @ md).tocoo()  # truth x detected
    f1 = 2.0 * inter.data / (st[inter.row] + sd[inter.col])
    best_t = np.zeros(len(truth))
    best_d = np.zeros(len(detected))
    np.maximum.at(best_t, inter.row, f1)
    np.maximum.at(best_d, inter.col, f1)
    t2d, d2t = best_t.mean(), best_d.mean()
    return {"f1": float(0.5 * (t2d + d2t)), "f1_truth_to_detected": float(t2d),
            "f1_detected_to_truth": float(d2t)}


def cover_stats(cover, n_nodes: int | None = None) -> dict:
    sizes = np.array([len(c) for c in cover], dtype=np.int64)
    if len(sizes) == 0:
        return {"communities": 0}
    allnodes = np.concatenate([np.asarray(c, dtype=np.int64) for c in cover])
    uniq, counts = np.unique(allnodes, return_counts=True)
    out = {
        "communities": int(len(sizes)),
        "size_mean": float(sizes.mean()),
        "size_median": float(np.median(sizes)),
        "size_max": int(sizes.max()),
        "covered_nodes": int(len(uniq)),
        "memberships_per_covered_node": float(counts.mean()),
        "overlapping_nodes": int((counts > 1).sum()),
    }
    if n_nodes:
        out["coverage"] = float(len(uniq) / n_nodes)
    return out


def evaluate(detected, truth, universe_from_truth: bool = True) -> dict:
    """Full evaluation against ground truth using the SNAP top-5000 protocol:
    detected communities are restricted to nodes that appear in the ground truth."""
    if universe_from_truth:
        uni = np.unique(np.concatenate([np.asarray(c, dtype=np.int64) for c in truth]))
        det = restrict_cover(detected, uni)
    else:
        det = detected
    res = {}
    res.update(onmi(det, truth).as_dict())
    res.update(avg_f1(det, truth))
    res["detected_after_restriction"] = len(det)
    return res
