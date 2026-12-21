"""Partition-local numba kernels of Distributed LazyFox (D-LazyFox).

Notation (identical to LazyFox / FOX):
    d_y      degree of node y in the whole graph
    k_yC     deg(y, C): number of neighbours of y inside community C
    s_C      |C|,   E_C = sum_y k_yC / 2 (internal edges),  rho_C = E_C / C(s_C, 2)
    cc       global average clustering coefficient

LazyFox's estimated weighted community clustering of a member y of C is

    W(y, C) = rho_C * a_y(k_yC) / (s_C - 1 + d_y - k_yC),
    a_y(k)  = k (k - 1) / ((d_y - 1) * cc)          (0 if k < 2 or d_y < 2)

and W(C) = sum_{y in C} W(y, C).  LazyFox evaluates a join / leave of node x by
re-summing W over the whole altered community, which costs O(|C|) per candidate.

Community sketch.  For every community we keep the size, the internal degree sum
E2 = 2 E, and three shifted sums

    T_delta(C) = sum_{y in C} a_y(k_yC) / (s_C - 1 + delta + d_y - k_yC),  delta in {-1, 0, +1}.

Because a join (leave) changes |C| by +1 (-1) and changes k_yC only for neighbours of
x, W(C + x) and W(C - x) follow *exactly* from the sketch plus a correction over the
neighbours of x:

    W(C + x) = rho' [ T_+1 + sum_{y in N_C(x)} (a_y(k+1)/(s+b-1) - a_y(k)/(s+b)) + a_x(k_x)/(s + d_x - k_x) ]
    W(C - x) = rho''[ T_-1 - a_x(k_x)/(s-2+b_x) + sum_{y in N_C(x)} (a_y(k-1)/(s-1+b) - a_y(k)/(s-2+b)) ]

with b = d_y - k_yC.  Every candidate move is therefore scored in O(deg(x)) time with
the same value LazyFox would compute, independent of community size.
"""
from __future__ import annotations

import numba as nb
import numpy as np


# ------------------------------------------------------------------------ helpers
@nb.njit(inline="always")
def _a(k, d, cc):
    if d <= 1 or k <= 1:
        return 0.0
    return k * (k - 1.0) / ((d - 1.0) * cc)


@nb.njit(inline="always")
def _rho(e2, s):
    if s < 2:
        return 0.0
    return e2 / (s * (s - 1.0))


@nb.njit(inline="always")
def _better(gain, c, best_g, best_c, rtol):
    """Strictly better gain (beyond float noise), ties -> smaller community id."""
    if best_c == -1:
        return True
    eps = rtol * max(abs(gain), abs(best_g))
    if gain > best_g + eps:
        return True
    return gain >= best_g - eps and c < best_c


# --------------------------------------------------------------------- triangles
@nb.njit(parallel=True, cache=True)
def local_triangles(no, L, adj_ptr, adj_idx, halo_ptr, halo_idx, use_halo):
    """Per owned node: (t, t_known, pairs_known, ghost_pairs).

    use_halo=True : exact count, needs ghost rows restricted to known nodes (halo).
    use_halo=False: counts only neighbour pairs with at least one owned endpoint
                    (whose adjacency is local); ghost-ghost pairs are unknown.
    """
    t = np.zeros(no, dtype=np.float64)
    tk = np.zeros(no, dtype=np.float64)
    pk = np.zeros(no, dtype=np.float64)
    gp = np.zeros(no, dtype=np.float64)
    nt = nb.get_num_threads()
    stamp = np.zeros((nt, L), dtype=np.int32)
    for x in nb.prange(no):
        tid = nb.get_thread_id()
        mark = x + 1
        d = adj_ptr[x + 1] - adj_ptr[x]
        g = 0
        for j in range(adj_ptr[x], adj_ptr[x + 1]):
            y = adj_idx[j]
            stamp[tid, y] = mark
            if y >= no:
                g += 1
        a_all = 0.0   # sum_y |N(x) & N(y)| over all neighbours (exact mode)
        a_own = 0.0   # same, owned y only
        b_own = 0.0   # owned y, owned z
        for j in range(adj_ptr[x], adj_ptr[x + 1]):
            y = adj_idx[j]
            if y < no:
                c = 0
                co = 0
                for k in range(adj_ptr[y], adj_ptr[y + 1]):
                    z = adj_idx[k]
                    if stamp[tid, z] == mark:
                        c += 1
                        if z < no:
                            co += 1
                a_own += c
                b_own += co
                a_all += c
            elif use_halo:
                gy = y - no
                c = 0
                for k in range(halo_ptr[gy], halo_ptr[gy + 1]):
                    if stamp[tid, halo_idx[k]] == mark:
                        c += 1
                a_all += c
        known = a_own - 0.5 * b_own
        tk[x] = known
        pk[x] = d * (d - 1) / 2.0 - g * (g - 1) / 2.0
        gp[x] = g * (g - 1) / 2.0
        t[x] = 0.5 * a_all if use_halo else known
    return t, tk, pk, gp


def estimate_triangles(tk, pk, gp, fallback_closure: float):
    """Partition-aware estimate: unknown ghost-ghost pairs close at the node's own
    observed closure rate (or the partition-wide rate if the node has no known pair)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(pk > 0, tk / np.maximum(pk, 1e-300), fallback_closure)
    return tk + rate * gp


# -------------------------------------------------------- greedy initial clustering
@nb.njit(cache=True)
def lfmis_sweep(order, adj_ptr, adj_idx, pos, capt):
    """One BSP sweep of the parallel greedy initialisation.

    LazyFox: in node order, an unassigned node opens a new community and captures all
    its unassigned neighbours.  Equivalently, node x is a seed iff none of its
    higher-ranked neighbours is a seed; otherwise it belongs to the highest-ranked
    (smallest position) seed neighbour.  A node can be decided once all of its
    higher-ranked neighbours are decided.  ``capt`` holds the seed position (-1 =
    undecided).  Returns a mask of owned nodes decided in this sweep.
    """
    newly = np.zeros(len(order), dtype=np.bool_)
    big = np.int64(1) << np.int64(62)
    for t in range(len(order)):
        x = order[t]
        if capt[x] != -1:
            continue
        px = pos[x]
        ok = True
        best = big
        for j in range(adj_ptr[x], adj_ptr[x + 1]):
            y = adj_idx[j]
            py = pos[y]
            if py < px:
                cy = capt[y]
                if cy == -1:
                    ok = False
                    break
                if cy == py and py < best:
                    best = py
        if ok:
            capt[x] = best if best != big else px
            newly[x] = True
    return newly


# ----------------------------------------------------------- membership degrees
@nb.njit(parallel=True, cache=True)
def recompute_d(no, adj_ptr, adj_idx, m_ptr, m_comm, d_out):
    """k_yC for every membership (y, C) of an owned node y."""
    for y in nb.prange(no):
        a0 = m_ptr[y]
        a1 = m_ptr[y + 1]
        for q in range(a0, a1):
            d_out[q] = 0
        if a1 == a0:
            continue
        for j in range(adj_ptr[y], adj_ptr[y + 1]):
            z = adj_idx[j]
            for k in range(m_ptr[z], m_ptr[z + 1]):
                c = m_comm[k]
                for q in range(a0, a1):
                    if m_comm[q] == c:
                        d_out[q] += 1
                        break


@nb.njit(cache=True)
def sketch_terms(no, deg, m_ptr, m_comm, m_d, S, cc):
    """Per owned membership: (comm, k, T_-1 term, T_0 term, T_+1 term)."""
    M = m_ptr[no]
    comm = np.empty(M, dtype=np.int32)
    kk = np.empty(M, dtype=np.float64)
    tm = np.zeros(M, dtype=np.float64)
    t0 = np.zeros(M, dtype=np.float64)
    tp = np.zeros(M, dtype=np.float64)
    for y in range(no):
        dy = deg[y]
        for q in range(m_ptr[y], m_ptr[y + 1]):
            c = m_comm[q]
            k = m_d[q]
            s = S[c]
            b = dy - k
            av = _a(k, dy, cc)
            comm[q] = c
            kk[q] = k
            if s >= 3:
                tm[q] = av / (s - 2.0 + b)
            if s >= 2:
                t0[q] = av / (s - 1.0 + b)
            tp[q] = av / (s + b)
    return comm, kk, tm, t0, tp


# ------------------------------------------------------------------ move decision
@nb.njit(parallel=True, cache=True)
def decide(batch, adj_ptr, adj_idx, deg, m_ptr, m_comm, m_d, S, E2, Tm, T0, Tp, cc, rtol):
    """Best leave and best join for every node of ``batch`` against one snapshot.

    Returns (leave_comm, join_comm, leave_gain, join_gain); -1 = no improving move.
    Ties (within ``rtol``) are broken towards the smallest community id, as LazyFox
    iterates candidate communities in ascending id order.
    """
    nbch = len(batch)
    leave = np.full(nbch, -1, dtype=np.int32)
    join = np.full(nbch, -1, dtype=np.int32)
    gl = np.zeros(nbch, dtype=np.float64)
    gj = np.zeros(nbch, dtype=np.float64)
    for i in nb.prange(nbch):
        x = batch[i]
        dx = deg[x]
        g = 0
        for j in range(adj_ptr[x], adj_ptr[x + 1]):
            z = adj_idx[j]
            g += m_ptr[z + 1] - m_ptr[z]
        cs = np.empty(g, dtype=np.int32)
        jc = np.empty(g, dtype=np.float64)
        lc = np.empty(g, dtype=np.float64)
        t = 0
        for j in range(adj_ptr[x], adj_ptr[x + 1]):
            z = adj_idx[j]
            dz = deg[z]
            for k in range(m_ptr[z], m_ptr[z + 1]):
                c = m_comm[k]
                kz = m_d[k]
                s = S[c]
                b = dz - kz
                a_now = _a(kz, dz, cc)
                cs[t] = c
                jc[t] = _a(kz + 1, dz, cc) / (s + b - 1.0) - a_now / (s + b)
                if s >= 3:
                    lc[t] = _a(kz - 1, dz, cc) / (s - 1.0 + b) - a_now / (s - 2.0 + b)
                else:
                    lc[t] = 0.0
                t += 1
        order = np.argsort(cs)
        o0 = m_ptr[x]
        o1 = m_ptr[x + 1]
        seen = np.zeros(o1 - o0, dtype=np.bool_)
        best_l = -1
        best_lg = 0.0
        best_j = -1
        best_jg = 0.0
        p = 0
        while p < g + (o1 - o0):
            # groups from neighbours first, then own communities with no neighbour in them
            if p < g:
                c = cs[order[p]]
                cnt = 0
                js = 0.0
                ls = 0.0
                while p < g and cs[order[p]] == c:
                    js += jc[order[p]]
                    ls += lc[order[p]]
                    cnt += 1
                    p += 1
                own = -1
                for q in range(o0, o1):
                    if m_comm[q] == c:
                        own = q
                        break
            else:
                q = o0 + (p - g)
                p += 1
                if seen[q - o0]:
                    continue
                c = m_comm[q]
                own = q
                cnt = 0
                js = 0.0
                ls = 0.0
            s = S[c]
            if s < 1:
                continue
            old = _rho(E2[c], s) * T0[c]
            if own >= 0:
                seen[own - o0] = True
                kx = m_d[own]
                if s <= 2:
                    new = 0.0
                else:
                    s2 = s - 1.0
                    rho2 = (E2[c] - 2.0 * kx) / (s2 * (s2 - 1.0))
                    new = rho2 * (Tm[c] - _a(kx, dx, cc) / (s - 2.0 + dx - kx) + ls)
                gain = new - old
                tol = rtol * (abs(old) + abs(new)) + 1e-15
                if gain > tol and _better(gain, c, best_lg, best_l, rtol):
                    best_l = c
                    best_lg = gain
            else:
                s1 = s + 1.0
                rho1 = (E2[c] + 2.0 * cnt) / (s1 * s)
                new = rho1 * (Tp[c] + js + _a(cnt, dx, cc) / (s + dx - cnt))
                gain = new - old
                tol = rtol * (abs(old) + abs(new)) + 1e-15
                if gain > tol and _better(gain, c, best_jg, best_j, rtol):
                    best_j = c
                    best_jg = gain
        leave[i] = best_l
        join[i] = best_j
        gl[i] = best_lg
        gj[i] = best_jg
    return leave, join, gl, gj


# --------------------------------------------------------- membership store helpers
@nb.njit(cache=True)
def changed_nodes(n, ptr_a, comm_a, d_a, ptr_b, comm_b, d_b):
    out = np.zeros(n, dtype=np.bool_)
    for v in range(n):
        la = ptr_a[v + 1] - ptr_a[v]
        lb = ptr_b[v + 1] - ptr_b[v]
        if la != lb:
            out[v] = True
            continue
        for t in range(la):
            if comm_a[ptr_a[v] + t] != comm_b[ptr_b[v] + t] or d_a[ptr_a[v] + t] != d_b[ptr_b[v] + t]:
                out[v] = True
                break
    return out


@nb.njit(cache=True)
def gather_rows(nodes, ptr, vals):
    tot = 0
    for v in nodes:
        tot += ptr[v + 1] - ptr[v]
    out = np.empty(tot, dtype=vals.dtype)
    lens = np.empty(len(nodes), dtype=np.int32)
    k = 0
    for i in range(len(nodes)):
        v = nodes[i]
        l = ptr[v + 1] - ptr[v]
        lens[i] = l
        out[k:k + l] = vals[ptr[v]:ptr[v + 1]]
        k += l
    return out, lens


@nb.njit(cache=True)
def diff_rows(nodes, ptr_a, comm_a, d_a, ptr_b, comm_b, d_b):
    """For each node: full=True if its community list changed (a -> b); otherwise
    collect the (node, comm, d) entries whose k changed."""
    full = np.zeros(len(nodes), dtype=np.bool_)
    cap = 0
    for i in range(len(nodes)):
        v = nodes[i]
        cap += ptr_b[v + 1] - ptr_b[v]
    un = np.empty(cap, dtype=np.int64)
    uc = np.empty(cap, dtype=np.int32)
    ud = np.empty(cap, dtype=np.int32)
    k = 0
    for i in range(len(nodes)):
        v = nodes[i]
        la = ptr_a[v + 1] - ptr_a[v]
        lb = ptr_b[v + 1] - ptr_b[v]
        if la != lb:
            full[i] = True
            continue
        same = True
        for t in range(lb):
            if comm_a[ptr_a[v] + t] != comm_b[ptr_b[v] + t]:
                same = False
                break
        if not same:
            full[i] = True
            continue
        for t in range(lb):
            if d_a[ptr_a[v] + t] != d_b[ptr_b[v] + t]:
                un[k] = v
                uc[k] = comm_b[ptr_b[v] + t]
                ud[k] = d_b[ptr_b[v] + t]
                k += 1
    return full, un[:k], uc[:k], ud[:k]


@nb.njit(cache=True)
def apply_updates(m_ptr, m_comm, m_d, loc, comm, d):
    """Set k of existing memberships (loc[i], comm[i]) to d[i]."""
    miss = 0
    for i in range(len(loc)):
        v = loc[i]
        found = False
        for q in range(m_ptr[v], m_ptr[v + 1]):
            if m_comm[q] == comm[i]:
                m_d[q] = d[i]
                found = True
                break
        if not found:
            miss += 1
    return miss
