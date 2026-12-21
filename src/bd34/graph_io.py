"""Graph and ground-truth I/O.

Processed graph layout (``data/processed/<name>/``)::

    edges.parquet/   Spark output: columns (src:int32, dst:int32), dense ids, src < dst, no dups
    node_ids.npy     int64  original SNAP id of every dense id (dense id = position)
    meta.json        {"n": .., "m": .., ...}

The canonical path is ``bd34 preprocess`` (Spark DataFrames, see ``spark_preprocess``).
``preprocess_local`` produces an identical result without Spark and is used for tests
and as a cross-check.
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import numba as nb
import numpy as np

CHUNK = 1 << 26  # 64 MiB


# --------------------------------------------------------------------------- parser
@nb.njit(cache=True)
def _parse_chunk(buf, vals, nvals, line_len, nlines, cur_len):
    """Parse unsigned ints from a byte buffer that ends at a line boundary.

    Lines starting with '#' are skipped. ``line_len`` receives the number of ints
    on each non-empty line (only used for community files).
    """
    i = 0
    n = len(buf)
    in_comment = False
    in_num = False
    acc = 0
    at_line_start = True
    while i < n:
        c = buf[i]
        if c == 10:  # \n
            if in_num:
                vals[nvals] = acc
                nvals += 1
                cur_len += 1
                in_num = False
            if cur_len > 0:
                line_len[nlines] = cur_len
                nlines += 1
            cur_len = 0
            in_comment = False
            at_line_start = True
        elif in_comment:
            pass
        elif at_line_start and c == 35:  # '#'
            in_comment = True
        elif 48 <= c <= 57:
            acc = acc * 10 + (c - 48) if in_num else (c - 48)
            in_num = True
            at_line_start = False
        else:
            if in_num:
                vals[nvals] = acc
                nvals += 1
                cur_len += 1
                in_num = False
            if c != 13 and c != 32 and c != 9:
                at_line_start = False
        i += 1
    return nvals, nlines, cur_len


def read_int_lines(path: str | os.PathLike, dtype=np.int64):
    """Stream a (optionally gzipped) whitespace-separated integer file.

    Returns ``(values, line_lengths)``.
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    vals = np.empty(1 << 20, dtype=dtype)
    lines = np.empty(1 << 16, dtype=np.int64)
    nvals = nlines = 0
    carry = b""
    with opener(path, "rb") as f:
        while True:
            block = f.read(CHUNK)
            eof = not block
            data = carry + block
            if not eof:
                cut = data.rfind(b"\n")
                if cut < 0:
                    carry = data
                    continue
                carry, data = data[cut + 1:], data[: cut + 1]
            elif data and not data.endswith(b"\n"):
                data += b"\n"
            buf = np.frombuffer(data, dtype=np.uint8)
            # grow output buffers conservatively (a value needs >= 2 bytes)
            need_v = nvals + len(buf) // 2 + 2
            if need_v > len(vals):
                vals = np.resize(vals, max(need_v, 2 * len(vals)))
            need_l = nlines + int(np.count_nonzero(buf == 10)) + 2
            if need_l > len(lines):
                lines = np.resize(lines, max(need_l, 2 * len(lines)))
            nvals, nlines, _ = _parse_chunk(buf, vals, nvals, lines, nlines, 0)
            if eof:
                break
    return vals[:nvals].copy(), lines[:nlines].copy()


def read_snap_edges(path) -> tuple[np.ndarray, np.ndarray]:
    vals, _ = read_int_lines(path, dtype=np.int64)
    if len(vals) % 2:
        raise ValueError(f"{path}: odd number of integers in an edge list")
    return vals[0::2], vals[1::2]


def canonicalize(u: np.ndarray, v: np.ndarray):
    """Drop self loops and duplicates, make undirected (u < v), relabel to dense ids.

    Returns ``(src, dst, node_ids)`` with int32 dense ids and int64 original ids.
    """
    keep = u != v
    u, v = u[keep], v[keep]
    lo = np.minimum(u, v).astype(np.int64)
    hi = np.maximum(u, v).astype(np.int64)
    del u, v
    node_ids = np.unique(np.concatenate([lo, hi]))
    lo = np.searchsorted(node_ids, lo)
    hi = np.searchsorted(node_ids, hi)
    key = np.unique((lo << 32) | hi)
    src = (key >> 32).astype(np.int32)
    dst = (key & 0xFFFFFFFF).astype(np.int32)
    return src, dst, node_ids


# ------------------------------------------------------------------ processed graph
def processed_dir(data_root, name) -> Path:
    return Path(data_root) / "processed" / name


def save_processed_local(data_root, name, src, dst, node_ids, extra: dict | None = None):
    """Write a processed graph without Spark (Parquet via pyarrow)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    d = processed_dir(data_root, name)
    (d / "edges.parquet").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"src": src, "dst": dst}), d / "edges.parquet" / "part-00000.parquet")
    np.save(d / "node_ids.npy", node_ids)
    meta = {"name": name, "n": int(len(node_ids)), "m": int(len(src))}
    meta.update(extra or {})
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def preprocess_local(raw_path, data_root, name):
    u, v = read_snap_edges(raw_path)
    raw_lines = len(u)
    src, dst, node_ids = canonicalize(u, v)
    return save_processed_local(data_root, name, src, dst, node_ids,
                                {"raw_edge_lines": int(raw_lines), "engine": "local"})


def load_processed(data_root, name):
    """Load a processed graph -> (src, dst, node_ids, meta)."""
    import pyarrow.parquet as pq

    d = processed_dir(data_root, name)
    meta = json.loads((d / "meta.json").read_text())
    tbl = pq.read_table(d / "edges.parquet", columns=["src", "dst"])
    src = tbl.column("src").to_numpy().astype(np.int32, copy=False)
    dst = tbl.column("dst").to_numpy().astype(np.int32, copy=False)
    node_ids = np.load(d / "node_ids.npy")
    return src, dst, node_ids, meta


# --------------------------------------------------------------------- ground truth
def read_communities(path, node_ids: np.ndarray | None = None, min_size: int = 1):
    """Read a SNAP community file (one community per line).

    If ``node_ids`` (sorted original ids) is given, ids are mapped to dense ids and
    nodes absent from the graph are dropped.
    """
    vals, lens = read_int_lines(path, dtype=np.int64)
    bounds = np.concatenate([[0], np.cumsum(lens)])
    if node_ids is not None:
        pos = np.searchsorted(node_ids, vals)
        pos_c = np.minimum(pos, len(node_ids) - 1)
        ok = node_ids[pos_c] == vals
        mapped = np.where(ok, pos_c, -1)
    else:
        mapped = vals
    out = []
    for i in range(len(lens)):
        c = mapped[bounds[i]:bounds[i + 1]]
        c = np.unique(c[c >= 0])
        if len(c) >= min_size:
            out.append(c)
    return out


def read_labels_as_cover(path, node_ids: np.ndarray | None = None):
    """Eu-core department labels ("node label" per line) -> list of communities."""
    vals, _ = read_int_lines(path, dtype=np.int64)
    nodes, labels = vals[0::2], vals[1::2]
    if node_ids is not None:
        pos = np.searchsorted(node_ids, nodes)
        pos_c = np.minimum(pos, len(node_ids) - 1)
        ok = node_ids[pos_c] == nodes
        nodes, labels = pos_c[ok], labels[ok]
    order = np.argsort(labels, kind="stable")
    nodes, labels = nodes[order], labels[order]
    cuts = np.flatnonzero(np.diff(labels)) + 1
    return [np.unique(c) for c in np.split(nodes, cuts) if len(c)]


def write_cover(path, cover, node_ids: np.ndarray | None = None):
    """Write communities one per line (tab separated), mapping back to original ids."""
    with open(path, "w") as f:
        for c in cover:
            ids = node_ids[c] if node_ids is not None else c
            f.write("\t".join(map(str, ids.tolist())))
            f.write("\n")


def read_cover(path, node_ids: np.ndarray | None = None):
    return read_communities(path, node_ids)
