"""Exact filtered nearest neighbours and recall."""
from __future__ import annotations

import numpy as np

CHUNK = 262_144


def sqdist(vectors_u8: np.ndarray, q_u8: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance from each row to q. Exact in float32: every partial
    sum is an integer below 2**24 (192 * 255**2 = 12,484,800)."""
    x = np.asarray(vectors_u8, dtype=np.float32)
    q = q_u8.astype(np.float32)
    diff = x - q
    return np.einsum("ij,ij->i", diff, diff)


def scan(vectors_u8: np.ndarray, rows: np.ndarray, q_u8: np.ndarray, k: int = 10):
    """Exact top-k among `rows` (sorted row ids). Returns (ids, squared distances)."""
    if len(rows) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    best_i, best_d = [], []
    for s in range(0, len(rows), CHUNK):
        part = rows[s : s + CHUNK]
        d = sqdist(vectors_u8[part], q_u8)
        if len(d) > k:
            sel = np.argpartition(d, k)[:k]
            part, d = part[sel], d[sel]
        best_i.append(part)
        best_d.append(d)
    ids, d = np.concatenate(best_i), np.concatenate(best_d)
    order = np.argsort(d, kind="stable")[:k]
    return ids[order].astype(np.int64), d[order]


def recall(found_dist: np.ndarray, true_dist: np.ndarray) -> float:
    """Share of the true neighbours recovered, counted by distance so that ties at the
    cut-off do not matter. `true_dist` holds the exact distances of the true top-k
    (fewer than k if fewer rows match). An empty truth is not scored."""
    if len(true_dist) == 0:
        return float("nan")
    cut = true_dist[-1]
    return float(min(int(np.sum(np.asarray(found_dist) <= cut)), len(true_dist)) / len(true_dist))
