"""Readers for the YFCC-10M filtered-search dataset (Big-ANN 2023 formats)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp

DATA = Path(__file__).resolve().parents[2] / "data"
YFCC = DATA / "yfcc"
BASE_URL = "https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/yfcc100M/"
FILES = [
    "base.10M.u8bin",
    "base.metadata.10M.spmat",
    "query.public.100K.u8bin",
    "query.metadata.public.100K.spmat",
    "GT.public.ibin",
]


def read_u8bin(path: Path, mmap: bool = True) -> np.ndarray:
    """uint32 n, uint32 d, then n*d unsigned bytes."""
    n, d = np.fromfile(path, dtype=np.uint32, count=2)
    if mmap:
        return np.memmap(path, dtype=np.uint8, mode="r", offset=8, shape=(int(n), int(d)))
    return np.fromfile(path, dtype=np.uint8, offset=8).reshape(int(n), int(d))


def read_spmat(path: Path) -> sp.csr_matrix:
    """int64 nrow, ncol, nnz; int64 indptr[nrow+1]; int32 indices[nnz]; float32 data[nnz]."""
    nrow, ncol, nnz = (int(v) for v in np.fromfile(path, dtype=np.int64, count=3))
    off = 24
    indptr = np.fromfile(path, dtype=np.int64, count=nrow + 1, offset=off)
    off += 8 * (nrow + 1)
    indices = np.fromfile(path, dtype=np.int32, count=nnz, offset=off)
    # The values are all ones; only the pattern matters, so they are not read.
    data = np.ones(nnz, dtype=np.bool_)
    return sp.csr_matrix((data, indices, indptr), shape=(nrow, ncol))


def read_gt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """uint32 n, uint32 k; int32 ids[n*k]; float32 distances[n*k]."""
    n, k = (int(v) for v in np.fromfile(path, dtype=np.uint32, count=2))
    ids = np.fromfile(path, dtype=np.int32, count=n * k, offset=8).reshape(n, k)
    dist = np.fromfile(path, dtype=np.float32, count=n * k, offset=8 + 4 * n * k).reshape(n, k)
    return ids, dist


class Corpus:
    """The first `n` vectors with their tags, plus the tag-to-rows inverted lists."""

    def __init__(self, n: int):
        base = read_u8bin(YFCC / "base.10M.u8bin")
        if n > base.shape[0]:
            raise ValueError(f"n={n} exceeds the {base.shape[0]} vectors available")
        self.n = n
        self.d = int(base.shape[1])
        self.vectors = base[:n]  # uint8 memmap
        meta = read_spmat(YFCC / "base.metadata.10M.spmat")
        self.tags_by_row = meta[:n].tocsr()
        self.tags_by_row.sort_indices()
        self.rows_by_tag = self.tags_by_row.tocsc()
        self.rows_by_tag.sort_indices()

    def rows_with_tag(self, tag: int) -> np.ndarray:
        c = self.rows_by_tag
        return c.indices[c.indptr[tag] : c.indptr[tag + 1]]

    def matching_rows(self, tags) -> np.ndarray:
        """Sorted row ids that carry every tag in `tags`."""
        lists = sorted((self.rows_with_tag(int(t)) for t in tags), key=len)
        out = lists[0]
        for other in lists[1:]:
            if len(out) == 0:
                break
            # Look each row of the short list up in the long one: the cost grows with
            # the short list, not with the long one.
            pos = np.searchsorted(other, out)
            pos[pos == len(other)] = len(other) - 1
            out = out[other[pos] == out]
        return out

    def rows_have_tags(self, rows: np.ndarray, tags) -> np.ndarray:
        """Boolean per row: does it carry every tag? Looks at the rows' own tag lists,
        which is what a filter applied after the search has to do."""
        r = self.tags_by_row
        ok = np.ones(len(rows), dtype=bool)
        starts, ends = r.indptr[rows], r.indptr[rows + 1]
        lens = ends - starts
        if len(rows) == 0:
            return ok
        idx = np.repeat(starts, lens) + (np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens))
        flat = r.indices[idx]
        owner = np.repeat(np.arange(len(rows)), lens)
        for t in tags:
            has = np.zeros(len(rows), dtype=bool)
            has[owner[flat == int(t)]] = True
            ok &= has
        return ok


def load_queries() -> tuple[np.ndarray, sp.csr_matrix]:
    q = read_u8bin(YFCC / "query.public.100K.u8bin", mmap=False)
    m = read_spmat(YFCC / "query.metadata.public.100K.spmat")
    m.sort_indices()
    return q, m


def query_tags(qmeta: sp.csr_matrix, i: int) -> np.ndarray:
    return qmeta.indices[qmeta.indptr[i] : qmeta.indptr[i + 1]]
