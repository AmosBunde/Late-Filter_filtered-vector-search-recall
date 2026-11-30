"""FAISS indexes and the three ways of combining them with a filter."""
from __future__ import annotations

import time
from pathlib import Path

import faiss
import numpy as np

from .data import DATA, Corpus
from .exact import scan

ADD_CHUNK = 200_000


def _to_f32(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32)


def ivf_path(n: int, nlist: int) -> Path:
    return DATA / "index" / f"ivf_n{n}_l{nlist}.faiss"


def hnsw_path(n: int, m: int) -> Path:
    return DATA / "index" / f"hnsw_n{n}_m{m}.faiss"


def build_ivf(corpus: Corpus, nlist: int, seed: int = 20261201) -> tuple[faiss.Index, float]:
    """IVF with the original bytes stored directly (no quantization loss)."""
    path = ivf_path(corpus.n, nlist)
    if path.exists():
        return faiss.read_index(str(path)), float("nan")
    t0 = time.perf_counter()
    quantizer = faiss.IndexFlatL2(corpus.d)
    index = faiss.IndexIVFScalarQuantizer(
        quantizer, corpus.d, nlist, faiss.ScalarQuantizer.QT_8bit_direct, faiss.METRIC_L2,
        False,  # store the vectors themselves, not residuals to the list centre: the
        # direct 8-bit code can only hold the original byte values
    )
    rng = np.random.default_rng(seed)
    ntrain = min(corpus.n, max(50 * nlist, 200_000))
    sample = np.sort(rng.choice(corpus.n, size=ntrain, replace=False))
    index.train(_to_f32(corpus.vectors[sample]))
    for s in range(0, corpus.n, ADD_CHUNK):
        index.add(_to_f32(corpus.vectors[s : s + ADD_CHUNK]))
    seconds = time.perf_counter() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))
    return index, seconds


def build_hnsw(corpus: Corpus, m: int = 32, ef_construction: int = 200) -> tuple[faiss.Index, float]:
    path = hnsw_path(corpus.n, m)
    if path.exists():
        return faiss.read_index(str(path)), float("nan")
    t0 = time.perf_counter()
    index = faiss.IndexHNSWSQ(corpus.d, faiss.ScalarQuantizer.QT_8bit_direct, m)
    index.hnsw.efConstruction = ef_construction
    index.train(_to_f32(corpus.vectors[:1000]))
    for s in range(0, corpus.n, ADD_CHUNK):
        index.add(_to_f32(corpus.vectors[s : s + ADD_CHUNK]))
    seconds = time.perf_counter() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))
    return index, seconds


def _clean(ids: np.ndarray, dist: np.ndarray):
    keep = ids >= 0
    return ids[keep], dist[keep]


def bitmap_selector(n: int, rows: np.ndarray):
    """An ID selector over row ids 0..n-1. The bitmap must outlive the selector."""
    if len(rows) * 64 < n:
        # Few rows: set their bits directly instead of touching every row.
        bits = np.zeros((n + 7) // 8, dtype=np.uint8)
        np.bitwise_or.at(bits, rows >> 3, (1 << (rows & 7)).astype(np.uint8))
    else:
        mask = np.zeros(n, dtype=bool)
        mask[rows] = True
        bits = np.packbits(mask, bitorder="little")
    return faiss.IDSelectorBitmap(n, faiss.swig_ptr(bits)), bits


# Each method takes (corpus, index, query vector, tags) and returns (ids, squared distances)
# of at most k matching rows. Everything the method needs at query time is inside the call,
# so that the timing covers it.


def ivf_filter_after(corpus, index, q, tags, kprime: int, nprobe: int, k: int = 10):
    params = faiss.SearchParametersIVF(nprobe=nprobe)
    dist, ids = index.search(_to_f32(q[None]), kprime, params=params)
    ids, dist = _clean(ids[0], dist[0])
    ok = corpus.rows_have_tags(ids, tags)
    return ids[ok][:k], dist[ok][:k]


def ivf_filter_during(corpus, index, q, tags, nprobe: int, k: int = 10):
    rows = corpus.matching_rows(tags)
    if len(rows) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    sel, _bits = bitmap_selector(corpus.n, rows)
    params = faiss.SearchParametersIVF(nprobe=nprobe, sel=sel)
    dist, ids = index.search(_to_f32(q[None]), k, params=params)
    return _clean(ids[0], dist[0])


def scan_matching(corpus, index, q, tags, k: int = 10):
    return scan(corpus.vectors, corpus.matching_rows(tags), q, k)


def hnsw_filter_after(corpus, index, q, tags, kprime: int, ef: int, k: int = 10):
    params = faiss.SearchParametersHNSW(efSearch=max(ef, kprime))
    dist, ids = index.search(_to_f32(q[None]), kprime, params=params)
    ids, dist = _clean(ids[0], dist[0])
    ok = corpus.rows_have_tags(ids, tags)
    return ids[ok][:k], dist[ok][:k]


def hnsw_filter_during(corpus, index, q, tags, ef: int, k: int = 10):
    rows = corpus.matching_rows(tags)
    if len(rows) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    sel, _bits = bitmap_selector(corpus.n, rows)
    params = faiss.SearchParametersHNSW(efSearch=ef, sel=sel)
    dist, ids = index.search(_to_f32(q[None]), k, params=params)
    return _clean(ids[0], dist[0])
