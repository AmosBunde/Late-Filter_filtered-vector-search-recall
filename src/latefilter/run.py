"""Run every method over the sampled queries and record recall and latency per query."""
from __future__ import annotations

import json
import time
from functools import partial

import faiss
import numpy as np

from . import faiss_methods as fm
from .data import DATA, Corpus, load_queries
from .exact import recall
from .queries import sample

RESULTS = DATA.parent / "results"
NLIST = {1_000_000: 4096, 10_000_000: 16384}
KPRIMES = [10, 100, 1000, 10000]
PROBES = [16, 64, 256]
POST_NPROBE = 64


def faiss_methods(n: int, with_hnsw: bool) -> dict:
    m = {}
    for kp in KPRIMES:
        m[f"ivf_after_k{kp}"] = ("ivf", partial(fm.ivf_filter_after, kprime=kp, nprobe=POST_NPROBE))
    for p in PROBES:
        m[f"ivf_during_p{p}"] = ("ivf", partial(fm.ivf_filter_during, nprobe=p))
    m["scan"] = (None, fm.scan_matching)
    if with_hnsw:
        for kp in KPRIMES:
            m[f"hnsw_after_k{kp}"] = ("hnsw", partial(fm.hnsw_filter_after, kprime=kp, ef=256))
        for ef in (64, 256):
            m[f"hnsw_during_ef{ef}"] = ("hnsw", partial(fm.hnsw_filter_during, ef=ef))
    return m


def time_method(fn, corpus, index, qvec, queries) -> list[dict]:
    rows = []
    for warm in (True, False):
        for q in queries:
            v = qvec[q["query"]]
            t0 = time.perf_counter()
            ids, dist = fn(corpus, index, v, q["tags"])
            ms = (time.perf_counter() - t0) * 1000
            if warm:
                continue
            truth = np.asarray(q["true_dist"], dtype=np.float32)
            rows.append(
                {
                    "query": q["query"],
                    "bin": q["bin"],
                    "selectivity": q["selectivity"],
                    "matches": q["matches"],
                    "returned": int(len(ids)),
                    "short": bool(len(ids) < min(10, q["matches"])),
                    "recall": recall(dist, truth),
                    "ms": ms,
                }
            )
    return rows


def run_faiss(n: int, with_hnsw: bool, only: list[str] | None = None) -> None:
    faiss.omp_set_num_threads(8)  # building uses all threads; queries use one (set below)
    corpus = Corpus(n)
    qs = sample(corpus)
    qvec, _ = load_queries()
    out_path = RESULTS / f"faiss_n{n}.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {"n": n, "build": {}, "methods": {}}
    indexes = {}
    NLIST.setdefault(n, int(4 * n**0.5))
    ivf, secs = fm.build_ivf(corpus, NLIST[n])
    indexes["ivf"] = ivf
    if secs == secs:
        out["build"]["ivf"] = {"seconds": secs, "nlist": NLIST[n], "bytes": fm.ivf_path(n, NLIST[n]).stat().st_size}
    if with_hnsw:
        hnsw, secs = fm.build_hnsw(corpus)
        indexes["hnsw"] = hnsw
        if secs == secs:
            out["build"]["hnsw"] = {"seconds": secs, "m": 32, "ef_construction": 200, "bytes": fm.hnsw_path(n, 32).stat().st_size}
    faiss.omp_set_num_threads(1)
    for name, (which, fn) in faiss_methods(n, with_hnsw).items():
        if only and name not in only:
            continue
        if name in out["methods"] and not only:
            continue
        t0 = time.perf_counter()
        out["methods"][name] = time_method(fn, corpus, indexes.get(which), qvec, qs["queries"])
        print(f"{name}: {time.perf_counter() - t0:.0f}s", flush=True)
        RESULTS.mkdir(exist_ok=True)
        out_path.write_text(json.dumps(out))
