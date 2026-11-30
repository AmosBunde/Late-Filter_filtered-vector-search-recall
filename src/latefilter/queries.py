"""Query sampling by selectivity bin, and exact ground truth."""
from __future__ import annotations

import json

import numpy as np

from .data import DATA, Corpus, load_queries, query_tags
from .exact import scan

SEED = 20261201
BIN_EDGES = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1.0000001]
BIN_LABELS = ["1e-6 to 1e-5", "1e-5 to 1e-4", "1e-4 to 1e-3", "1e-3 to 1e-2", "1e-2 to 1"]
PER_BIN = 200


def match_counts(corpus: Corpus, qmeta) -> np.ndarray:
    counts = np.zeros(qmeta.shape[0], dtype=np.int64)
    for i in range(qmeta.shape[0]):
        counts[i] = len(corpus.matching_rows(query_tags(qmeta, i)))
    return counts


def sample(corpus: Corpus) -> dict:
    """Pick the queries for this corpus size and compute their exact answers.
    Cached in data/queries_n{n}.json so every method sees the same queries."""
    path = DATA / f"queries_n{corpus.n}.json"
    if path.exists():
        return json.loads(path.read_text())
    qvec, qmeta = load_queries()
    counts = match_counts(corpus, qmeta)
    sel = counts / corpus.n
    rng = np.random.default_rng(SEED)
    chosen, population = [], {}
    for b, label in enumerate(BIN_LABELS):
        pool = np.flatnonzero((counts > 0) & (sel >= BIN_EDGES[b]) & (sel < BIN_EDGES[b + 1]))
        population[label] = int(len(pool))
        take = pool if len(pool) <= PER_BIN else np.sort(rng.choice(pool, size=PER_BIN, replace=False))
        for i in take:
            tags = query_tags(qmeta, int(i))
            rows = corpus.matching_rows(tags)
            ids, dist = scan(corpus.vectors, rows, qvec[int(i)], k=10)
            chosen.append(
                {
                    "query": int(i),
                    "bin": label,
                    "tags": [int(t) for t in tags],
                    "matches": int(len(rows)),
                    "selectivity": float(len(rows) / corpus.n),
                    "true_ids": [int(v) for v in ids],
                    "true_dist": [float(v) for v in dist],
                }
            )
    out = {
        "n": corpus.n,
        "public_queries": int(qmeta.shape[0]),
        "queries_with_no_match": int(np.sum(counts == 0)),
        "queries_below_first_bin": int(np.sum((counts > 0) & (sel < BIN_EDGES[0]))),
        "population_per_bin": population,
        "queries": chosen,
    }
    path.write_text(json.dumps(out))
    return out
