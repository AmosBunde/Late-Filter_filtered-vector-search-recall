"""LanceDB: IVF-PQ index with the tag filter applied after or before the vector search."""
from __future__ import annotations

import json
import time

import lancedb
import numpy as np
import pyarrow as pa

from .data import DATA, Corpus, load_queries
from .exact import recall, sqdist
from .queries import sample
from .run import RESULTS

BATCH = 100_000
NPROBES = 64
REFINE = 10


def table_name(n: int) -> str:
    return f"yfcc_n{n}"


def _batches(corpus: Corpus):
    r = corpus.tags_by_row
    vec_type = pa.list_(pa.float32(), corpus.d)
    for s in range(0, corpus.n, BATCH):
        e = min(s + BATCH, corpus.n)
        v = np.ascontiguousarray(corpus.vectors[s:e], dtype=np.float32)
        vectors = pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1)), corpus.d)
        offsets = (r.indptr[s : e + 1] - r.indptr[s]).astype(np.int32)
        values = r.indices[r.indptr[s] : r.indptr[e]].astype(np.int32)
        tags = pa.ListArray.from_arrays(pa.array(offsets), pa.array(values))
        yield pa.record_batch(
            [pa.array(np.arange(s, e, dtype=np.int64)), vectors.cast(vec_type), tags],
            names=["id", "vector", "tags"],
        )


def build(corpus: Corpus, partitions: int) -> dict:
    """Create the table and its indexes. Returns timings; skips what already exists."""
    db = lancedb.connect(str(DATA / "lancedb"))
    info = {}
    name = table_name(corpus.n)
    if name not in db.table_names():
        schema = pa.schema(
            [("id", pa.int64()), ("vector", pa.list_(pa.float32(), corpus.d)), ("tags", pa.list_(pa.int32()))]
        )
        t0 = time.perf_counter()
        tbl = db.create_table(name, data=pa.RecordBatchReader.from_batches(schema, _batches(corpus)), schema=schema)
        info["write_seconds"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        tbl.create_scalar_index("tags", index_type="LABEL_LIST")
        info["tag_index_seconds"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        tbl.create_index(
            metric="l2", vector_column_name="vector", index_type="IVF_PQ",
            num_partitions=partitions, num_sub_vectors=48,
        )
        info["vector_index_seconds"] = time.perf_counter() - t0
        info["partitions"] = partitions
        info["sub_vectors"] = 48
        root = DATA / "lancedb" / f"{name}.lance"
        info["bytes"] = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    return info


def where_clause(tags) -> str:
    return "array_has_all(tags, [" + ", ".join(str(int(t)) for t in tags) + "])"


def search(tbl, q, tags, prefilter: bool, k: int = 10, fetch: int = 10):
    """`fetch` is how many neighbours the vector search returns. When the filter is
    applied after the search, LanceDB filters those `fetch` rows, so fetch=100 is the
    'top 100, then filter' pattern; the first k survivors are kept."""
    res = (
        tbl.search(np.asarray(q, dtype=np.float32), vector_column_name="vector")
        .distance_type("l2")
        .where(where_clause(tags), prefilter=prefilter)
        .nprobes(NPROBES)
        .refine_factor(REFINE)
        .limit(fetch)
        .select(["id", "_distance"])
        .to_arrow()
    )
    return np.asarray(res["id"].to_numpy(), dtype=np.int64)[:k]


def run_lance(n: int, partitions: int) -> None:
    corpus = Corpus(n)
    qs = sample(corpus)
    qvec, _ = load_queries()
    out_path = RESULTS / f"lance_n{n}.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {"n": n, "build": {}, "methods": {}}
    info = build(corpus, partitions)
    if info:
        out["build"] = info
    tbl = lancedb.connect(str(DATA / "lancedb")).open_table(table_name(n))
    for name, pre, fetch in (
        ("lance_after_k10", False, 10),
        ("lance_after_k100", False, 100),
        ("lance_after_k1000", False, 1000),
        ("lance_before", True, 10),
    ):
        if name in out["methods"]:
            continue
        rows = []
        t_all = time.perf_counter()
        for warm in (True, False):
            for q in qs["queries"]:
                v = qvec[q["query"]]
                t0 = time.perf_counter()
                ids = search(tbl, v, q["tags"], pre, fetch=fetch)
                ms = (time.perf_counter() - t0) * 1000
                if warm:
                    continue
                # Distances are recomputed exactly from the stored bytes, so recall is
                # judged on the same scale as every other method.
                dist = np.sort(sqdist(corpus.vectors[np.sort(ids)], v)) if len(ids) else np.empty(0, np.float32)
                rows.append(
                    {
                        "query": q["query"], "bin": q["bin"], "selectivity": q["selectivity"],
                        "matches": q["matches"], "returned": int(len(ids)),
                        "short": bool(len(ids) < min(10, q["matches"])),
                        "recall": recall(dist, np.asarray(q["true_dist"], dtype=np.float32)),
                        "ms": ms,
                    }
                )
        out["methods"][name] = rows
        print(f"{name}: {time.perf_counter() - t_all:.0f}s", flush=True)
        RESULTS.mkdir(exist_ok=True)
        out_path.write_text(json.dumps(out))
