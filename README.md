# Late Filter: recall and cost of filtered vector search

**When a metadata filter is applied after a vector search, how much recall is lost as
the filter gets rarer, and what does each fix cost?**

A researcher searches a large index for "pedestrians crossing at night in heavy rain".
The system fetches the 100 nearest neighbours and then keeps those tagged rain and
night. If that filter passes 0.5% of the data, most of the 100 are thrown away and the
query returns a handful of results or none, although good matches exist. This study
measures that failure on real image embeddings with real metadata, using FAISS and
LanceDB, and measures three fixes.

- Plan and nine predictions, committed before the data was downloaded: [PLAN.md](PLAN.md)
- Full write-up: [REPORT.md](REPORT.md)
- Numbers as data: [results/summary.json](results/summary.json),
  [results/by_method_and_bin.csv](results/by_method_and_bin.csv)

## What was found

On 10 million CLIP embeddings (YFCC-10M, the NeurIPS 2023 Big-ANN filtered-search
dataset), recall@10 by how much of the data passes the filter:

| Filter passes | Fetch 100, then filter | Fetch 10,000, then filter | Filter during search, 64 probes | Filter during search, 256 probes | Scan matching rows |
|---|---|---|---|---|---|
| under 0.001% | 0.17 | 0.48 | 0.53 | 0.66 | 1.00 |
| 0.001% to 0.01% | 0.15 | 0.40 | 0.48 | 0.67 | 1.00 |
| 0.01% to 0.1% | 0.22 | 0.61 | 0.67 | 0.87 | 1.00 |
| 0.1% to 1% | 0.24 | 0.85 | 0.85 | 0.97 | 1.00 |
| 1% or more | 0.68 | 0.94 | 0.94 | 0.99 | 1.00 |

![Recall by filter selectivity at 1 million and 10 million vectors](docs/img/recall.png)

- **Filtering after the search fails below 1%.** At 0.1% to 1%, 89% of queries return
  fewer than 10 results and 39% return nothing.
- **Fetching more is a weak fix**, and it can never beat filtering during the search
  with the same probes.
- **Filtering during the search is not enough for rare filters.** The matching rows sit
  in lists that are never probed. LanceDB's prefilter shows the same pattern.
- **Scanning only the matching rows is exact**, and takes 0.1 to 2.3 ms when the filter
  passes under 0.1% of 10 million rows, but 270 ms when it passes 1% or more.
- **A router between the two** reached recall 0.946 or better in every bin with a worst
  95th-percentile latency of 52 ms, narrowly missing the target I had set (0.95 and
  50 ms). The gap is in filters passing about 1% to 5%.
- **FAISS HNSW with a filter lost recall without slowing down** (0.11 for the rarest
  filters at 1 million vectors, where IVF with 256 probes got 0.31).

Of nine predictions, two were supported, two were mixed and five were not supported.
The report says which and why.

## Limits

Ten million vectors on one laptop, one dataset, fixed index settings, 200 queries per
selectivity bin. It does not measure a ten-billion-vector or distributed system, a
partitioned index, or indexes built for filtering such as ACORN or filtered DiskANN.
Latencies are the weakest part: they moved by about 5% to 11% between two timing
passes and by 1.8 times in the worst cell, so treat them as good to a factor of two.
Recall figures were identical across passes. See [REPORT.md](REPORT.md#limits).

## Run it

Needs Python 3.11 or later, [uv](https://docs.astral.sh/uv/), about 15 GB of disk and
8 GB of free memory. The full run takes about two hours on a 4-core laptop.

```bash
uv sync --extra dev
uv run pytest
uv run late-filter download                              # 2.9 GB from the Big-ANN servers
uv run late-filter faiss --n 1000000 --hnsw
uv run late-filter lance --n 1000000 --partitions 1000
uv run late-filter faiss --n 10000000
uv run late-filter lance --n 10000000 --partitions 3162
uv run late-filter analyze                               # tables, summary.json, figures
```

Run the timing steps one at a time on an otherwise quiet machine, and let it cool
after an index build before timing queries.

## Layout

```
src/latefilter/data.py           readers, tag inverted lists, filter evaluation
src/latefilter/exact.py          exact filtered search and recall
src/latefilter/faiss_methods.py  IVF and HNSW indexes; filter after, during, scan
src/latefilter/lance_methods.py  LanceDB table, indexes, filter after and before
src/latefilter/queries.py        query sampling by selectivity, ground truth
src/latefilter/run.py            timing loop
src/latefilter/analyze.py        summaries, router, prediction checks, figures
results/                         per-query results, summaries, earlier timing passes
```

## Data

YFCC-10M is distributed by the Big-ANN benchmarks project
(https://big-ann-benchmarks.com/neurips23.html). It is downloaded by the command above
and is not included in this repository.
