# Report

Run on 1 December 2026. The plan, the nine predictions and two dated amendments are in
[PLAN.md](PLAN.md). Every number below comes from [results/summary.json](results/summary.json)
or [results/by_method_and_bin.csv](results/by_method_and_bin.csv).

## Summary

On 10 million CLIP image embeddings with real tag filters:

1. **"Fetch 100, then filter" loses most of the answers as soon as the filter is rarer
   than 1%.** For filters passing 0.1% to 1% of the data, recall@10 is 0.24 (95%
   interval 0.20 to 0.29), 89% of queries return fewer than 10 results and 39% return
   none. LanceDB gives the same figures as FAISS for this pattern.
2. **Fetching more candidates is a poor fix.** With 10,000 candidates recall is 0.85 for
   0.1% to 1% filters and 0.40 to 0.61 for rarer ones, at about three times the
   latency.
3. **Filtering during the search is better and still not enough for rare filters.** With
   64 probes recall is 0.94 for filters of 1% or more, 0.85 for 0.1% to 1%, and 0.48 to
   0.67 below that. With 256 probes it reaches 0.97 at 0.1% to 1% and only 0.66 for the
   rarest. The matching rows are in lists that are never probed. LanceDB with the filter
   applied before the search behaves the same way (0.95 at 0.1% to 1%, 0.66 for rare
   filters).
4. **For rare filters, scanning the matching rows is exact and fast**: 0.1 to 2 ms at
   the median when the filter passes under 0.1% of 10 million rows. It is slow for
   common filters: 13 ms at 0.1% to 1%, 270 ms at 1% or more.
5. **A two-way router is close but leaves a gap.** Scanning below about 148,000 matching
   rows and filtering during the search above it gave recall 1.00 in four bins and 0.946
   in the fifth, with a worst 95th-percentile latency of 52 ms. The gap is the middle:
   filters passing roughly 0.1% to 2%, where the scan is getting slow and 64 probes are
   not yet accurate.
6. **A graph index with a filter failed quietly.** FAISS HNSW with an ID selector at 1
   million vectors did not slow down for rare filters; it returned too little. Recall
   was 0.11 for the rarest filters at the larger search depth.

Of nine predictions, two were supported, two were mixed, four were not supported and
one could not be tested as written.

## Setup

- **Data.** YFCC-10M from the NeurIPS 2023 Big-ANN filtered-search track: 10 million
  CLIP embeddings (192 dimensions, 8-bit), each with a bag of tags, and 100,000 public
  queries with one or two required tags. Two sizes were indexed: the first 1 million
  vectors, and all 10 million.
- **Queries.** 200 per selectivity bin, five bins, 1,000 per size, sampled with a fixed
  seed. Selectivity is the share of indexed vectors carrying all the query's tags.
- **Ground truth.** Brute force over the matching rows. At 10 million it was compared
  with the track's published ground truth: mean overlap 0.997, identical sets for 974
  of 1,000 queries. Recall is counted by distance, so ties at the cut-off do not count
  against a method.
- **Machine.** A laptop: Intel Core i7-10610U, 4 cores and 8 threads, 30 GB of memory,
  no GPU. Other desktop applications were open.
- **FAISS 1.16.** IVF with the original bytes stored (no quantization loss): 4,096 lists
  at 1 million, 16,384 at 10 million. HNSW (M=32, efConstruction=200) at 1 million only.
  Queries on one thread.
- **LanceDB 0.42.** IVF-PQ (48 sub-vectors; 1,000 and 3,162 partitions), 64 probes,
  refine factor 10, tags in a list column with a label-list index. LanceDB runs queries
  on its own thread pool, so its latencies are not compared head-to-head with FAISS.

## Results at 10 million vectors

Recall@10, FAISS IVF. "After" filters the candidates the search returns (64 probes);
"during" scores only matching rows.

| Filter passes | After, fetch 100 | After, fetch 1,000 | After, fetch 10,000 | During, 64 probes | During, 256 probes | Scan |
|---|---|---|---|---|---|---|
| under 0.001% | 0.17 | 0.31 | 0.48 | 0.53 | 0.66 | 1.00 |
| 0.001% to 0.01% | 0.15 | 0.26 | 0.40 | 0.48 | 0.67 | 1.00 |
| 0.01% to 0.1% | 0.22 | 0.38 | 0.61 | 0.67 | 0.87 | 1.00 |
| 0.1% to 1% | 0.24 | 0.62 | 0.85 | 0.85 | 0.97 | 1.00 |
| 1% or more | 0.68 | 0.94 | 0.94 | 0.94 | 0.99 | 1.00 |

Share of queries returning fewer results than exist (up to 10):

| Filter passes | After, fetch 100 | After, fetch 10,000 | During, 64 probes | During, 256 probes |
|---|---|---|---|---|
| under 0.001% | 94% | 65% | 54% | 45% |
| 0.001% to 0.01% | 93% | 72% | 57% | 35% |
| 0.01% to 0.1% | 88% | 46% | 18% | 1% |
| 0.1% to 1% | 89% | 4% | 0% | 0% |
| 1% or more | 55% | 0% | 0% | 0% |

Median latency per query in milliseconds, one thread (95th percentile in brackets):

| Filter passes | After, fetch 100 | After, fetch 10,000 | During, 64 probes | During, 256 probes | Scan |
|---|---|---|---|---|---|
| under 0.001% | 1.9 (2.6) | 6.7 (8.6) | 1.2 (1.8) | 1.7 (2.2) | 0.13 (0.45) |
| 0.001% to 0.01% | 1.9 (2.5) | 7.1 (12.6) | 1.2 (1.9) | 1.8 (2.7) | 0.29 (1.1) |
| 0.01% to 0.1% | 2.2 (2.9) | 7.0 (9.3) | 2.1 (4.5) | 3.6 (7.8) | 2.3 (5.6) |
| 0.1% to 1% | 2.7 (3.9) | 6.7 (7.9) | 2.0 (5.5) | 4.0 (8.3) | 12.7 (38.6) |
| 1% or more | 2.7 (4.0) | 6.5 (8.5) | 4.8 (9.1) | 6.7 (12.3) | 267 (906) |

![Recall by filter selectivity](docs/img/recall.png)

LanceDB at 10 million, recall@10 (median latency in ms on its own thread pool):

| Filter passes | After, limit 100 | After, limit 1,000 | Before (prefilter) |
|---|---|---|---|
| under 0.001% | 0.18 (29) | 0.32 (198) | 0.67 (6.5) |
| 0.001% to 0.01% | 0.15 (27) | 0.27 (204) | 0.66 (6.6) |
| 0.01% to 0.1% | 0.22 (30) | 0.40 (210) | 0.85 (8.1) |
| 0.1% to 1% | 0.25 (30) | 0.64 (210) | 0.95 (9.7) |
| 1% or more | 0.68 (30) | 0.97 (212) | 0.97 (16.2) |

In LanceDB, applying the filter before the search was both more accurate and faster
than applying it after, at every selectivity.

## Build cost

| Index | Vectors | Build time | Size on disk |
|---|---|---|---|
| FAISS IVF, 4,096 lists | 1 million | 69 s | 0.20 GB |
| FAISS HNSW, M=32 | 1 million | 380 s | 0.46 GB |
| FAISS IVF, 16,384 lists | 10 million | 28 min | 2.0 GB |
| LanceDB table + tag index + IVF-PQ, 1,000 partitions | 1 million | 73 s | 0.87 GB |
| LanceDB table + tag index + IVF-PQ, 3,162 partitions | 10 million | 11 min | 8.8 GB |

The LanceDB size includes the full 32-bit vectors (7.7 GB at 10 million); FAISS stored
the original bytes. The FAISS build time at 10 million is mostly clustering 16,384
lists on a laptop CPU.

## The router

Rule: scan the matching rows if at most T rows match, otherwise filter during the
search with 64 probes. T was chosen on half the queries of each bin and scored on the
other half.

| Size | T (rows) | Lowest bin recall | Worst bin p95 latency |
|---|---|---|---|
| 1 million | 11,242 | 0.959 | 2.9 ms |
| 10 million | 147,738 | 0.946 | 52 ms |

At 10 million the router scans for every filter under about 1.5% and so inherits the
scan's cost there (median 14 ms, p95 39 ms at 0.1% to 1%), and it hands the common
filters to a search whose recall is 0.94. To close the gap one would raise the probes
for mid-selectivity filters or use a faster scan; neither was tested.

## Predictions

| # | Prediction | Result | Verdict |
|---|---|---|---|
| 1 | After-filter, fetch 100, 10 million: recall below 0.5 under 1%, below 0.1 under 0.1% | Below 0.5 in all four bins (0.15 to 0.24); not below 0.1 in any (0.15 to 0.22) | Mixed |
| 2 | More than half of 0.1% to 1% queries are short answers | 89% | Supported |
| 3 | Candidates needed for recall 0.9 is within 3x of 10 / selectivity | Not reached with 10,000 candidates in any bin under 1%; in the top bin it lies between 100 and 1,000 against a predicted 75 to 670 | Not testable as written |
| 4 | After-filter recall differs by under 0.1 between sizes | Higher at 10 million by up to 0.16 (fetch 100) and 0.32 (fetch 10,000) in rare bins | Not supported |
| 5 | During, 64 probes: 0.9 or more in the two most common bins, under 0.8 in the rarest | 0.94 and 0.85; 0.53 in the rarest | Mixed |
| 6 | Scan and during-search cross over between 0.1% and 1% at 10 million | They are level at 0.01% to 0.1% (2.3 against 2.1 ms); the scan is six times slower at 0.1% to 1% | Not supported |
| 7 | HNSW with a selector: latency at least 5x higher for the rarest filters | Latency was lower for rare filters (0.96 against 1.29 ms); recall fell to 0.11 instead | Not supported |
| 8 | LanceDB: filter before is at least as accurate as after in every bin; over half of queries under 1% are short with the filter after | True in every bin at both sizes; 91% short at 10 million, 97% at 1 million | Supported |
| 9 | Router: recall 0.95 or more in every bin, p95 under 50 ms, 10 million | 0.946 and 52 ms | Not supported, narrowly |

What I got wrong, in substance:

- I expected rare filters to be nearly hopeless for filtering after the search (recall
  under 0.1). They were bad but not that bad, because in this data a query's tags are
  correlated with its vector: photos with the tag are over-represented near the query.
- I expected recall to depend on selectivity alone. It was higher at 10 million than at
  1 million for the same selectivity. One reading, made after the fact: at 1 million a
  filter in the rarest bin matches about 6 rows, so every one of them must be found
  wherever it lies, while at 10 million the same selectivity gives about 90 rows and
  the nearest 10 of them are closer to the query. I did not test this.
- I expected a graph index with a filter to get slow. It got wrong instead, which is
  worse, because latency dashboards would not show it.
- Prediction 3 missed a structural limit: filtering after an IVF search can never beat
  filtering during the search at the same number of probes, because both see the same
  lists. At 10,000 candidates the two are nearly equal.

## Limits

- One dataset. Its filters are tags, about 200,000 of them, each query using one or
  two. A system with a few low-cardinality fields (weather, time of day) could
  partition its index by them, which this study did not test.
- Ten million vectors on one laptop. Nothing here measures a ten-billion-vector system,
  a distributed index, or disk-based serving. What the study shows is how the failure
  depends on selectivity, and that it did not go away over one order of magnitude.
- The exact scan is written in NumPy and gathers rows from a memory-mapped file. A
  compiled scan over contiguous storage would be faster, which would move the router's
  threshold up and probably close the gap in prediction 9.
- Index settings were fixed in advance, not tuned. More lists, more probes or a
  different graph implementation would shift the numbers. The FAISS HNSW result is for
  FAISS's selector support, not for filtered graph search in general: indexes built for
  filtering (for example ACORN or filtered DiskANN) were not tested.
- Timing. Latencies come from a final pass on a rested machine. Against the pass before
  it, the median of a cell moved by a factor of 1.05 at 1 million and 1.11 at 10
  million at the median, and by up to 1.8 in the worst cell (the largest scans). An
  earlier pass that ran straight after the index builds was up to 4.6 times slower and
  is not used; it is kept in `results/before_filter_speedup/`.
- My own filter code was slow in the first pass (intersecting a rare tag with a common
  one walked the common tag's whole list). It was fixed after seeing results, which the
  second amendment in the plan records. Recall figures were unaffected.
- 200 queries per bin. Intervals on recall are about 0.03 to 0.05 either side.
