# Plan

Written and committed on 1 December 2026, before the dataset was downloaded and before
any index was built. This file is not edited after a result is in. Changes are added at
the bottom as dated amendments.

## Question

A common way to combine vector search with a metadata filter is to search first and
filter afterwards: fetch the 100 nearest neighbours, then drop those that fail the
filter. When the filter matches a small share of the data, most of the 100 are dropped
and the query returns a handful of results or none, although good matches exist.

**How much recall does filtering after the search lose as the filter gets rarer, and
what does each fix cost in latency, memory and build time?** The fixes compared are:
fetching more candidates before filtering, filtering during the search, and scanning
only the matching rows.

## Data

YFCC-10M, the dataset of the NeurIPS 2023 Big-ANN filtered-search track: 10 million
CLIP embeddings of Flickr photos (192 dimensions, unsigned 8-bit, Euclidean distance),
each with a bag of tags drawn from the photo's description, camera model, year and
country, and 100,000 public queries, each a vector plus one or two tags that a result
must carry. The data is real, so filters are correlated with the vectors, which is the
case that matters in practice and the one synthetic data gets wrong.

Two sizes: the first 1 million vectors, and all 10 million.

## Definitions fixed in advance

- **Selectivity** of a query: the share of the indexed vectors that carry all of the
  query's tags, computed at the size being tested.
- **Bins**: selectivity in [1e-6, 1e-5), [1e-5, 1e-4), [1e-4, 1e-3), [1e-3, 1e-2),
  [1e-2, 1]. At each size, 200 queries are sampled per bin with seed 20261201 from the
  public queries that have at least one match; a bin with fewer than 200 uses all it has.
- **Ground truth**: exact nearest neighbours among matching rows, computed by brute
  force. At 10 million it is checked against the track's published ground truth.
- **Recall@10**: of the true 10 nearest matching rows (or all of them, if fewer than 10
  match), the share returned. Reported as the mean over a bin's queries.
- **Short answer**: a query that returns fewer than min(10, number of matching rows).
- **Latency**: one query at a time, one thread, after one warm-up pass; median and 95th
  percentile over a bin's queries. Timing runs happen with no other heavy job running.
- **Intervals**: bootstrap over queries within a bin, 2,000 draws.

## Methods compared

FAISS:
1. **Filter after search.** IVF index (4,096 lists at 1 million; 16,384 at 10 million;
   vectors stored as the original 8-bit values, so no quantization loss), fetch
   k' in {10, 100, 1,000, 10,000} candidates, then filter and keep 10.
2. **Filter during search.** The same IVF index with an ID selector, so only matching
   rows are scored. Probes in {16, 64, 256}.
3. **Scan matching rows.** Look up the matching row ids from an inverted list of tags
   and compute exact distances to those rows only. Recall is 1 by construction; the
   question is latency.
4. **Graph index** (HNSW, M=32), 1 million only: filter after search, and filter during
   search with an ID selector.

LanceDB:
5. IVF-PQ index with tags in a list column and a label-list scalar index; search with
   the filter applied **after** the vector search and **before** it (`prefilter`), with
   refinement on full vectors. Attempted at both sizes; if the 10 million build takes
   more than 2 hours it is reported as not completed.

6. **A router**, defined before seeing results: scan matching rows when the filter
   matches fewer than a threshold number of rows, otherwise filter during search. The
   threshold is chosen on half the queries of each bin and evaluated on the other half.

Not tested: one index per metadata value (partitioning). With about 200,000 distinct
tags it does not apply to this dataset as it would to a small set of fields such as
weather and time of day.

## What I knew before writing this

- The standard argument: if matches were spread evenly, fetching k' candidates yields
  about k' times the selectivity survivors, so k'=100 at 0.5% gives 0.5 results.
- The Big-ANN 2023 filter track exists and its winners combined tag inverted lists with
  brute-force scans for rare filters. I have not read their numbers closely.
- I have not run FAISS or LanceDB at this size before. I have no measurements.

## Predictions

1. Filter after search with k'=100 at 10 million: mean recall@10 is below 0.5 in every
   bin with selectivity under 1e-2, and below 0.1 in every bin under 1e-3.
2. In the [1e-3, 1e-2) bin at 10 million, more than half the queries are short answers
   with k'=100.
3. The k' needed to reach recall 0.9 by filtering after search is within a factor of 3
   of 10 divided by the selectivity (because filters correlate with vectors, I expect
   the lower side of that range).
4. Recall of filtering after search at a given selectivity bin and k' differs by less
   than 0.1 between 1 million and 10 million: it depends on selectivity, not size.
5. Filter during search with 64 probes reaches recall 0.9 or more in the two most
   common bins, and falls below 0.8 in the rarest bin, because rare matches sit in
   lists that are not probed.
6. Scanning matching rows is faster at the median than filtering during search (64
   probes) below some selectivity, and slower above it. At 10 million the crossover is
   between 1e-3 and 1e-2.
7. HNSW with an ID selector at 1 million: median latency in the rarest bin is at least
   5 times that in the most common bin.
8. LanceDB: with the filter applied before the search, recall is at least as high as
   with the filter applied after, in every bin; with the filter applied after, more
   than half the queries with selectivity under 1e-2 are short answers.
9. The router reaches recall 0.95 or more in every bin at 10 million with a 95th
   percentile latency under 50 ms on this laptop.

## Limits known in advance

One dataset, one laptop (4 cores, 8 threads, no GPU), single-thread query timing. Ten
million vectors is three orders of magnitude below a ten-billion-vector system; the
study measures how the effects depend on selectivity and how they change over one
order of magnitude of size, and does not claim what happens at ten billion.

## Amendments

**1 December 2026, after a smoke test on the first 100,000 vectors and before any run
at 1 million or 10 million.** The smoke test was run to check that the code works; I
saw its numbers, so what follows is not blind to them.

- LanceDB, filter after search: LanceDB filters the rows the vector search returns, so
  the number fetched is the search limit. I had not specified it. It is now run with
  limits of 10, 100 and 1,000 (keeping the first 10 survivors), to line up with the
  FAISS k' values. Prediction 8's "filter applied after" refers to the limit of 100.
- LanceDB settings, not stated above: 64 probes, refine factor 10, 48 sub-vectors;
  1,000 partitions at 1 million and 3,162 at 10 million. LanceDB runs its queries on
  its own thread pool, so its latency is not single-thread and is not compared
  head-to-head with the FAISS latencies.
- The 2-hour limit on the 10 million LanceDB build is enforced as a 2.5-hour limit on
  the whole command (build plus queries).
- A bug found by the smoke test: the FAISS IVF index was encoding residuals, which the
  direct 8-bit code cannot hold. Fixed, with a test that pins exact distances.
- What the smoke test showed, for the record: at 100,000 vectors, filtering during
  search with 64 probes had recall 0.22 in the rarest bin there, in the direction of
  prediction 5; LanceDB with the filter before the search had recall 0.44 in its rarest
  bin. The predictions are left as written.

**1 December 2026, after the first full runs at both sizes.** These changes were made
after seeing results. None changes a recall figure; the tests confirm every method
returns the same rows as before.

- Tag intersection. The 10 million timings showed scans of a few hundred rows taking
  9 ms. The cause was my filter code: intersecting a rare tag with a common one walked
  the whole list of the common tag. It now looks the short list up in the long one, and
  the selector bitmap for a rare filter is built by setting only its bits. The methods
  that evaluate the filter up front (scan, filter during search) were timed again. The
  first timings are kept in `results/before_filter_speedup/`.
- Timing passes. One method whose code had not changed (filter after, fetch 100) was
  timed again as a check, and at 1 million its median was 4.6 times lower than in the
  first pass, which had run straight after a six-minute index build. Every FAISS method
  was therefore timed again in one pass on a rested machine. The latencies reported are
  from that final pass; the pass before it is kept in `results/second_pass/` and the
  ratio between the two is reported as the repeat error. LanceDB was timed once.
- Prediction 7 did not say which search depth. Both (64 and 256) are reported.
- Prediction 3 cannot be tested as written for filters under 1%: filtering after an IVF
  search can never return more than the probed lists hold, so its recall is capped at
  the recall of filtering during the search with the same probes, which is below 0.9
  there. This is reported as a finding, and the prediction as not testable except in
  the most common bin.

**1 December 2026, after an independent check of the report against the result files.**
No run was repeated. Corrections to what the second amendment says:

- Prediction 3 is graded not supported, not untestable. In the 0.1% to 1% bin the
  predicted upper bound was about 9,100 candidates, and 10,000 reached recall 0.85.
- "A rested machine" was wrong. The final timing pass began under two minutes after the
  pass before it. The report now says so and treats latencies as good to a factor of
  two.
