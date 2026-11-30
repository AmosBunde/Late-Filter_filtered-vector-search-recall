"""Summaries per method and bin, the router, the predictions, and the figures."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .queries import BIN_LABELS, SEED
from .run import RESULTS

DRAWS = 2000


def load(n: int) -> pd.DataFrame:
    frames = []
    for lib in ("faiss", "lance"):
        path = RESULTS / f"{lib}_n{n}.json"
        if not path.exists():
            continue
        for method, rows in json.loads(path.read_text())["methods"].items():
            df = pd.DataFrame(rows)
            df["method"] = method
            frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["n"] = n
    return out


def boot_ci(values: np.ndarray, rng) -> tuple[float, float]:
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(values), size=(DRAWS, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for (n, method, b), g in df.groupby(["n", "method", "bin"], sort=False):
        lo, hi = boot_ci(g["recall"].to_numpy(), rng)
        rows.append(
            {
                "n": int(n), "method": method, "bin": b, "queries": int(len(g)),
                "recall": float(g["recall"].mean()), "recall_lo": lo, "recall_hi": hi,
                "short_share": float(g["short"].mean()),
                "empty_share": float((g["returned"] == 0).mean()),
                "ms_median": float(g["ms"].median()), "ms_p95": float(g["ms"].quantile(0.95)),
            }
        )
    out = pd.DataFrame(rows)
    out["bin"] = pd.Categorical(out["bin"], categories=BIN_LABELS, ordered=True)
    return out.sort_values(["n", "method", "bin"]).reset_index(drop=True)


def router(df: pd.DataFrame, n: int, during: str = "ivf_during_p64") -> dict:
    """Scan matching rows below a match-count threshold, filter during search above it.
    The threshold is the one that minimizes the worst 95th-percentile latency over bins
    on a random half of each bin's queries, among thresholds that keep recall >= 0.95 in
    every bin there; it is then scored on the other half."""
    d = df[df["n"] == n]
    a = d[d["method"] == "scan"].set_index("query")
    b = d[d["method"] == during].set_index("query")
    q = a.index.intersection(b.index)
    a, b = a.loc[q], b.loc[q]
    rng = np.random.default_rng(SEED)
    fit = np.zeros(len(q), dtype=bool)
    for label in BIN_LABELS:
        pos = np.flatnonzero((a["bin"] == label).to_numpy())
        fit[rng.permutation(pos)[: len(pos) // 2]] = True

    def score(th: float, mask: np.ndarray) -> pd.DataFrame:
        use_scan = (a["matches"] <= th).to_numpy()
        rec = np.where(use_scan, a["recall"], b["recall"])
        ms = np.where(use_scan, a["ms"], b["ms"])
        t = pd.DataFrame({"bin": a["bin"].to_numpy(), "recall": rec, "ms": ms, "scan": use_scan})[mask]
        return t.groupby("bin").agg(recall=("recall", "mean"), ms_median=("ms", "median"),
                                    ms_p95=("ms", lambda s: s.quantile(0.95)), scan_share=("scan", "mean"))

    candidates = [0] + [int(v) for v in np.unique(np.round(np.logspace(1, np.log10(n), 60)))]
    best = None
    for th in candidates:
        s = score(th, fit)
        ok = bool((s["recall"] >= 0.95).all())
        key = (not ok, float(s["ms_p95"].max()))
        if best is None or key < best[0]:
            best = (key, th)
    th = best[1]
    held = score(th, ~fit).reindex(BIN_LABELS)
    return {
        "n": n, "during_method": during, "threshold_matches": int(th),
        "threshold_selectivity": th / n,
        "held_out": {k: {c: float(v) for c, v in row.items()} for k, row in held.iterrows()},
        "held_out_min_recall": float(held["recall"].min()),
        "held_out_max_p95_ms": float(held["ms_p95"].max()),
    }


def needed_kprime(df: pd.DataFrame, n: int, target: float = 0.9) -> dict:
    """Smallest tested k' whose mean recall reaches the target, per bin, next to
    10 / (geometric-mean selectivity of the bin's queries)."""
    out = {}
    d = df[(df["n"] == n) & df["method"].str.startswith("ivf_after_k")]
    for label in BIN_LABELS:
        g = d[d["bin"] == label]
        if g.empty:
            continue
        by = g.groupby("method")["recall"].mean()
        ks = sorted(int(m.split("k")[-1]) for m in by.index)
        reached = [k for k in ks if by[f"ivf_after_k{k}"] >= target]
        gsel = float(np.exp(np.log(g.drop_duplicates("query")["selectivity"]).mean()))
        out[label] = {"needed_kprime": reached[0] if reached else None, "largest_tested": ks[-1],
                      "ten_over_selectivity": 10 / gsel}
    return out
