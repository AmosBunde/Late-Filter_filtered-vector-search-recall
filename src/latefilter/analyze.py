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


def published_truth_check(n: int = 10_000_000) -> dict:
    """Compare this study's exact answers with the track's published ground truth."""
    from .data import DATA, YFCC, read_gt

    path = DATA / f"queries_n{n}.json"
    if not path.exists():
        return {}
    qs = json.loads(path.read_text())["queries"]
    gt_ids, _ = read_gt(YFCC / "GT.public.ibin")
    full = [q for q in qs if q["matches"] >= 10]
    same_set = sum(set(q["true_ids"]) == set(int(v) for v in gt_ids[q["query"]]) for q in full)
    overlap = float(np.mean([len(set(q["true_ids"]) & set(int(v) for v in gt_ids[q["query"]])) / 10 for q in full]))
    return {"queries_compared": len(full), "identical_id_sets": int(same_set), "mean_overlap": overlap}


def cell(s: pd.DataFrame, n: int, method: str, label: str, col: str) -> float:
    r = s[(s["n"] == n) & (s["method"] == method) & (s["bin"] == label)]
    return float(r[col].iloc[0]) if len(r) else float("nan")


def checks(s: pd.DataFrame, df: pd.DataFrame, sizes: list[int]) -> dict:
    """The numbers each prediction turns on. Verdicts are written in REPORT.md."""
    out = {}
    big = max(sizes)
    rec = lambda n, m: {b: cell(s, n, m, b, "recall") for b in BIN_LABELS}
    out["p1_after_k100_recall"] = rec(big, "ivf_after_k100")
    out["p2_after_k100_short_share"] = {b: cell(s, big, "ivf_after_k100", b, "short_share") for b in BIN_LABELS}
    out["p3_needed_kprime"] = needed_kprime(df, big)
    if len(sizes) > 1:
        small = min(sizes)
        diffs = {}
        for k in (10, 100, 1000, 10000):
            m = f"ivf_after_k{k}"
            diffs[m] = {b: cell(s, big, m, b, "recall") - cell(s, small, m, b, "recall") for b in BIN_LABELS}
        out["p4_recall_big_minus_small"] = diffs
    out["p5_during_p64_recall"] = {str(n): rec(n, "ivf_during_p64") for n in sizes}
    out["p6_median_ms"] = {
        "scan": {b: cell(s, big, "scan", b, "ms_median") for b in BIN_LABELS},
        "ivf_during_p64": {b: cell(s, big, "ivf_during_p64", b, "ms_median") for b in BIN_LABELS},
    }
    for ef in (64, 256):
        m = f"hnsw_during_ef{ef}"
        if (s["method"] == m).any():
            n = int(s[s["method"] == m]["n"].iloc[0])
            out[f"p7_{m}"] = {
                "median_ms": {b: cell(s, n, m, b, "ms_median") for b in BIN_LABELS},
                "recall": {b: cell(s, n, m, b, "recall") for b in BIN_LABELS},
            }
    lance = {}
    for n in sizes:
        d = df[(df["n"] == n) & (df["method"] == "lance_after_k100") & (df["selectivity"] < 1e-2)]
        if len(d):
            lance[str(n)] = {
                "before_recall": rec(n, "lance_before"),
                "after_k100_recall": rec(n, "lance_after_k100"),
                "after_k100_short_share_below_1e-2": float(d["short"].mean()),
            }
    out["p8_lance"] = lance
    out["p9_router"] = {str(n): router(df, n) for n in sizes}
    return out


def figures(s: pd.DataFrame, sizes: list[int]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img = RESULTS.parent / "docs" / "img"
    img.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(BIN_LABELS))
    series = [
        ("ivf_after_k100", "filter after, fetch 100", "#b3261e", "o", "-"),
        ("ivf_after_k1000", "filter after, fetch 1,000", "#e0876a", "o", "--"),
        ("ivf_after_k10000", "filter after, fetch 10,000", "#f0c4b0", "o", ":"),
        ("ivf_during_p64", "filter during, 64 probes", "#1f5fa8", "s", "-"),
        ("ivf_during_p256", "filter during, 256 probes", "#7fa8d6", "s", "--"),
        ("scan", "scan matching rows", "#2e7d32", "^", "-"),
    ]
    for col, ylabel, name, log in (
        ("recall", "Recall@10", "recall", False),
        ("ms_median", "Median latency per query (ms, one thread)", "latency", True),
        ("short_share", "Share of queries returning too few results", "short", False),
    ):
        fig, axes = plt.subplots(1, len(sizes), figsize=(6.2 * len(sizes), 4.2), sharey=True, squeeze=False)
        for ax, n in zip(axes[0], sizes):
            for m, label, color, marker, ls in series:
                y = [cell(s, n, m, b, col) for b in BIN_LABELS]
                ax.plot(x, y, color=color, marker=marker, ls=ls, label=label, lw=1.8, ms=5)
            ax.set_xticks(x, ["under 0.001%", "0.001% to 0.01%", "0.01% to 0.1%", "0.1% to 1%", "1% or more"], fontsize=8)
            ax.set_xlabel("Share of the data that passes the filter")
            ax.set_title(f"{n:,} vectors (FAISS IVF)", fontsize=10)
            if log:
                ax.set_yscale("log")
            ax.grid(alpha=0.25)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        axes[0][0].set_ylabel(ylabel)
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        fig.savefig(img / f"{name}.png", dpi=150)
        plt.close(fig)


# The second pass re-timed only these; its file carries first-pass numbers for the rest.
RETIMED_IN_SECOND_PASS = {
    "ivf_after_k100", "ivf_during_p16", "ivf_during_p64", "ivf_during_p256", "scan",
    "hnsw_during_ef64", "hnsw_during_ef256",
}


def timing_passes(sizes: list[int]) -> dict:
    """Timing was taken in three passes. The first (results/before_filter_speedup) ran
    straight after the index builds and before the filter code was sped up. The second
    (results/second_pass) and the final pass ran the same code on a rested machine, so
    the ratio between them is the repeat error of the latencies reported."""
    out = {}
    for n in sizes:
        final = json.loads((RESULTS / f"faiss_n{n}.json").read_text())["methods"]
        per = {}
        ratios = []
        for tag in ("before_filter_speedup", "second_pass"):
            p = RESULTS / tag / f"faiss_n{n}.json"
            if not p.exists():
                continue
            old = json.loads(p.read_text())["methods"]
            for m in sorted(set(old) & set(final)):
                a, b = pd.DataFrame(old[m]), pd.DataFrame(final[m])
                for lab in BIN_LABELS:
                    x0 = float(a[a["bin"] == lab]["ms"].median())
                    x1 = float(b[b["bin"] == lab]["ms"].median())
                    per.setdefault(tag, {}).setdefault(m, {})[lab] = {"earlier_ms_median": x0, "final_ms_median": x1}
                    if tag == "second_pass" and (m in RETIMED_IN_SECOND_PASS):
                        ratios.append(max(x0, x1) / min(x0, x1))
        per["repeat_error"] = {
            "cells": len(ratios),
            "median_ratio": float(np.median(ratios)) if ratios else None,
            "max_ratio": float(np.max(ratios)) if ratios else None,
        }
        out[str(n)] = per
    return out


def main() -> None:
    sizes = [n for n in (1_000_000, 10_000_000) if (RESULTS / f"faiss_n{n}.json").exists()]
    df = pd.concat([load(n) for n in sizes], ignore_index=True)
    s = summarize(df)
    s.to_csv(RESULTS / "by_method_and_bin.csv", index=False, float_format="%.4f")
    builds = {}
    for n in sizes:
        for lib in ("faiss", "lance"):
            p = RESULTS / f"{lib}_n{n}.json"
            if p.exists():
                builds[f"{lib}_n{n}"] = json.loads(p.read_text())["build"]
    from .data import DATA

    samples = {}
    for n in sizes:
        q = json.loads((DATA / f"queries_n{n}.json").read_text())
        samples[str(n)] = {k: q[k] for k in ("public_queries", "queries_with_no_match", "queries_below_first_bin", "population_per_bin")}
        samples[str(n)]["sampled_per_bin"] = {b: sum(1 for r in q["queries"] if r["bin"] == b) for b in BIN_LABELS}
    summary = {
        "sizes": sizes,
        "samples": samples,
        "builds": builds,
        "published_truth_check": published_truth_check(),
        "timing_passes": timing_passes(sizes),
        "checks": checks(s, df, sizes),
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1))
    figures(s, sizes)
    pd.set_option("display.width", 200)
    print(s[["n", "method", "bin", "queries", "recall", "short_share", "ms_median", "ms_p95"]].to_string())
