"""Statistics: consistency check, per-architecture summary, pairwise tests, crossover points."""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

GROUP = ["backend", "tier", "dataset", "rows", "noise_ratio", "scenario", "parallelism"]
METRICS = ["throughput_rows_s", "t_e2e_s", "t_raw_available_s", "chunk_lat_p95_s", "cpu_mean", "mem_max", "iowait_mean", "ci"]
FACTORS = ["noise_ratio", "parallelism", "rows"]


def _q(p):
    return lambda x: x.quantile(p)


def consistency(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    """All architectures must produce the same target content for the same dataset/scenario."""
    rows = []
    for (ds, sc), g in df.groupby(["dataset", "scenario"]):
        ref = g.iloc[0]
        for _, r in g.iterrows():
            ok = (r.rows_out == ref.rows_out and r.check_b == ref.check_b and r.check_d == ref.check_d
                  and abs(r.check_c - ref.check_c) <= 1e-6 * max(1.0, abs(ref.check_c)))
            rows.append({"dataset": ds, "scenario": sc, "run_id": r.run_id, "architecture": r.architecture,
                         "consistent": bool(ok)})
    rep = pd.DataFrame(rows)
    rep.to_csv(out / "consistency.csv", index=False)
    bad = (~rep.consistent).sum() if len(rep) else 0
    print(f"consistency: {bad} inconsistent run(s) of {len(rep)}" + ("  <-- CHECK consistency.csv" if bad else ""))
    return rep


def summary(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    named = {}
    for m in METRICS:
        named[f"{m}_median"] = (m, "median")
        named[f"{m}_q25"] = (m, _q(0.25))
        named[f"{m}_q75"] = (m, _q(0.75))
    s = df.groupby(GROUP + ["architecture"]).agg(n=("run_id", "count"), **named).reset_index()
    s.to_csv(out / "summary.csv", index=False)
    return s


def pairwise(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(GROUP):
        for a, b in itertools.combinations(sorted(g.architecture.unique()), 2):
            for metric in ("throughput_rows_s", "t_raw_available_s", "t_e2e_s"):
                x, y = g[g.architecture == a][metric].dropna(), g[g.architecture == b][metric].dropna()
                if len(x) < 2 or len(y) < 2:
                    continue
                u, p = mannwhitneyu(x, y, alternative="two-sided")
                rows.append({**dict(zip(GROUP, key)), "metric": metric, "A": a, "B": b, "n_A": len(x), "n_B": len(y),
                             "median_A": x.median(), "median_B": y.median(),
                             "A_vs_B_pct": (x.median() / y.median() - 1) * 100,
                             "U": u, "p_value": p, "rank_biserial": 2 * u / (len(x) * len(y)) - 1})
    res = pd.DataFrame(rows)
    res.to_csv(out / "pairwise_tests.csv", index=False)
    return res


def crossover(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Where does median throughput of two architectures cross when one factor varies?"""
    rows = []
    for factor in FACTORS:
        if df[factor].nunique() < 2:
            continue
        others = [c for c in GROUP if c not in (factor, "dataset")]
        for key, g in df.groupby(others):
            med = g.groupby([factor, "architecture"]).throughput_rows_s.median().unstack()
            for a, b in itertools.combinations(med.columns, 2):
                d = (med[a] - med[b]).dropna().sort_index()
                if len(d) < 2:
                    continue
                xs, ds = d.index.to_numpy(float), d.to_numpy()
                found = False
                for i in range(len(xs) - 1):
                    if ds[i] * ds[i + 1] < 0:
                        x_star = xs[i] + (0 - ds[i]) * (xs[i + 1] - xs[i]) / (ds[i + 1] - ds[i])
                        rows.append({"factor": factor, **dict(zip(others, key)), "pair": f"{a} vs {b}",
                                     "crossover_x": x_star, "faster_at_low_x": a if ds[i] > 0 else b,
                                     "faster_at_high_x": b if ds[i] > 0 else a})
                        found = True
                if not found:
                    rows.append({"factor": factor, **dict(zip(others, key)), "pair": f"{a} vs {b}",
                                 "crossover_x": np.nan, "faster_at_low_x": a if ds[0] > 0 else b,
                                 "faster_at_high_x": a if ds[-1] > 0 else b})
    res = pd.DataFrame(rows)
    res.to_csv(out / "crossover.csv", index=False)
    return res


def analyze(cfg: dict) -> None:
    out = Path(cfg["paths"]["results"])
    df = pd.read_csv(out / "results.csv")
    failed = df[df.error.notna()]
    if len(failed):
        print(f"{len(failed)} failed run(s) excluded (see results.csv, column 'error')")
    ok = df[df.error.isna()].copy()
    if ok.empty:
        print("no successful runs"); return
    consistency(ok, out)
    summary(ok, out)
    pairwise(ok, out)
    crossover(ok, out)
    print(f"wrote summary.csv, pairwise_tests.csv, crossover.csv, consistency.csv to {out}")
