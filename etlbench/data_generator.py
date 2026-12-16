"""Deterministic synthetic data generator.

Every attribute of a record is a pure function of its id (hash based), so duplicate
rows are exact copies and the dataset is reproducible for a given seed/parameters.
Generation is chunked, so memory use stays flat for any dataset size.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

U64 = np.uint64


def _mix(x: np.ndarray, salt: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        x = (x + U64(salt)) * U64(0x9E3779B97F4A7C15)
        x = x ^ (x >> U64(32))
        x = x * U64(0xD6E8FEB86659FD93)
        x = x ^ (x >> U64(32))
    return x


def _u(ids: np.ndarray, salt: int) -> np.ndarray:
    """Uniform [0,1) value derived from ids and a salt."""
    return (_mix(ids, salt) >> U64(11)).astype(np.float64) / float(1 << 53)


def make_rows(ids: np.ndarray, noise_ratio: float, invalid_ratio: float, n_customers: int) -> pd.DataFrame:
    ids = ids.astype(np.uint64)
    status = np.where(_u(ids, 1) < noise_ratio, "noise", "ok")
    amount = np.round(1 + _u(ids, 3) * 999, 2)
    bad = _u(ids, 2) < invalid_ratio
    amount = np.where(bad, -np.round(_u(ids, 7) * 100, 2), amount)
    cust = (_u(ids, 4) * n_customers).astype(np.int64) + 1
    u5 = _u(ids, 5)
    currency = np.where(u5 < 0.6, "USD", np.where(u5 < 0.85, "EUR", "KZT"))
    days = (_u(ids, 6) * 365).astype(np.int64)
    ts = (np.datetime64("2024-01-01") + days.astype("timedelta64[D]")).astype(str)
    cat = np.char.add("c", (_u(ids, 8) * 10).astype(np.int64).astype(str))
    return pd.DataFrame({
        "id": ids.astype(np.int64), "customer_id": cust, "amount": amount,
        "currency": currency, "status": status, "ts": ts, "category": cat,
    })


def generate_dataset(out_root: str | Path, name: str, rows: int, noise_ratio: float = 0.3,
                     dup_ratio: float = 0.05, invalid_ratio: float = 0.02,
                     n_customers: int = 100_000, history_rows: int = 0,
                     seed: int = 42, chunk: int = 500_000) -> Path:
    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    n_unique = max(1, int(rows * (1 - dup_ratio)))

    events = out / "events.csv"
    first = True
    for start in range(0, rows, chunk):
        idx = np.arange(start, min(start + chunk, rows))
        rng = np.random.default_rng(seed + start)
        ids = np.where(idx < n_unique, idx + 1, rng.integers(1, n_unique + 1, size=len(idx)))
        df = make_rows(ids, noise_ratio, invalid_ratio, n_customers)
        df.to_csv(events, mode="w" if first else "a", header=first, index=False)
        first = False

    cids = np.arange(1, n_customers + 1, dtype=np.uint64)
    seg = np.char.add("s", (_u(cids, 9) * 5).astype(np.int64).astype(str))
    pd.DataFrame({"customer_id": cids.astype(np.int64), "segment": seg}).to_csv(out / "dim_customer.csv", index=False)
    pd.DataFrame({"currency": ["USD", "EUR", "KZT"], "rate": [1.0, 1.08, 0.0021]}).to_csv(out / "fx_rates.csv", index=False)

    if history_rows > 0:
        hist = out / "history.csv"
        first = True
        for start in range(0, history_rows, chunk):
            ids = np.arange(start, min(start + chunk, history_rows), dtype=np.int64) + 10**9
            df = make_rows(ids, 0.0, 0.0, n_customers).drop(columns=["status"])
            df.to_csv(hist, mode="w" if first else "a", header=first, index=False)
            first = False

    meta = dict(name=name, rows=rows, n_unique=n_unique, max_id=n_unique, noise_ratio=noise_ratio,
                dup_ratio=dup_ratio, invalid_ratio=invalid_ratio, n_customers=n_customers,
                history_rows=history_rows, seed=seed, events_bytes=events.stat().st_size)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out
