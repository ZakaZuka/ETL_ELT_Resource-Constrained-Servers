"""ETL, ELT and Hybrid pipelines with equivalent semantics.

Transformation rules (identical in all architectures):
  clean : keep status='ok' AND amount>0, drop duplicate ids            -> target_clean
  mart  : clean + join dim_customer and fx_rates, aggregate by
          (segment, month, category), RANK() per month by total_usd    -> target_mart

ETL    : extract -> transform in Python (pandas) -> load result only.
ELT    : extract -> load everything raw -> transform with SQL in the target DBMS.
Hybrid : extract -> cheap pre-filter in Python (noise/invalid removed) -> load the
         reduced raw stream -> remaining transformation with SQL in the target.
"""
from __future__ import annotations

import threading
import time

import numpy as np
import pandas as pd

DTYPES = {"id": "int64", "customer_id": "int64", "amount": "float64",
          "currency": str, "status": str, "ts": str, "category": str}

SQL_CLEAN = """INSERT INTO target_clean
SELECT DISTINCT id, customer_id, amount, currency, ts, category
FROM raw_events WHERE status = 'ok' AND amount > 0"""

SQL_MART = """INSERT INTO target_mart
WITH clean AS (
  SELECT DISTINCT id, customer_id, amount, currency, ts, category
  FROM raw_events WHERE status = 'ok' AND amount > 0
), agg AS (
  SELECT d.segment AS segment, substr(c.ts, 1, 7) AS month, c.category AS category,
         SUM(c.amount * f.rate) AS total_usd, COUNT(*) AS n, AVG(c.amount * f.rate) AS avg_usd
  FROM clean c
  JOIN dim_customer d ON d.customer_id = c.customer_id
  JOIN fx_rates f ON f.currency = c.currency
  GROUP BY 1, 2, 3
)
SELECT segment, month, category, total_usd, n, avg_usd,
       RANK() OVER (PARTITION BY month ORDER BY total_usd DESC) AS rank_in_month
FROM agg"""

SQL = {"clean": SQL_CLEAN, "mart": SQL_MART}
TARGET = {"clean": "target_clean", "mart": "target_mart"}
KEYS = ["segment", "month", "category"]


class Ctx:
    """Shared state for one run."""

    def __init__(self, transform: str, meta: dict, dim: pd.DataFrame, fx: dict):
        self.transform = transform
        self.dim = dim
        self.fx = fx
        self.seen = np.zeros(meta["max_id"] + 2, dtype=bool)  # dedup bitmap (ETL state in RAM)
        self.lock = threading.Lock()
        self.acc = None


def _clean_pandas(df: pd.DataFrame, ctx: Ctx) -> pd.DataFrame:
    df = df[(df["status"] == "ok") & (df["amount"] > 0)].drop_duplicates("id")
    ids = df["id"].to_numpy()
    with ctx.lock:
        new = ~ctx.seen[ids]
        ctx.seen[ids] = True
    return df[new]


class Pipeline:
    name = "base"
    raw_available_before_finalize = True

    def __init__(self, ctx: Ctx):
        self.ctx = ctx

    def process_chunk(self, df, session):  # -> (t_transform, t_load)
        raise NotImplementedError

    def finalize(self, session):  # -> (t_transform, t_load)
        return 0.0, 0.0


class ETL(Pipeline):
    name = "ETL"
    raw_available_before_finalize = False

    def process_chunk(self, df, session):
        t = time.perf_counter()
        df = _clean_pandas(df, self.ctx)
        if self.ctx.transform == "clean":
            out = df[["id", "customer_id", "amount", "currency", "ts", "category"]]
            tt = time.perf_counter() - t
            t = time.perf_counter()
            session.copy_df(out, "target_clean")
            return tt, time.perf_counter() - t
        df = df.merge(self.ctx.dim, on="customer_id", how="inner")
        df["usd"] = df["amount"] * df["currency"].map(self.ctx.fx)
        df["month"] = df["ts"].str.slice(0, 7)
        part = df.groupby(KEYS, as_index=False).agg(total_usd=("usd", "sum"), n=("usd", "size"))
        with self.ctx.lock:
            a = part if self.ctx.acc is None else pd.concat([self.ctx.acc, part])
            self.ctx.acc = a.groupby(KEYS, as_index=False).sum()
        return time.perf_counter() - t, 0.0

    def finalize(self, session):
        if self.ctx.transform == "clean":
            return 0.0, 0.0
        t = time.perf_counter()
        m = self.ctx.acc.copy()
        m["avg_usd"] = m["total_usd"] / m["n"]
        m["rank_in_month"] = m.groupby("month")["total_usd"].rank(method="min", ascending=False).astype("int64")
        m = m[["segment", "month", "category", "total_usd", "n", "avg_usd", "rank_in_month"]]
        tt = time.perf_counter() - t
        t = time.perf_counter()
        session.copy_df(m, "target_mart")
        return tt, time.perf_counter() - t


class ELT(Pipeline):
    name = "ELT"

    def process_chunk(self, df, session):
        t = time.perf_counter()
        session.copy_df(df, "raw_events")
        return 0.0, time.perf_counter() - t

    def finalize(self, session):
        t = time.perf_counter()
        session.analyze("raw_events")
        session.execute(SQL[self.ctx.transform])
        return time.perf_counter() - t, 0.0


class Hybrid(ELT):
    name = "HYBRID"

    def process_chunk(self, df, session):
        t = time.perf_counter()
        df = df[(df["status"] == "ok") & (df["amount"] > 0)]
        tt = time.perf_counter() - t
        t = time.perf_counter()
        session.copy_df(df, "raw_events")
        return tt, time.perf_counter() - t


ARCHS = {"ETL": ETL, "ELT": ELT, "HYBRID": Hybrid}
