"""Database backends: PostgreSQL (psycopg 3) and DuckDB behind one small interface."""
from __future__ import annotations

import io
import itertools

import pandas as pd

DDL = {
    "raw_events": "CREATE TABLE raw_events (id BIGINT, customer_id BIGINT, amount FLOAT8, currency TEXT, status TEXT, ts TEXT, category TEXT)",
    "target_clean": "CREATE TABLE target_clean (id BIGINT, customer_id BIGINT, amount FLOAT8, currency TEXT, ts TEXT, category TEXT)",
    "target_mart": "CREATE TABLE target_mart (segment TEXT, month TEXT, category TEXT, total_usd FLOAT8, n BIGINT, avg_usd FLOAT8, rank_in_month BIGINT)",
    "dim_customer": "CREATE TABLE dim_customer (customer_id BIGINT, segment TEXT)",
    "fx_rates": "CREATE TABLE fx_rates (currency TEXT, rate FLOAT8)",
    "history_facts": "CREATE TABLE history_facts (id BIGINT, customer_id BIGINT, amount FLOAT8, currency TEXT, ts TEXT, category TEXT)",
}
RUN_TABLES = ["raw_events", "target_clean", "target_mart"]


class Backend:
    name = "base"

    def execute(self, sql: str) -> None: raise NotImplementedError
    def fetchall(self, sql: str) -> list: raise NotImplementedError
    def copy_df(self, df: pd.DataFrame, table: str) -> None: raise NotImplementedError
    def session(self) -> "Backend": raise NotImplementedError
    def analyze(self, table: str) -> None: pass
    def close(self) -> None: pass

    def reset_run_tables(self) -> None:
        for t in RUN_TABLES:
            self.execute(f"DROP TABLE IF EXISTS {t}")
            self.execute(DDL[t])

    def reset_reference(self, table: str) -> None:
        self.execute(f"DROP TABLE IF EXISTS {table}")
        self.execute(DDL[table])


class PostgresBackend(Backend):
    name = "postgres"

    def __init__(self, dsn: str):
        import psycopg
        self.dsn = dsn
        self.conn = psycopg.connect(dsn, autocommit=True)

    def execute(self, sql):
        with self.conn.cursor() as cur:
            cur.execute(sql)

    def fetchall(self, sql):
        with self.conn.cursor() as cur:
            cur.execute(sql)
            return cur.fetchall()

    def copy_df(self, df, table):
        buf = io.StringIO()
        df.to_csv(buf, index=False, header=False)
        buf.seek(0)
        cols = ", ".join(df.columns)
        with self.conn.cursor() as cur, cur.copy(f"COPY {table} ({cols}) FROM STDIN WITH (FORMAT csv)") as cp:
            while chunk := buf.read(1 << 20):
                cp.write(chunk)

    def session(self):
        return PostgresBackend(self.dsn)

    def analyze(self, table):
        self.execute(f"ANALYZE {table}")

    def close(self):
        self.conn.close()


class DuckDBBackend(Backend):
    name = "duckdb"
    _ids = itertools.count()

    def __init__(self, path: str = ":memory:", memory_limit: str | None = None, threads: int | None = None, _con=None):
        import duckdb
        self.path = path
        self.con = _con or duckdb.connect(path)
        if _con is None:
            if memory_limit:
                self.con.execute(f"SET memory_limit='{memory_limit}'")
            if threads:
                self.con.execute(f"SET threads={int(threads)}")

    def execute(self, sql):
        self.con.execute(sql)

    def fetchall(self, sql):
        return self.con.execute(sql).fetchall()

    def copy_df(self, df, table):
        name = f"_df_{next(self._ids)}"
        self.con.register(name, df)
        try:
            cols = ", ".join(df.columns)
            self.con.execute(f"INSERT INTO {table} ({cols}) SELECT {cols} FROM {name}")
        finally:
            self.con.unregister(name)

    def session(self):
        return DuckDBBackend(self.path, _con=self.con.cursor())

    def close(self):
        self.con.close()


def make_backend(cfg: dict) -> Backend:
    kind = cfg["backend"]
    if kind == "postgres":
        return PostgresBackend(cfg["postgres"]["dsn"])
    if kind == "duckdb":
        d = cfg.get("duckdb", {})
        return DuckDBBackend(d.get("path", ":memory:"), d.get("memory_limit"), d.get("threads"))
    raise ValueError(f"unknown backend {kind}")
