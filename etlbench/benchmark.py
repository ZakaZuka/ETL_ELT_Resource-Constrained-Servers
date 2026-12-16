"""Benchmark runner: datasets x scenarios x architectures x parallelism x repetitions."""
from __future__ import annotations

import csv
import itertools
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .data_generator import generate_dataset
from .db import make_backend
from .monitor import ResourceMonitor, summarize
from .pipelines import ARCHS, DTYPES, TARGET, Ctx

# scenario -> (transformation, concurrent analytical workload)
SCENARIOS = {"A": ("clean", False), "B": ("mart", False), "C": ("mart", True)}

QUERIES = [
    "SELECT category, COUNT(*), AVG(amount) FROM history_facts GROUP BY category",
    "SELECT customer_id, SUM(amount) AS s FROM history_facts GROUP BY customer_id ORDER BY s DESC LIMIT 10",
]

FIELDS = [
    "run_id", "backend", "tier", "dataset", "rows", "noise_ratio", "scenario", "architecture",
    "parallelism", "repetition", "chunk_size", "t_extract_s", "t_transform_s", "t_load_s",
    "t_raw_available_s", "t_e2e_s", "throughput_rows_s", "throughput_mb_s",
    "chunk_lat_avg_s", "chunk_lat_p95_s", "chunk_lat_p99_s", "q_base_p95_s", "q_load_p95_s", "ci",
    "cpu_mean", "cpu_max", "mem_mean", "mem_max", "swap_max", "iowait_mean", "disk_read_mb",
    "disk_write_mb", "rss_max_mb", "cgroup_mem_max_mb", "rows_out", "check_b", "check_c", "check_d", "error",
]


def load_cfg(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text())


def generate_all(cfg: dict) -> None:
    hist = cfg.get("concurrent", {}).get("history_rows", 0) if "C" in cfg["scenarios"] else 0
    for d in cfg["datasets"]:
        print(f"generating {d['name']} ({d['rows']:,} rows)")
        generate_dataset(cfg["paths"]["data"], d["name"], d["rows"], d.get("noise_ratio", 0.3),
                         d.get("dup_ratio", 0.05), d.get("invalid_ratio", 0.02),
                         d.get("n_customers", 100_000), hist, cfg.get("seed", 42))


class QueryLoad(threading.Thread):
    """Concurrent analytical users hitting a static table while the pipeline runs."""

    def __init__(self, session, think_time: float):
        super().__init__(daemon=True)
        self.session, self.think, self.lat, self._stop_evt = session, think_time, [], threading.Event()

    def run(self):
        for q in itertools.cycle(QUERIES):
            if self._stop_evt.is_set():
                break
            t = time.perf_counter()
            self.session.fetchall(q)
            self.lat.append(time.perf_counter() - t)
            self._stop_evt.wait(self.think)

    def stop(self):
        self._stop_evt.set()
        self.join()


def _pct(values, q):
    return float(np.percentile(values, q)) if len(values) else float("nan")


def _load_csv(backend, path, table, chunk=500_000):
    for df in pd.read_csv(path, chunksize=chunk):
        backend.copy_df(df, table)


def ensure_reference(backend, ddir: Path, meta: dict, need_history: bool, done: set) -> None:
    key = meta["name"]
    if key not in done:
        for t, f in (("dim_customer", "dim_customer.csv"), ("fx_rates", "fx_rates.csv")):
            backend.reset_reference(t)
            _load_csv(backend, ddir / f, t)
        done.add(key)
    if need_history and (key + ":h") not in done:
        backend.reset_reference("history_facts")
        _load_csv(backend, ddir / "history.csv", "history_facts")
        backend.analyze("history_facts")
        done.add(key + ":h")


def run_once(cfg, backend, ds, scenario, arch, P, rep, run_id) -> dict:
    transform, concurrent = SCENARIOS[scenario]
    meta, ddir = ds["meta"], ds["dir"]
    chunk_size = cfg.get("chunk_size", 100_000)
    backend.reset_run_tables()
    ctx = Ctx(transform, meta, ds["dim"], ds["fx"])
    pipe = ARCHS[arch](ctx)

    q_base = []
    qload = None
    if concurrent:
        s = backend.session()
        for i in range(cfg["concurrent"].get("baseline_queries", 10)):
            t = time.perf_counter(); s.fetchall(QUERIES[i % len(QUERIES)]); q_base.append(time.perf_counter() - t)
        qload = QueryLoad(backend.session(), cfg["concurrent"].get("think_time", 0.05))

    mon = ResourceMonitor(cfg.get("monitor_interval", 0.5))
    phases = {"extract": 0.0, "transform": 0.0, "load": 0.0}
    lat, lock, sessions = [], threading.Lock(), []
    local = threading.local()
    sem = threading.BoundedSemaphore(P * 2)

    def session():
        if not hasattr(local, "s"):
            local.s = backend.session()
            with lock:
                sessions.append(local.s)
        return local.s

    def work(df, t_start):
        try:
            tt, tl = pipe.process_chunk(df, session())
            now = time.perf_counter()
            with lock:
                phases["transform"] += tt; phases["load"] += tl; lat.append(now - t_start)
        finally:
            sem.release()

    try:
        mon.start()
        if qload:
            qload.start()
        t0 = time.perf_counter()
        futs = []
        with ThreadPoolExecutor(P) as ex:
            reader = pd.read_csv(ddir / "events.csv", chunksize=chunk_size, dtype=DTYPES)
            while True:
                ts_ = time.perf_counter()
                try:
                    df = next(reader)
                except StopIteration:
                    break
                phases["extract"] += time.perf_counter() - ts_
                sem.acquire()
                futs.append(ex.submit(work, df, ts_))
            for f in futs:
                f.result()
        t_loaded = time.perf_counter() - t0
        tt, tl = pipe.finalize(backend)
        phases["transform"] += tt; phases["load"] += tl
        t_e2e = time.perf_counter() - t0
    except BaseException:
        mon._stop.set()
        if qload and qload.is_alive():
            qload._stop_evt.set()
        raise
    ts = mon.stop()
    if qload:
        qload.stop()
    for s in sessions:
        s.close()

    tbl = TARGET[transform]
    if transform == "clean":
        out = backend.fetchall(f"SELECT COUNT(*), SUM(id), SUM(amount), 0 FROM {tbl}")[0]
    else:
        out = backend.fetchall(f"SELECT COUNT(*), SUM(n), SUM(total_usd), SUM(rank_in_month) FROM {tbl}")[0]

    q_load = qload.lat if qload else []
    row = {
        "run_id": run_id, "backend": backend.name, "tier": cfg.get("hardware_tier", "unspecified"),
        "dataset": meta["name"], "rows": meta["rows"], "noise_ratio": meta["noise_ratio"],
        "scenario": scenario, "architecture": arch, "parallelism": P, "repetition": rep,
        "chunk_size": chunk_size, "t_extract_s": phases["extract"], "t_transform_s": phases["transform"],
        "t_load_s": phases["load"],
        "t_raw_available_s": t_loaded if pipe.raw_available_before_finalize else t_e2e,
        "t_e2e_s": t_e2e, "throughput_rows_s": meta["rows"] / t_e2e,
        "throughput_mb_s": meta["events_bytes"] / 2**20 / t_e2e,
        "chunk_lat_avg_s": float(np.mean(lat)), "chunk_lat_p95_s": _pct(lat, 95), "chunk_lat_p99_s": _pct(lat, 99),
        "q_base_p95_s": _pct(q_base, 95), "q_load_p95_s": _pct(q_load, 95),
        "ci": _pct(q_load, 95) / _pct(q_base, 95) if q_base and q_load else float("nan"),
        "rows_out": int(out[0]), "check_b": int(out[1] or 0), "check_c": float(out[2] or 0), "check_d": int(out[3] or 0),
        "error": "",
    }
    row.update(summarize(ts))
    if cfg.get("save_timeseries", True):
        d = Path(cfg["paths"]["results"]) / "timeseries"
        d.mkdir(parents=True, exist_ok=True)
        ts.to_csv(d / f"{run_id}.csv", index=False)
    return row


def run_all(cfg: dict) -> Path:
    res_dir = Path(cfg["paths"]["results"]); res_dir.mkdir(parents=True, exist_ok=True)
    out_csv = res_dir / "results.csv"
    backend = make_backend(cfg)
    datasets, done = {}, set()
    for d in cfg["datasets"]:
        ddir = Path(cfg["paths"]["data"]) / d["name"]
        meta = json.loads((ddir / "meta.json").read_text())
        datasets[d["name"]] = {
            "dir": ddir, "meta": meta, "dim": pd.read_csv(ddir / "dim_customer.csv"),
            "fx": dict(pd.read_csv(ddir / "fx_rates.csv").values),
        }
    jobs = list(itertools.product(datasets, cfg["scenarios"], cfg["architectures"],
                                  cfg["parallelism"], range(cfg.get("repetitions", 5))))
    if cfg.get("shuffle", True):
        random.Random(cfg.get("seed", 42)).shuffle(jobs)
    new_file = not out_csv.exists()
    with out_csv.open("a", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        for i, (name, sc, arch, P, rep) in enumerate(jobs, 1):
            ds = datasets[name]
            run_id = f"{name}_{sc}_{arch}_p{P}_r{rep}"
            print(f"[{i}/{len(jobs)}] {run_id}", flush=True)
            try:
                ensure_reference(backend, ds["dir"], ds["meta"], SCENARIOS[sc][1], done)
                row = run_once(cfg, backend, ds, sc, arch, P, rep, run_id)
            except Exception as e:  # keep going, record the failure
                row = {"run_id": run_id, "backend": backend.name, "tier": cfg.get("hardware_tier", ""),
                       "dataset": name, "scenario": sc, "architecture": arch, "parallelism": P,
                       "repetition": rep, "error": f"{type(e).__name__}: {e}"[:300]}
                print("  FAILED:", row["error"])
            w.writerow(row); fh.flush()
    backend.close()
    return out_csv
