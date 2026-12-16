"""SIMULATED results generator -- NOT REAL MEASUREMENTS.

Produces a results.csv with the same columns as the real benchmark, from a simple analytical
performance model (per-row costs, GIL-limited Python speed-up, memory pressure/spill, lock
contention, 5% log-normal noise). Every row is tagged backend='SIMULATED' and tier='SIMULATED-...'.
Purpose: illustrate the expected form of tables/figures. Replace with real measurements before publication.
"""
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd

from etlbench.benchmark import FIELDS

N = 5_000_000
CHUNKS = 50
TIERS = {"low-2cpu-4gb": (2, 4), "medium-4cpu-8gb": (4, 8), "memcon-4cpu-4gb": (4, 4)}
NOISE = [0.10, 0.30, 0.60]
PARALLEL = [1, 5, 10, 20, 50]
SCEN, ARCH, REPS = ["A", "B", "C"], ["ETL", "ELT", "HYBRID"], 5
US = 1e-6


def model(tier, noise, sc, arch, P, rng):
    c, ram = TIERS[tier]
    f = lambda: float(rng.lognormal(0, 0.05) * (1.15 if rng.random() < 0.02 else 1.0))
    heavy = sc in ("B", "C")
    clean = N * (1 - noise) * 0.98 * 0.95          # rows surviving the filters
    ext = N * 1.0 * US * f()                        # single-threaded CSV read
    sp_py = 1 + (min(c, 2.2) - 1) * (1 - math.exp(-P / 4))               # GIL-limited
    sp_load = 1 + (min(c, 4) - 1) * (1 - math.exp(-P / 6))
    cont_load = 1 + 0.02 * max(0, P - 3 * c) * (4 / c)                   # writer contention
    sp_db = 1 + (min(c, 4) - 1) * 0.7
    etl_pen = 1 + 1.5 * max(0.0, (P * 0.09 - 0.6 * ram) / (0.6 * ram))   # RAM pressure / swap in ETL
    def spill(rows): return max(0.0, (rows * 180e-9 + P * 0.04 - 0.35 * ram) / (0.35 * ram))
    conc = (1 + 0.15 * (4 / c)) if sc == "C" else 1.0
    load_us = 2.2

    if arch == "ETL":
        tr = N * (4.2 if heavy else 1.6) * US * f()
        ld = 0.0 if heavy else clean * load_us * US * f()
        work = (tr / sp_py + ld / sp_load * cont_load) * etl_pen * (1.05 if sc == "C" else 1.0)
        t_loaded = max(ext, work) + 0.15 * min(ext, work)
        fin = 0.3 * f()
        t_e2e = t_loaded + fin; t_raw = t_e2e
        ci = 1.15 + 0.01 * P * (4 / c); busy = tr + ld; sql = 0.0; spl = 0.0; rows_loaded = 0 if heavy else clean
        memdem = 0.10 * ram + P * 0.09
    else:
        pre = N * 0.6 * US * f() if arch == "HYBRID" else 0.0
        rows_loaded = clean if arch == "HYBRID" else N
        ld = rows_loaded * load_us * US * f()
        work = pre / sp_py + ld / sp_load * cont_load
        t_loaded = max(ext, work) + 0.15 * min(ext, work)
        spl = spill(rows_loaded)
        sql = rows_loaded * (2.6 if heavy else 0.9) * US * f() / sp_db * (1 + 0.8 * spl) * conc + 0.5
        t_e2e = t_loaded + sql; t_raw = t_loaded
        tr = pre
        busy = pre + ld
        ci = (1.5 if arch == "ELT" else 1.3) + (0.04 if arch == "ELT" else 0.03) * P * (4 / c) + 0.8 * spl
        memdem = 0.5 + rows_loaded * 180e-9 + P * 0.04
    ci *= f()
    util_w = min(1.0, sp_py / c) * work + min(1.0, sp_db / c) * 0.95 * sql + (1.0 / c) * 0
    cpu = 100 * min(0.98, (util_w + ext / c) / t_e2e)
    mem = min(100.0, 100 * memdem / ram)
    lat_avg = work / CHUNKS * P * f()
    rows_out = int(round(clean)) if sc == "A" else 600
    q_base = 0.15 * f()
    return {
        "t_extract_s": ext, "t_transform_s": tr + sql, "t_load_s": ld, "t_raw_available_s": t_raw,
        "t_e2e_s": t_e2e, "throughput_rows_s": N / t_e2e, "throughput_mb_s": 190.0 / t_e2e,
        "chunk_lat_avg_s": lat_avg, "chunk_lat_p95_s": lat_avg * 1.5 * f(), "chunk_lat_p99_s": lat_avg * 1.9 * f(),
        "q_base_p95_s": q_base if sc == "C" else np.nan, "q_load_p95_s": q_base * ci if sc == "C" else np.nan,
        "ci": ci if sc == "C" else np.nan, "cpu_mean": cpu, "cpu_max": min(100, cpu * 1.2), "mem_mean": mem * 0.8,
        "mem_max": mem, "swap_max": max(0.0, (mem - 92) * 4) if mem > 92 else 0.0,
        "iowait_mean": 1.5 + 6 * (spl if arch != "ETL" else max(0, etl_pen - 1)), "disk_read_mb": 20 + 300 * (spl if arch != "ETL" else 0),
        "disk_write_mb": rows_loaded * 55e-6 * (1 + spl), "rss_max_mb": memdem * 1024 * 0.6,
        "cgroup_mem_max_mb": mem / 100 * ram * 1024, "rows_out": rows_out,
        "check_b": rows_out if sc == "A" else int(clean), "check_c": float(int(clean)) * 123.4, "check_d": 0 if sc == "A" else 3000,
    }


def main(out="results_sim"):
    rng = np.random.default_rng(2026)
    rows = []
    for tier, nz, sc, arch, P, rep in itertools.product(TIERS, NOISE, SCEN, ARCH, PARALLEL, range(REPS)):
        m = model(tier, nz, sc, arch, P, rng)
        rows.append({"run_id": f"SIM_{tier}_n{nz}_{sc}_{arch}_p{P}_r{rep}", "backend": "SIMULATED",
                     "tier": f"SIMULATED-{tier}", "dataset": f"sim5m_noise{int(nz*100)}", "rows": N, "noise_ratio": nz,
                     "scenario": sc, "architecture": arch, "parallelism": P, "repetition": rep, "chunk_size": 100000,
                     "error": "", **m})
    df = pd.DataFrame(rows)[FIELDS]
    Path(out).mkdir(exist_ok=True)
    df.to_csv(Path(out) / "results.csv", index=False)
    print(len(df), "simulated rows ->", Path(out) / "results.csv")


if __name__ == "__main__":
    main()
