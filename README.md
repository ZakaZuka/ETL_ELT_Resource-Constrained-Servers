# ETL vs ELT vs Hybrid benchmark on resource-constrained servers

Reproducible benchmark for the article "Throughput and Latency of ETL and ELT Architectures under High
Load on Resource-Constrained Servers". It runs the grid *datasets x scenarios x architectures x
parallelism x repetitions*, records metrics and resource time series, and computes summary statistics,
Mann-Whitney tests and crossover points.

## Quick start

    pip install -r requirements.txt
    python -m etlbench all --config config.smoke.yaml     # ~30 s sanity run on DuckDB, no setup
    pytest -q                                              # checks that all architectures give identical output

Real experiment (PostgreSQL):

    docker compose up -d db        # or any PostgreSQL 14+; edit the DSN in config.yaml
    python -m etlbench generate --config config.yaml       # synthetic data -> data/
    python -m etlbench run      --config config.yaml       # -> results/results.csv (+ timeseries/)
    python -m etlbench analyze  --config config.yaml       # summary, tests, crossover, consistency
    python -m etlbench plot     --config config.yaml       # -> results/plots/

## What is compared

| Architecture | Extract | Transform | Load |
|---|---|---|---|
| ETL | pandas chunks | in Python (filter, dedup via in-RAM bitmap, join, aggregate) | result only |
| ELT | pandas chunks | SQL inside the target DBMS | all raw rows first |
| HYBRID | pandas chunks | cheap pre-filter in Python, rest in SQL | reduced raw stream |

Transformation rules are identical (see `etlbench/pipelines.py`); `analyze` verifies that all
architectures produce the same target tables (`consistency.csv`). Scenarios: **A** filtering/dedup,
**B** join + aggregation + window rank, **C** = B with concurrent analytical queries on a static table.

## Metrics (match Section 3.4 of the article)

* `throughput_rows_s`, `throughput_mb_s` = N / T_e2e
* `t_raw_available_s` (T_raw): ELT/HYBRID = end of Load phase; ETL = end of pipeline, because data becomes available only after transformation
* `t_e2e_s` (T_e2e), `t_extract_s` / `t_transform_s` / `t_load_s` (cumulative busy time; exceeds wall time when parallelism > 1)
* `chunk_lat_avg_s`, `chunk_lat_p95_s`, `chunk_lat_p99_s`: chunk-level proxy for per-record latency L_i (chunk read start -> data in target)
* `ci` (scenario C) = p95 query latency under load / p95 baseline latency
* CPU, RAM, swap, iowait, disk MB, process RSS, cgroup memory: sampled every `monitor_interval` seconds

## Applying hardware limits (important)

The code does not throttle hardware; set the tier externally and label it in `hardware_tier`:
a VM of the target size, `docker compose` limits (`CPUS=2 MEM=4g`), or cgroups. For DuckDB, `memory_limit`
and `threads` in the config are applied. Repeat the whole grid per tier (Low 2 vCPU/4 GB, Medium 4/8, Memory-constrained 4/4)
and concatenate the `results.csv` files before `analyze`. IOPS caps need cgroup `io.max` or a cloud volume limit.
Inside a container psutil reports host-wide CPU/RAM; rely on `proc_rss_mb` and `cgroup_mem_max_mb` there.

## Status and limitations

* Verified: DuckDB backend (smoke run, 72 runs, 0 inconsistencies, unit test).
* NOT verified in the authoring environment: PostgreSQL backend and Docker files. Expect to debug connection/COPY details once.
* Python threads share the GIL, so parallel streams in ETL scale less than in a JVM or multi-process engine; this is a property of the tested implementation, report it as such.
* The ETL dedup bitmap is O(max_id) RAM by design (realistic ETL state); change it if you want to test other designs.
* Synthetic data only; for the article also run TPC-DI (DIGen) and Pollock as planned, and publish scripts/configs for reproducibility.
* Smoke-run numbers are meaningless as results (tiny data, no limits).

## Simulated results (NOT real data)

`tools/simulate_results.py` generates `results_sim/results.csv` from a synthetic performance model
(rows tagged `backend=SIMULATED`, `tier=SIMULATED-...`). It exists only to illustrate tables/figures and to test the
analysis code (`PYTHONPATH=. python tools/simulate_results.py`). Never report these numbers as measurements.
