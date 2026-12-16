"""Correctness: ETL, ELT and Hybrid must produce identical target content (DuckDB, tiny data)."""
import pandas as pd

from etlbench import analyze, benchmark


def test_architectures_are_equivalent(tmp_path):
    cfg = {
        "backend": "duckdb", "duckdb": {"path": ":memory:"}, "hardware_tier": "test",
        "paths": {"data": str(tmp_path / "d"), "results": str(tmp_path / "r")},
        "chunk_size": 5000, "scenarios": ["A", "B", "C"], "architectures": ["ETL", "ELT", "HYBRID"],
        "parallelism": [1, 3], "repetitions": 1, "monitor_interval": 0.1, "save_timeseries": False,
        "datasets": [{"name": "t", "rows": 20000, "noise_ratio": 0.4}],
        "concurrent": {"history_rows": 5000, "baseline_queries": 2, "think_time": 0.01},
    }
    benchmark.generate_all(cfg)
    out = benchmark.run_all(cfg)
    df = pd.read_csv(out)
    assert df.error.isna().all()
    rep = analyze.consistency(df, tmp_path / "r")
    assert rep.consistent.all()
    for sc, g in df.groupby("scenario"):
        assert g.rows_out.nunique() == 1
