"""Background resource sampler (psutil). Collects time series, not single values."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pandas as pd
import psutil


def _cgroup_mem_mb():
    for p in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        try:
            return int(Path(p).read_text()) / 2**20
        except Exception:
            continue
    return float("nan")


class ResourceMonitor:
    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.rows: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._proc = psutil.Process(os.getpid())

    def start(self):
        psutil.cpu_percent(None)
        self._io0 = psutil.disk_io_counters()
        self._t0 = time.perf_counter()
        self._thread.start()

    def _sample(self):
        io = psutil.disk_io_counters()
        times = psutil.cpu_times_percent(None)
        self.rows.append({
            "t": time.perf_counter() - self._t0,
            "cpu_pct": psutil.cpu_percent(None),
            "mem_pct": psutil.virtual_memory().percent,
            "swap_pct": psutil.swap_memory().percent,
            "iowait_pct": getattr(times, "iowait", 0.0),
            "disk_read_mb": ((io.read_bytes - self._io0.read_bytes) / 2**20) if io else 0.0,
            "disk_write_mb": ((io.write_bytes - self._io0.write_bytes) / 2**20) if io else 0.0,
            "proc_rss_mb": self._proc.memory_info().rss / 2**20,
            "cgroup_mem_mb": _cgroup_mem_mb(),
        })

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def stop(self) -> pd.DataFrame:
        self._stop.set()
        self._thread.join()
        self._sample()
        return pd.DataFrame(self.rows)


def summarize(ts: pd.DataFrame) -> dict:
    return {
        "cpu_mean": ts.cpu_pct.mean(), "cpu_max": ts.cpu_pct.max(),
        "mem_mean": ts.mem_pct.mean(), "mem_max": ts.mem_pct.max(),
        "swap_max": ts.swap_pct.max(), "iowait_mean": ts.iowait_pct.mean(),
        "disk_read_mb": ts.disk_read_mb.iloc[-1], "disk_write_mb": ts.disk_write_mb.iloc[-1],
        "rss_max_mb": ts.proc_rss_mb.max(), "cgroup_mem_max_mb": ts.cgroup_mem_mb.max(),
    }
