"""Plots: median metric vs a factor, with IQR band, one line per architecture."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .analyze import FACTORS, GROUP

PLOT_METRICS = {
    "throughput_rows_s": "Throughput, rows/s",
    "t_raw_available_s": "Time to raw availability, s",
    "t_e2e_s": "End-to-end latency, s",
    "cpu_mean": "Mean CPU, %",
    "mem_max": "Peak RAM, %",
    "ci": "Contention index (CI)",
}


def plot_all(cfg: dict) -> None:
    out = Path(cfg["paths"]["results"])
    df = pd.read_csv(out / "results.csv")
    df = df[df.error.isna()]
    pdir = out / "plots"; pdir.mkdir(exist_ok=True)
    for factor in FACTORS:
        if df[factor].nunique() < 2:
            continue
        others = [c for c in GROUP if c not in (factor, "dataset")]
        for key, g in df.groupby(others):
            tag = "_".join(str(k) for k in key).replace("/", "-")
            for metric, label in PLOT_METRICS.items():
                if g[metric].isna().all():
                    continue
                fig, ax = plt.subplots(figsize=(6, 4))
                for arch, ga in g.groupby("architecture"):
                    st = ga.groupby(factor)[metric].agg(["median", lambda x: x.quantile(.25), lambda x: x.quantile(.75)])
                    st.columns = ["med", "q25", "q75"]
                    ax.plot(st.index, st.med, marker="o", label=arch)
                    ax.fill_between(st.index, st.q25, st.q75, alpha=0.15)
                ax.set_xlabel(factor); ax.set_ylabel(label); ax.grid(alpha=.3); ax.legend()
                ax.set_title(f"{metric} vs {factor}", fontsize=9)
                fig.tight_layout()
                fig.savefig(pdir / f"{metric}__vs_{factor}__{tag}.png", dpi=150)
                plt.close(fig)
    print(f"plots saved to {pdir}")
