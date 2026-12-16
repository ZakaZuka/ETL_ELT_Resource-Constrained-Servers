import argparse

from . import analyze, benchmark, plots


def main():
    ap = argparse.ArgumentParser(prog="etlbench")
    ap.add_argument("command", choices=["generate", "run", "analyze", "plot", "all"])
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = benchmark.load_cfg(a.config)
    if a.command in ("generate", "all"):
        benchmark.generate_all(cfg)
    if a.command in ("run", "all"):
        benchmark.run_all(cfg)
    if a.command in ("analyze", "all"):
        analyze.analyze(cfg)
    if a.command in ("plot", "all"):
        plots.plot_all(cfg)


if __name__ == "__main__":
    main()
