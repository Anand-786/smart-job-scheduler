"""Stage 1 sanity: run heuristic baselines on seeded workloads, print metrics.

Usage: python scripts/run_baselines.py --config configs/default.yaml
"""
from __future__ import annotations

import argparse

from scheduler.baselines.heuristics import REGISTRY
from scheduler.utils.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)

    # TODO:
    #   for seed in cfg['eval']['held_out_seeds']:
    #       jobs = generate_workload(cfg['workload'], seed)
    #       for name, policy in REGISTRY.items():
    #           engine = Engine(cfg['cluster']['resources'], copy_of(jobs))
    #           finished = engine.run(policy)
    #           print(name, compute_metrics(finished, ...))
    print("Loaded config:", cfg.get("cluster"))
    print("Baselines available:", list(REGISTRY))
    print("TODO: wire up engine + workload + metrics (Stage 1).")


if __name__ == "__main__":
    main()
