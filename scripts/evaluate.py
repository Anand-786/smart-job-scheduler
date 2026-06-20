"""Evaluation harness (Stage 5): run ALL schedulers on the SAME held-out seeds, compute
metrics, dump CSV + plots. The paired comparison that produces the headline result.

Usage: python scripts/evaluate.py --config configs/eval.yaml
"""
from __future__ import annotations

import argparse

from scheduler.utils.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)

    # TODO:
    #   load RL model (cfg['eval']['rl_model_path'])
    #   for seed in cfg['eval']['held_out_seeds']:        # FROZEN, never trained on
    #       jobs = generate_workload(cfg['workload'], seed)
    #       for sched in cfg['eval']['schedulers']:
    #           run on a fresh copy of `jobs`, compute_metrics, collect
    #   aggregate mean +/- std across seeds; write CSV; plot bars + CDFs to results/plots/
    print("Eval schedulers:", cfg["eval"]["schedulers"])
    print("Held-out seeds:", cfg["eval"]["held_out_seeds"])
    print("TODO: wire eval harness + plots.")


if __name__ == "__main__":
    main()
