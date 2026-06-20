"""Train the PPO agent. Stage 3 (MLP) / Stage 4 (CNN + MaskablePPO).

Usage: python scripts/train.py --config configs/ppo_cnn.yaml
"""
from __future__ import annotations

import argparse

from scheduler.utils.config import load_config
from scheduler.utils.seeding import seed_everything


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ppo_cnn.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)

    # TODO (per training seed in cfg['train']['seeds']):
    #   seed_everything(seed)
    #   env = make_vec_env(SchedulerEnv(cfg)) [+ ActionMasker / action_masks for MaskablePPO]
    #   policy_kwargs = dict(features_extractor_class=DeepRMExtractor, ...) for CNN
    #   model = MaskablePPO(cfg.policy, env, **cfg.ppo, policy_kwargs=policy_kwargs,
    #                       tensorboard_log=..., verbose=1)
    #   model.learn(total_timesteps, callback=[WandbCallback(), EvalCallback(held_out)])
    #   model.save(results/models/...)
    print("Train config loaded. algo=", cfg["ppo"]["algo"], "state=", cfg["env"]["state"])
    print("TODO: wire SB3 / MaskablePPO training loop.")


if __name__ == "__main__":
    main()
