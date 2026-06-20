"""Gymnasium environment wrapping the simulator. THE CONTRACT between collaborators (CLAUDE.md §5).

Action space: Discrete(M + 1). Actions 0..M-1 schedule the i-th visible waiting job now;
action M = no-op / advance time. Reward derived from the metric (CLAUDE.md §7).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..sim.engine import Engine
from ..workload.generator import generate_workload


class SchedulerEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.M = cfg["env"]["window_size"]
        self.T = cfg["env"]["time_horizon"]
        self.state_mode = cfg["env"]["state"]          # "flat" | "grid"

        # Action: schedule one of M visible jobs, or no-op (index M).
        self.action_space = spaces.Discrete(self.M + 1)

        # Observation: flat vector (MLP) or resource-grid image (CNN). See state/ builders.
        # TODO: set self.observation_space from state.build_observation_space(cfg).
        self.observation_space = None  # placeholder — fill from state/ module

        self.engine: Engine | None = None

    # --- Gym API -------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        jobs = generate_workload(self.cfg["workload"], seed=seed if seed is not None
                                 else self.cfg["workload"]["seed"])
        self.engine = Engine(np.asarray(self.cfg["cluster"]["resources"]), jobs)
        # TODO: advance to first decision point, build obs.
        raise NotImplementedError

    def step(self, action: int):
        """Returns (obs, reward, terminated, truncated, info).

        terminated = all jobs drained; truncated = hit max_episode_steps. Keep them DISTINCT
        (CLAUDE.md §3). Pay the reward only on time-advance, over all in-system jobs (CLAUDE.md §7).
        info should carry running scheduling metrics for logging.

        TODO:
          - if action < M: map to the i-th visible waiting job; if valid, engine.place() (no clock
            advance); else treat as masked/invalid.
          - if action == M (no-op): engine.advance_to_next_decision(); accrue reward over elapsed.
          - build next obs; set terminated/truncated; populate info with metrics.
        """
        raise NotImplementedError

    # --- Action masking (MaskablePPO) ----------------------------------------
    def action_masks(self) -> np.ndarray:
        """Bool array length M+1; True = valid. Mask non-fitting/empty slots. NEVER mask the
        no-op (index M) — that would let the env deadlock (CLAUDE.md §5).
        Implemented as a method (not the ActionMasker wrapper) so it pickles for SubprocVecEnv.
        """
        raise NotImplementedError
