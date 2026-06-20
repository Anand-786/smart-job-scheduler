"""State representations. See CLAUDE.md §6.

Two builders share one interface so the env can switch via cfg['env']['state']:
  - build_flat(engine, cfg)  -> 1D vector  (Stage 3, MLP)
  - build_grid(engine, cfg)  -> (C, H, W)  (Stage 4, CNN / DeepRM)
plus build_observation_space(cfg) to declare the gymnasium space.
"""
from __future__ import annotations

import numpy as np
from gymnasium import spaces

from ..sim.engine import Engine


def build_observation_space(cfg: dict) -> spaces.Space:
    """TODO: return spaces.Box matching the chosen state mode.
    flat: shape (D,) ; grid: shape (channels, T, capacity) channels-first for SB3 CNN.
    """
    raise NotImplementedError


def build_flat(engine: Engine, cfg: dict) -> np.ndarray:
    """Concatenate per-visible-job [cpu, mem, duration, wait] + free-resource vector
    + backlog count + clock. TODO."""
    raise NotImplementedError


def build_grid(engine: Engine, cfg: dict) -> np.ndarray:
    """DeepRM resource-grid image.

    Channels = d cluster images (free/booked over T x capacity) + M job-slot images per resource
    + a backlog summary. Anchor each job's profile block at the top of the horizon. Channels-first.
    TODO.
    """
    raise NotImplementedError
