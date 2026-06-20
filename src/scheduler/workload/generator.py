"""Seeded synthetic workload generator. See CLAUDE.md §11 — workload RNG is a SEPARATE
stream from the agent's exploration RNG, so the two can be varied independently.
"""
from __future__ import annotations

import numpy as np

from ..sim.job import Job


def generate_workload(cfg: dict, seed: int) -> list[Job]:
    """Generate a reproducible list of Jobs from a config dict and a seed.

    cfg is the `workload:` block of a YAML config (see configs/default.yaml).

    TODO:
      - rng = np.random.default_rng(seed)   # dedicated stream
      - sample arrival times (poisson process at cfg['arrival_rate'], or all-at-start)
      - sample durations from the bimodal short/long mix
      - sample per-resource demands from cfg['demand'] ranges
      - return jobs sorted by arrival_time, with sequential job_ids
    """
    raise NotImplementedError
