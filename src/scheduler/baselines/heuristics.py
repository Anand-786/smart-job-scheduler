"""Baseline scheduling heuristics. See CLAUDE.md §8.

Each policy is a callable `policy(engine) -> Job | None`: given the engine at a decision point,
return the next job to place now, or None to advance time. All policies act over the schedulable
(fitting) waiting set, so they respect the same constraints as the RL agent.
"""
from __future__ import annotations

import numpy as np

from ..sim.engine import Engine
from ..sim.job import Job


def random_policy(engine: Engine, rng: np.random.Generator) -> Job | None:
    fitting = engine.schedulable()
    return rng.choice(fitting) if fitting else None


def fcfs(engine: Engine) -> Job | None:
    """Smallest arrival_time among fitting jobs. (Looking past a blocked head = backfilling.)"""
    fitting = engine.schedulable()
    return min(fitting, key=lambda j: j.arrival_time) if fitting else None


def sjf(engine: Engine) -> Job | None:
    """Shortest job first — the hard baseline (optimal single-resource/known-duration)."""
    fitting = engine.schedulable()
    return min(fitting, key=lambda j: j.duration) if fitting else None


def packing(engine: Engine) -> Job | None:
    """Tetris-style: pick the job whose demand best aligns with current free capacity.

    TODO: score each fitting job by dot(demand, free) (or cosine); return the argmax.
    """
    raise NotImplementedError


def easy_backfill(engine: Engine) -> Job | None:
    """EASY backfill: FCFS order, but let a later job run now if it fits AND doesn't delay the
    reserved start of the current queue head. Strong HPC-standard baseline — beating it is a
    real result.

    TODO: compute the head job's earliest reserved start; allow a fitting later job only if it
    finishes before that reservation (or otherwise doesn't push the head back).
    """
    raise NotImplementedError


REGISTRY = {
    "random": random_policy,
    "fcfs": fcfs,
    "sjf": sjf,
    "packing": packing,
    "backfill": easy_backfill,
}
