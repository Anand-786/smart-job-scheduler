"""Scheduling metrics. See CLAUDE.md §9. All derived from per-job arrival/start/finish."""
from __future__ import annotations

import numpy as np

from ..sim.job import Job


def compute_metrics(jobs: list[Job], capacity: np.ndarray, horizon: float) -> dict:
    """Return the standard metric dict for a finished episode.

    Lead metrics: avg_completion_time, avg_slowdown. Secondary: p95_slowdown, avg_wait,
    utilization (per-resource), makespan. Report distributions, not just means.
    """
    completion = np.array([j.completion_time for j in jobs])
    slowdown = np.array([j.slowdown for j in jobs])
    wait = np.array([j.wait_time for j in jobs])
    makespan = max(j.finish_time for j in jobs) - min(j.arrival_time for j in jobs)
    # TODO: utilization = time-weighted integral of used capacity / (capacity * horizon).
    return {
        "avg_completion_time": float(completion.mean()),
        "avg_slowdown": float(slowdown.mean()),
        "p95_slowdown": float(np.percentile(slowdown, 95)),
        "avg_wait": float(wait.mean()),
        "makespan": float(makespan),
        # "utilization": ...,  # TODO
    }
