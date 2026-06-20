"""Cluster resource bookkeeping. See CLAUDE.md §4 — assert invariants every event."""
from __future__ import annotations

import numpy as np

from .job import Job


class Cluster:
    """Tracks free capacity. The 'physics': book resources on start, free them on finish."""

    def __init__(self, capacity: np.ndarray):
        self.capacity = np.asarray(capacity, dtype=float)
        self.free = self.capacity.copy()
        self._running: list[Job] = []

    def fits(self, job: Job) -> bool:
        return bool(np.all(job.resource_vector <= self.free))

    def book(self, job: Job) -> None:
        assert self.fits(job), f"job {job.job_id} does not fit"
        self.free -= job.resource_vector
        self._running.append(job)
        self._check_invariant()

    def release(self, job: Job) -> None:
        self.free += job.resource_vector
        self._running.remove(job)
        self._check_invariant()

    @property
    def utilization(self) -> np.ndarray:
        """Instantaneous fraction of each resource in use."""
        return 1.0 - self.free / self.capacity

    def _check_invariant(self) -> None:
        # The cheapest, highest-value bug-catcher in the whole project (CLAUDE.md §4).
        assert np.all(self.free >= -1e-9) and np.all(self.free <= self.capacity + 1e-9), \
            f"capacity invariant violated: free={self.free}, cap={self.capacity}"
        used = sum((j.resource_vector for j in self._running), start=np.zeros_like(self.capacity))
        assert np.allclose(self.free, self.capacity - used), "free != capacity - sum(running)"
