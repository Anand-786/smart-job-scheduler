"""Job model and lifecycle. See CLAUDE.md §4."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class JobState(Enum):
    PENDING = "pending"      # not yet arrived
    WAITING = "waiting"      # arrived, in queue
    RUNNING = "running"      # resources booked, counting down
    COMPLETED = "completed"


@dataclass
class Job:
    """A job with a constant (rectangular) resource profile held for its whole duration."""

    job_id: int
    arrival_time: float
    duration: float
    resource_vector: np.ndarray            # demand per resource, e.g. [cpu, mem]

    # Filled in by the simulator over the job's lifecycle:
    start_time: float | None = None
    finish_time: float | None = None
    state: JobState = JobState.PENDING

    @property
    def completion_time(self) -> float:
        """Turnaround / flow time = finish - arrival. Requires the job to be COMPLETED."""
        assert self.finish_time is not None, "job not finished"
        return self.finish_time - self.arrival_time

    @property
    def wait_time(self) -> float:
        assert self.start_time is not None, "job not started"
        return self.start_time - self.arrival_time

    @property
    def slowdown(self) -> float:
        """DeepRM primary metric. Clamp duration to avoid blow-up on tiny jobs (CLAUDE.md §9)."""
        return self.completion_time / max(self.duration, 1.0)
