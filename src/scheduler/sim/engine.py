"""Discrete-event simulation engine.

Custom heapq event loop (preferred over SimPy — CLAUDE.md §4). One scheduling DECISION at a
time: the engine surfaces a decision point, a policy picks a job to place (or no-op), and the
clock advances to the next event only when nothing more is placed.

This engine is shared by the baselines (which drive it with a heuristic policy) and the Gym env
(which drives it with the agent). Keep the decision-point contract identical for both.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np

from .cluster import Cluster
from .job import Job, JobState

NO_OP = -1  # action meaning "advance time / place nothing more this instant"


@dataclass(order=True)
class _Event:
    time: float
    kind: str = field(compare=False)   # "arrival" | "completion"
    job: Job = field(compare=False)


class Engine:
    def __init__(self, capacity: np.ndarray, jobs: list[Job]):
        self.cluster = Cluster(capacity)
        self.all_jobs = jobs
        self.now = 0.0
        self.waiting: list[Job] = []
        self.completed: list[Job] = []
        self._events: list[_Event] = []
        for j in jobs:
            heapq.heappush(self._events, _Event(j.arrival_time, "arrival", j))

    # --- decision-point loop -------------------------------------------------
    def advance_to_next_decision(self) -> bool:
        """Pop events until resources free up / jobs arrive and a decision is possible.

        Returns False when the simulation is finished (all jobs completed).
        TODO: process events at the current time, move arrivals to WAITING, release completed
        jobs. Stop when there is at least one waiting job that fits, or end when nothing is left.
        """
        raise NotImplementedError

    def schedulable(self) -> list[Job]:
        """Waiting jobs that currently fit in free capacity."""
        return [j for j in self.waiting if self.cluster.fits(j)]

    def place(self, job: Job) -> None:
        """Book a job now and schedule its completion event. Does NOT advance the clock."""
        job.start_time = self.now
        job.state = JobState.RUNNING
        self.cluster.book(job)
        self.waiting.remove(job)
        heapq.heappush(self._events, _Event(self.now + job.duration, "completion", job))

    @property
    def done(self) -> bool:
        return len(self.completed) == len(self.all_jobs)

    def run(self, policy) -> list[Job]:
        """Drive the sim to completion with a heuristic `policy(engine) -> Job | None`.

        Used by the baselines. TODO: loop advance_to_next_decision(); repeatedly ask the policy
        for a job to place (place it without advancing) until it returns None / nothing fits.
        """
        raise NotImplementedError
