"""Simulator correctness tests. CLAUDE.md §4/§13: unit-test tiny hand-computed traces
BEFORE touching RL — a sim bug invalidates every downstream result.

This includes the worked example from the project brief (docs/) as a golden test.
"""
import numpy as np
import pytest

from scheduler.sim.cluster import Cluster
from scheduler.sim.job import Job, JobState


def test_cluster_book_release_invariant():
    c = Cluster(np.array([10.0, 10.0]))
    j = Job(job_id=0, arrival_time=0, duration=4, resource_vector=np.array([6.0, 0.0]))
    assert c.fits(j)
    c.book(j)
    assert np.allclose(c.free, [4.0, 10.0])
    c.release(j)
    assert np.allclose(c.free, [10.0, 10.0])


def test_does_not_fit():
    c = Cluster(np.array([10.0, 10.0]))
    big = Job(0, 0, 1, np.array([11.0, 0.0]))
    assert not c.fits(big)


@pytest.mark.skip(reason="enable once Engine.run is implemented (Stage 1)")
def test_fcfs_worked_example():
    """Brief's worked example (1 machine, 10 CPU): J1(6,4), J2(6,1), J3(4,1) all at t=0.
    FCFS strict order -> avg completion time = (4 + 5 + 5) / 3 = 4.67.
    A backfilling policy -> (1 + 4 + 5) / 3 = 3.33.
    """
    # TODO: build engine with these 3 jobs, run fcfs, assert avg completion ~= 4.67.
    ...
