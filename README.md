# Smart Job Scheduler with Reinforcement Learning 🧠⚙️

A 2-person project exploring **AI for systems**: teaching a reinforcement-learning agent to
schedule computing jobs on a simulated cluster better than the classic textbook scheduling
heuristics (FCFS, SJF, ...).

> **The whole thing in one line:** RL learns to schedule, and we show — with reproducible
> numbers — that it beats the classic algorithms on average job completion time.

---

## Why this is interesting

Classic schedulers are fixed rules, each blind to something:
- **FCFS** ignores resources → leaves the cluster half-idle rather than run a job out of order.
- **SJF** ignores resource packing and dependencies.
- None adapt to the actual workload.

Real scheduling is a multi-dimensional **packing + sequencing problem with dependencies and
uncertainty**. No single simple rule is good across all of it. RL can learn a custom policy that
balances backfilling, packing, and (later) critical-path awareness at once — and re-learn the
balance when the workload changes. (Analogy: heuristics are a fixed route to work; RL is a nav app
that learns the traffic.)

**Honest caveat (stated up front, on purpose):** with a *single* resource and *known* durations,
SJF is provably optimal — RL cannot beat it there. RL's edge shows up in the realistic regime:
**multiple resources, job dependencies, and uncertainty.** That is the regime we target. See
[`CLAUDE.md` §1](CLAUDE.md).

---

## What it does

1. A **discrete-event simulator** of a cluster (CPU + memory, a clock, job lifecycle).
2. A seeded **workload generator** (reproducible synthetic jobs).
3. **Baseline schedulers**: FCFS, SJF, random, packing, EASY-backfill.
4. A **Gymnasium environment** wrapping the simulator (`reset` / `step`).
5. A **PPO agent** (Stable-Baselines3): flat MLP → resource-grid **CNN** (DeepRM) → **GNN** (Decima, stretch).
6. An **evaluation harness**: run every scheduler on the same held-out workloads, compute metrics, make plots.

**Output:** a trained policy + a comparison table/plots of average completion time & slowdown
(RL vs FCFS/SJF/...), all reproducible.

---

## Project structure

See [`CLAUDE.md` §2](CLAUDE.md) for the full layout and the design brief. Top level:

```
src/scheduler/   sim · workload · baselines · envs · state · agents · train · eval · utils
configs/         YAML configs (no magic numbers in code)
scripts/         CLI entrypoints (run_baselines, train, evaluate)
tests/           pytest — simulator correctness is critical
results/         metrics/ + committed plots/
docs/            design notes + source PDFs
```

---

## Quickstart

```bash
# 1. Environment (Python 3.12 recommended)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Sanity-check the simulator + baselines (Stage 1)
python scripts/run_baselines.py --config configs/default.yaml

# 3. Train the RL agent (Stage 3/4)
python scripts/train.py --config configs/ppo_cnn.yaml

# 4. Evaluate everything on held-out seeds + make plots (Stage 5)
python scripts/evaluate.py --config configs/eval.yaml
```

Or with Docker (reproducible):

```bash
docker build -t smart-scheduler .
docker run --rm -v "$PWD/results:/app/results" smart-scheduler \
  python scripts/evaluate.py --config configs/eval.yaml
```

> Scripts and modules are scaffolded with clear TODOs — see [`PROGRESS.md`](PROGRESS.md) for status.

---

## Tech stack

Python 3.12 · PyTorch · **Gymnasium** · **Stable-Baselines3** (+ sb3-contrib MaskablePPO) ·
SimPy/custom DES · PyTorch Geometric (GNN, stretch) · NetworkX · Weights & Biases · matplotlib · Docker.

Exact pins in [`requirements.txt`](requirements.txt); rationale in [`CLAUDE.md` §3](CLAUDE.md).

---

## Definition of done (base project)

> Our PPO agent beats **FCFS and SJF** on **average job completion time**, tested on unseen seeded
> workloads, with reproducible plots in the repo.

Everything past that (GNN/DAG jobs, real Google/Alibaba traces, multi-objective reward) is bonus.

---

## How we split the work

The Gymnasium `step()` interface is the **contract** between us, so we work in parallel and mock
each other's side:
- **Systems side:** `sim/` + `workload/` + `baselines/`.
- **ML side:** `envs/` + `agents/` + `train/` + `eval/`.

---

## Documentation

- [`CLAUDE.md`](CLAUDE.md) — the full research-backed design brief (read this before coding).
- [`PROGRESS.md`](PROGRESS.md) — running log; update every work session.
