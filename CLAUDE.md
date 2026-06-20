# CLAUDE.md — Smart Job Scheduler with Reinforcement Learning

This file is the working brief and source of truth for the project. It is written for
both human collaborators and AI assistants. Read it before writing code.

---

## 0. What we are building (in one paragraph)

A discrete-event **cluster scheduler simulator**, wrapped in a **Gymnasium** environment,
and a **PPO** agent (Stable-Baselines3) that learns a scheduling policy. We compare the
learned policy against classic heuristics (FCFS, SJF, random, packing, backfill) on
**average job completion time** and **average slowdown**, on held-out seeded workloads.
The base model encodes cluster state as a resource-grid "image" read by a **CNN**
(DeepRM design). The stretch goal encodes jobs as **DAGs** read by a **GNN** (Decima design).

**Definition of done (base project):** PPO beats FCFS and SJF on average completion time on
unseen seeded workloads, with reproducible plots committed to the repo.

---

## 1. ⚠️ The single most important design decision (read this first)

**On a single resource with known durations and no dependencies, SJF/SRTF is provably
optimal for mean completion time / mean slowdown. RL cannot beat it there — only tie it,
after far more effort.**

RL's edge appears *only* in regimes where the heuristics are blind:
- **(a) Multi-resource packing** (CPU + memory): packing is a bin-packing problem; greedy
  rules leave resources idle. ← easiest honest win.
- **(b) Unknown / stochastic durations**: the agent must learn to estimate, SJF cannot.
- **(c) Job dependencies (DAGs)**: critical-path reasoning — Decima's regime.

**Action item, week 1:** lock the workload regime to **multi-resource (CPU + memory)** so an
RL win is actually possible. The most common way these projects end with "no result" is
choosing a single-resource known-duration regime where SJF is optimal. Say this caveat out
loud in the README — it makes the project look smarter, not weaker.

A stronger, more convincing baseline to beat than plain FCFS is **EASY-backfill** and a
**Tetris/packing** heuristic. Beating those is a real result; beating only FCFS is weak.

---

## 2. Repository layout

```
smart-job-scheduler/
├── CLAUDE.md            # this file — the brief
├── README.md           # public-facing overview + how to run
├── PROGRESS.md         # running log; update every work session
├── requirements.txt    # pinned deps
├── pyproject.toml       # package metadata + tooling config
├── Dockerfile          # reproducible environment
├── .gitignore
├── configs/            # YAML configs (workload, env, ppo, eval) — no magic numbers in code
├── data/               # real traces (Google/Alibaba) — stretch; gitignored
├── docs/               # design notes, the two source PDFs, writeup
├── notebooks/          # exploration + plotting scratch
├── results/
│   ├── metrics/        # CSV/JSON metric dumps per run
│   └── plots/          # committed figures for the report
├── scripts/            # CLI entrypoints (run_baselines, train, evaluate)
├── tests/              # pytest — sim correctness is critical
└── src/scheduler/
    ├── sim/            # discrete-event engine: cluster, job, event loop
    ├── workload/       # seeded job generator
    ├── baselines/      # FCFS, SJF, SRTF, random, packing, backfill
    ├── envs/           # Gymnasium wrapper (reset/step, obs/action/reward)
    ├── state/          # state representations (flat vector, resource-grid image)
    ├── agents/         # policy networks (MLP, CNN extractor, later GNN)
    ├── train/          # PPO training loop + callbacks (W&B)
    ├── eval/           # evaluation harness + metrics + plots
    └── utils/          # seeding, config loading, logging
```

**The contract between the two collaborators is the Gymnasium `step()` interface** (§5). One
person owns `sim/ + workload/ + baselines/` (systems side); the other owns
`envs/ + agents/ + train/ + eval/` (ML side). Mock the other side against the obs/action/reward
spec and work in parallel.

---

## 3. Tech stack & pinned versions (confirmed current as of June 2026)

Use **Python 3.12** (sweet spot — best wheel coverage; avoid 3.13/3.14, transitive wheels lag).

| Package | Pin | Notes |
|---|---|---|
| gymnasium | `==1.3.*` | Farama fork. Env interface. |
| stable-baselines3 | `==2.9.*` | PPO. v2+ is Gymnasium-native, NumPy 2 OK (needs torch ≥2.3). |
| sb3-contrib | `==2.9.*` | **MaskablePPO** for invalid-action masking. Keep same minor as SB3. |
| torch | `>=2.3` | 2.12.x current; any ≥2.3 fine for the NumPy-2 path. |
| simpy | `==4.1.*` | Optional — see §4, we lean toward a custom heapq loop. |
| torch-geometric | `==2.8.*` | GNN, stretch only. Match torch/CUDA build. |
| wandb | `==0.27.*` | Experiment tracking; use `wandb.integration.sb3.WandbCallback`. |
| networkx | latest | Build/visualize DAGs (stretch). |
| matplotlib | latest | Plots. |
| numpy | `>=1.26` | 2.x OK with the stack above. |

### Gymnasium API gotchas (these break envs if wrong)
- Import `gymnasium as gym`, **not** `gym`. SB3 v2+ rejects legacy Gym envs.
- **5-tuple step:** `obs, reward, terminated, truncated, info = env.step(action)`. `done` is gone.
  `terminated` = episode reached a terminal state (all jobs drained); `truncated` = hit horizon cap.
  **Bug to avoid:** only `terminated` should zero the value bootstrap. Treating `truncated` as
  terminal corrupts value targets (the outstanding work is artificially "forgiven").
- **reset:** `obs, info = env.reset(seed=None, options=None)` — 2-tuple, must accept `seed`.
- Validate with `from stable_baselines3.common.env_checker import check_env`.
- Spaces: `spaces.Box` for the stacked image, or `spaces.Dict` (image + backlog vector) with
  `MultiInputPolicy`. SB3 CNN expects **channels-first** `(C, H, W)`.

---

## 4. Simulator design (`sim/`)

### Job model
`Job(job_id, arrival_time, duration, resource_vector)` where `resource_vector = [cpu, mem]`
is the **constant** demand held for the whole run (DeepRM rectangular-profile assumption).
Cluster capacity `C = [cpu_total, mem_total]`. A job is *schedulable* iff demand ≤ free capacity.
Record three timestamps: `arrival_time`, `start_time`, `finish_time` — every metric derives from these.

### Lifecycle
`PENDING` (not yet arrived) → `WAITING` (queued) → `RUNNING` (booked, counting down) → `COMPLETED`.
DeepRM also distinguishes a visible window of the first `M` waiting jobs from an overflow
**backlog** summarized as a count (keeps state size fixed regardless of queue length).

### Booking / freeing (assert invariants!)
- Book at start: `free -= demand`; schedule a completion event at `t + duration`.
- Free at completion: `free += demand`; move to COMPLETED.
- **Assert every event:** `0 <= free <= C` componentwise and `free == C - sum(running demands)`.
  A large fraction of sim bugs are caught here. A util-counting or double-free bug can make RL
  look great or terrible — these asserts protect every downstream result.

### Stepping model — **decouple `env.step` from the sim clock** (load-bearing)
One `env.step(action)` = **one scheduling decision**, NOT one time unit.
- If the agent picks "place job j" and it fits → book it, **do not advance the clock**, immediately
  re-query so it can place more jobs at the same instant (multiple placements per tick).
- Advance time (jump to the next event: arrival or completion) only when the agent emits **no-op**
  / nothing more fits. Reward is attributed over the elapsed interval.

This is the cleanest MDP (and what Decima does). Prefer a **custom event loop** with a
`heapq` priority queue of `(time, event_type, job)` over SimPy: SimPy's coroutine/generator
inversion-of-control fights the "pause and ask the agent" point. Keep SimPy in reserve for
richer queueing semantics later.

### Decision points
A decision point occurs whenever the schedule could change: a job arrives, a job completes
(frees resources), or the agent just placed a job and might place another.

---

## 5. The Gym contract (`envs/`) — the interface between collaborators

- **`reset(seed)`** → `(obs, info)`: load a fresh seeded workload, return initial state.
- **`step(action)`** → `(obs, reward, terminated, truncated, info)`.
- **Action space:** `Discrete(M + 1)`. Actions `0..M-1` = "schedule the i-th visible waiting job
  now"; action `M` = **no-op / advance time**. Never mask out the no-op (deadlock risk).
- **Observation:** stage it up (see §6) — flat vector first, resource-grid image for the CNN.
- **`info`** should carry the per-episode scheduling metrics (slowdown, completion time, util) so
  the eval harness and W&B can log the *real* metric, not just reward.
- **Action masking:** expose `valid_action_mask()` / `action_masks()` returning a bool array
  (True = valid). Mask jobs that don't fit and empty slots. Use **MaskablePPO** (sb3-contrib).
  With `SubprocVecEnv` you cannot use the `ActionMasker` wrapper — implement `action_masks()`
  directly on the env so it pickles across processes.

---

## 6. State representations (`state/`) — build in three stages

1. **Flat vector → MLP** (Stage 3): just prove the pipeline learns. Concatenate per-visible-job
   `[cpu, mem, duration, wait]` + free-resource vector + backlog count + clock.
2. **Resource-grid image → CNN** (Stage 4, the real base = DeepRM):
   - **Cluster image** per resource: grid `[T_horizon × C_capacity]`, 1 = allocated, 0 = free.
     With `d` resources → `d` cluster images.
   - **Job-slot images:** for each of the first `M` waiting jobs, `d` images `[T × C]` showing its
     resource profile (a solid block: width = demand, height = duration, anchored at top).
   - **Backlog:** count of jobs beyond the window, rendered as a small fixed image/scalar.
   - Stack as channels `(C=d·(1+M)+backlog, H=T, W=capacity)`, channels-first for SB3's CNN.
   Reference dims: `T ≈ 20`, `M ≈ 10`, `d = 2`.
3. **DAG → GNN** (Stage 6, Decima, stretch): per-node embeddings via leaf→root message passing
   (two reusable nonlinear transforms f, g), per-job embedding, global embedding. Two-level action
   (which node + parallelism limit), mask non-frontier nodes. Likely a custom PyG policy outside
   SB3's stock PPO.

### Custom CNN feature extractor (SB3 canonical pattern)
```python
import torch as th, torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class DeepRMExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Box, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        n_in = observation_space.shape[0]                      # channels
        self.cnn = nn.Sequential(
            nn.Conv2d(n_in, 32, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 1, 1),  nn.ReLU(), nn.Flatten())
        with th.no_grad():                                     # infer flat dim from a sample
            n_flat = self.cnn(th.as_tensor(observation_space.sample()[None]).float()).shape[1]
        self.linear = nn.Sequential(nn.Linear(n_flat, features_dim), nn.ReLU())
    def forward(self, x):
        return self.linear(self.cnn(x))
# policy_kwargs = dict(features_extractor_class=DeepRMExtractor,
#                      features_extractor_kwargs=dict(features_dim=128),
#                      net_arch=dict(pi=[64,64], vf=[64,64]))
```
Use the `th.no_grad()` sample trick to infer the flattened dim — never hardcode it.

---

## 7. Reward (`envs/`) — the most important design choice

**Derive the reward from the metric, don't guess it.** To minimize **average slowdown**, give at
each *time advance*:

```
r(t) = - Σ_{j in system} (1 / max(duration_j, 1))     # running + waiting + backlog
```

The episodic sum telescopes to negative cumulative slowdown → maximizing return ≡ minimizing
average slowdown. For **average completion time** instead, use `r(t) = -(#jobs in system)`.

### Reward bugs that kill projects
- **Penalize ALL in-system jobs** (running + waiting + backlog). Penalizing only running jobs
  incentivizes starving the queue.
- **Pay the penalty per time-advance, not per schedule-action.** Because multiple jobs are placed
  per tick, paying per action makes reward depend on how many happened to fit, not on elapsed time.
- **Dense, not sparse.** Terminal-only reward → broken credit assignment. The per-step penalty is
  dense by construction.
- **terminated vs truncated** (see §3) — don't forgive outstanding work on truncation.
- **Scale to ~O(1).** Under high load `Σ 1/T` gets large; normalize (e.g. by capacity or expected
  job count) so PPO value/advantage targets stay well-conditioned. Log the **raw unnormalized**
  metric to W&B separately from the (possibly normalized) training reward.
- **No ad-hoc completion bonuses** on top of the penalty — invites reward hacking (rushing
  low-value jobs).
- **Variance reduction (DeepRM/Decima):** workload-arrival variance dwarfs policy variance. Use an
  **input-dependent / time-based baseline** — average return across multiple rollouts of the
  *same* arrival seed, subtracted per timestep. Critical for the GNN phase; helpful earlier.

---

## 8. Baselines (`baselines/`) — implement correctly

All baselines act at the same decision points, respect the same fit constraint, operate over the
WAITING set:
- **FCFS**: smallest `arrival_time` that fits. Document whether you look past a blocked head
  (looking past = already backfilling).
- **SJF**: smallest `duration` among fitting jobs. Non-preemptive. The hard baseline (optimal
  single-resource/known-duration).
- **SRTF**: preemptive SJF — only if the sim supports preemption (adds checkpoint/resume).
- **Random**: uniform over fitting jobs. RL must crush this immediately or something is broken.
- **Tetris/packing**: score by alignment (dot/cosine) of demand vs free capacity. The honest
  multi-resource competitor.
- **EASY-backfill**: keep FCFS order but let a later job run now if it fits and doesn't delay the
  reserved start of the queue head. Strong HPC-standard baseline; beating it is a real result.

---

## 9. Metrics (`eval/`)

Per job: `completion_time = finish - arrival`; `wait = start - arrival`;
`slowdown = completion_time / max(duration, 1)` (≥ 1; clamp to avoid blow-up on tiny jobs).
- **Lead with average slowdown (DeepRM primary) + average completion time.**
- Secondary/sanity: per-resource **utilization** `∫ used dt / (C·T)`, **makespan**, **avg wait**.
- Report **distributions / CDFs and p95**, not just means — RL often improves the mean while
  hurting the tail. A mean-only table hides that.
- Every scheduler runs on the **identical fixed eval workload set** (paired comparison).

---

## 10. PPO training (`train/`)

Start from SB3 defaults (a sane baseline): `lr=3e-4, n_steps=2048, batch=64, n_epochs=10,
γ=0.99, gae_λ=0.95, clip=0.2, ent_coef≈0.01`. Follow "the 37 implementation details of PPO":
normalize advantages per-minibatch, normalize observations (`VecNormalize` — but log raw metrics
separately), value-loss clipping, global grad-norm clip 0.5, orthogonal init, entropy bonus to
avoid early collapse. Watch `explained_variance`, `entropy`, `approx_kl`. **Don't hand-roll PPO** —
use SB3 / MaskablePPO.

---

## 11. Reproducibility & hygiene (`utils/`, `configs/`)

- Seed `random`, `np.random`, `torch.manual_seed`/`cuda.manual_seed_all`, `env.reset(seed=)`.
  `torch.use_deterministic_algorithms(True)`, set `PYTHONHASHSEED`.
- **Separate RNG streams** for workload generation vs agent exploration — never share, or you
  can't vary one independently.
- **Frozen, disjoint held-out eval seeds**, fixed before any tuning. **Never evaluate on training
  seeds (leakage = the #1 silent killer).**
- Report **mean ± std (or IQR) across ≥5 seeds** — single-seed RL numbers are noise.
- All hyperparameters in `configs/*.yaml` (no magic numbers in code). Log resolved config + git
  SHA + checkpoints as W&B artifacts.
- **Determinism check:** same seed + config → identical curves. If not, hidden nondeterminism
  (dict/set ordering, GPU) — fix before trusting comparisons.
- Pin versions, one Dockerfile, so both machines + the grader reproduce exactly.

---

## 12. Development stages (each testable, builds on the last)

| Stage | Deliverable | Done when |
|---|---|---|
| 0 Setup | Repo, env, obs/action/reward contract | Both run the empty skeleton |
| 1 Sim + baselines | Custom DES + FCFS/SJF, print avg completion time | Baselines give real numbers |
| 2 Gym wrapper | `reset`/`step`, obs/action/reward, `check_env` passes | PPO can attach |
| 3 First RL (MLP) | SB3 PPO on flat state | Agent beats random |
| 4 Base model (CNN) | Resource-grid + CNN extractor + MaskablePPO, tune | Agent beats FCFS **and** SJF |
| 5 Evaluate + writeup | All schedulers on held-out seeds, plots, mean±std | Results documented + reproducible |
| 6 Stretch | DAG + GNN (Decima), real traces, multi-objective | Bonus |

---

## 13. Pitfalls checklist (the ways this project actually fails)

1. **Chose a regime where SJF is optimal** → RL can't win. Lock multi-resource in week 1. (§1)
2. **Eval on training seeds** → measuring memorization. Frozen held-out set. (§11)
3. **Reward not aligned with reported metric** → optimizing the wrong thing. Derive reward from
   metric. (§7)
4. **Sim correctness bug** invalidates results late → assert invariants, unit-test tiny traces
   *before* RL. (§4)
5. **terminated/truncated conflation** → corrupted value targets. (§3)
6. **Action space too large / no masking** → won't converge. Window + no-op + mask. (§5)
7. **Single-seed numbers** → noise reported as result. ≥5 seeds. (§11)
8. **PPO not converging** → normalization, entropy collapse, value head not learning; use
   SB3 defaults + the 37 details. (§10)
9. **No-op exploitation / starvation** → agent stalls or starves big jobs; watch for it. (§7)

---

## 14. Source documents
The original project brief and dev plan PDFs live in `docs/`. This CLAUDE.md supersedes them with
the research-backed specifics; if they conflict, this file wins.

**Key references:** DeepRM (Mao et al., HotNets 2016) · Decima (Mao et al., SIGCOMM 2019) ·
"The 37 Implementation Details of PPO" (ICLR Blog Track 2022) · SB3 docs · Gymnasium docs.
