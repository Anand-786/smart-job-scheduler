# Progress Log

Running log of what's done, in progress, and blocked. **Update this every work session.**
Newest entries on top. Keep entries short: what changed, who, and any decision/blocker.

Owners: **A** = systems side (sim/workload/baselines), **B** = ML side (envs/agents/train/eval).

---

## Stage tracker

| Stage | Description | Owner | Status |
|---|---|---|---|
| 0 | Setup: repo, env, obs/action/reward contract | A+B | 🟡 in progress |
| 1 | Simulator + baselines (FCFS, SJF) — real numbers | A | ⬜ not started |
| 2 | Gym wrapper (reset/step, spaces, reward), `check_env` passes | B | ⬜ not started |
| 3 | First RL agent: PPO + MLP on flat state, beats random | B | ⬜ not started |
| 4 | Base model: resource-grid + CNN + MaskablePPO, beats FCFS & SJF | B | ⬜ not started |
| 5 | Evaluate + writeup: held-out seeds, plots, mean±std | A+B | ⬜ not started |
| 6 | Stretch: DAG + GNN (Decima), real traces, multi-objective | — | ⬜ bonus |

Legend: ⬜ not started · 🟡 in progress · ✅ done · 🔴 blocked

---

## Completion checklist (base project = "done")

- [ ] Discrete-event cluster simulator (machines, CPU/memory, clock, job lifecycle)
- [ ] Workload generator (tunable sizes + arrival rates, fixed seeds)
- [ ] Baselines: FCFS, SJF, random, + one packing/backfill variant
- [ ] Gym-style env wrapper (state, action, reward, reset/step)
- [ ] State representation (resource-grid "image" for the CNN)
- [ ] RL training (PPO via SB3) with reward = minimize avg completion time / slowdown
- [ ] Action masking wired (MaskablePPO) — invalid placements masked
- [ ] Evaluation harness: all schedulers on the SAME held-out workloads
- [ ] **Result: RL beats FCFS and SJF on avg completion time (unseen workloads)**
- [ ] Multi-seed runs (≥5), report mean ± std
- [ ] Plots + short writeup
- [ ] Experiment tracking wired (W&B)
- [ ] Clean repo: README, requirements, reproducible seeds, Docker

---

## Key decisions (log as you make them)

- **2026-06-21** — Workload regime: **target multi-resource (CPU + memory)** so an RL win is
  possible (SJF is optimal on single-resource/known-duration — RL can't beat it there). *(from research; confirm together)*
- **2026-06-21** — Sim stepping: **one `env.step` = one scheduling decision**, advance the clock
  only on no-op/no-fit; prefer a custom `heapq` event loop over SimPy. *(from research; confirm together)*
- **2026-06-21** — Reward: derive from the metric — `r = -Σ 1/max(duration_j,1)` over all
  in-system jobs, per time-advance. *(from research; confirm together)*

---

## Session log

### 2026-06-21 — Project scaffolded
- Created repo structure, README, CLAUDE.md (research-backed design brief), PROGRESS, configs,
  requirements (pinned, June 2026), Dockerfile, .gitignore, code skeletons with TODOs, first sim
  unit test stub.
- Researched DeepRM/Decima designs, current SB3/Gymnasium/PyG versions, reward-shaping pitfalls,
  effort estimate — all captured in CLAUDE.md.
- **Next:** A starts `sim/` (job + cluster + event loop) with invariant asserts; B drafts the Gym
  obs/action/reward spec against a mocked sim. Agree on the exact observation tensor shape first.
