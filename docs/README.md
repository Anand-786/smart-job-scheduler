# docs/

Design notes, the source planning documents, and the eventual writeup.

## Source documents
The two original planning PDFs that kicked off the project:
- `rl-job-scheduler-brief.md.pdf` — the "what & why" brief (project overview, intuition, worked example).
- `rl-scheduler-dev-plan.md.pdf` — the development roadmap (stages, training loop, reward).

> ⚠️ Drop those PDF files into this folder — they were shared in chat but not committed yet.

The research-backed, authoritative design spec is in [`../CLAUDE.md`](../CLAUDE.md). If the PDFs
and CLAUDE.md disagree, CLAUDE.md wins (it incorporates the DeepRM/Decima paper details and current
library versions).

## Key papers
- **DeepRM** — Mao et al., "Resource Management with Deep Reinforcement Learning," HotNets 2016.
  The resource-grid "image" + CNN base design.
- **Decima** — Mao et al., "Learning Scheduling Algorithms for Data Processing Clusters," SIGCOMM 2019.
  DAG jobs + GNN encoder + input-dependent baseline (the stretch goal).
- **"The 37 Implementation Details of PPO"** — ICLR Blog Track 2022. The PPO tuning checklist.

## Writeup
The final results writeup (the headline comparison table + plots + the honest caveat about SJF
optimality) will live here as `writeup.md` once Stage 5 is done.
