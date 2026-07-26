# gpu-cluster-lab — repo conventions

## Objective (never lose sight of this)

A **gap-closing portfolio project**, built as the direct answer to a real interview
objection ("no hands-on Slurm/Kubernetes"). It stands up a miniature AI-cloud substrate —
Slurm cluster in Docker + kind/Helm Kubernetes — and runs genuine distributed-training
mechanics on it: gang-scheduled multi-node jobs, torchrun DDP, elastic restart, FSDP-style
sharding. The claim it earns is **orchestration and distributed mechanics**, not scale.

## Hard rules

- **Never imply GPU scale.** Docker on macOS is CPU-only. Every claim reads
  "production-shaped architecture, measured at laptop scale." The mechanics are real;
  the hardware is not a GPU cluster. This framing is non-negotiable — overclaiming here
  would be worse than the original gap.
- **Real measured numbers only.** Scaling tables (samples/sec at 1→2→3 workers), memory
  per worker, recovery time after a killed node — all measured, with the measurement
  command in the README.
- **Everything reproducible from the repo.** `make cluster-up` → `sbatch` → results.
  A demo that only works on one machine's hand-tweaked state isn't done.
- **One heavy stack at a time.** 16 GB total: Slurm compose OR kind, not both (except
  the final integrated demo). Document resource limits in configs, don't discover them.

## Layout

- `cluster/slurm/` — Dockerfile (arm64 Debian slurm-wlm), compose, munge, slurm.conf
- `cluster/k8s/` — kind config, Helm values (kube-prometheus-stack), manifests
- `jobs/` — sbatch scripts + the torchrun/DDP/FSDP training entry points
- `docs/PLAN.md` — milestones · `docs/DECISIONS.md` — decision log · `docs/SHORTCUTS.md` — crib
- Results tables + Grafana screenshots in `docs/figures/`

## Quality

Conventional commits. Every milestone ends with a measured artifact (table, log excerpt,
or screenshot) committed to `docs/` — a milestone with no evidence isn't complete.
