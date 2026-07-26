# Decisions

Append-only. Each entry: what was decided, why, and what it rules out.

## D1 — Slurm in Docker + kind, on the laptop; no cloud

**Decided:** the whole substrate runs locally (docker compose for Slurm, kind for K8s).
**Why:** the objective is hands-on fluency with the *orchestration layer*, which is fully
exercisable without GPUs. Local also means it's reproducible and always available to demo.
**Rules out:** any claim of GPU-cluster scale or InfiniBand experience. Every claim is
framed "production-shaped architecture, measured at laptop scale."

## D2 — gloo backend, CPU-only distributed training

**Decided:** torchrun DDP/FSDP with the gloo backend rather than NCCL.
**Why:** Docker on macOS has no GPU passthrough, so NCCL isn't available. The *mechanics*
being demonstrated — rendezvous, rank/world-size, gang scheduling, all-reduce, elastic
restart — are backend-independent. NCCL vs gloo is a one-line change on real hardware.

## D3 — Three slurmd workers with cgroup memory caps

**Decided:** 3 worker containers, each memory-capped.
**Why:** a hard per-worker memory limit is what makes the FSDP sharding demo *real* — a
model that genuinely doesn't fit one worker, then does when sharded. Without caps the
demo would be theater.

## D4 — Measured artifact per milestone

**Decided:** every milestone ends with a committed table, log excerpt, or screenshot.
**Why:** this repo exists to answer an interview objection; unevidenced claims are exactly
what it's meant to replace.
