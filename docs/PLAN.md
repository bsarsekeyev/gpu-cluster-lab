# PLAN — gpu-cluster-lab: Slurm + Kubernetes substrate (the interview-objection killer)

Direct answer to "no hands-on Slurm/K8s": build a miniature AI-cloud substrate on the
MacBook — Slurm cluster in Docker + kind/Helm K8s — and run real distributed-training
mechanics on it. Docker on macOS is CPU-only → this proves *orchestration + distributed
mechanics*, honestly framed as "production-shaped architecture, measured at laptop scale."

## Prereqs (day 0)

- [ ] `brew install kind helm kubectl` (+ `k9s` optional).
- [ ] Bump Docker VM 2 CPU/4 GB → 6 CPU/10 GB (verified currently too small).

## Milestone 1 — Slurm cluster in Docker (timebox image build: 1 day)

- [ ] arm64 image from Debian `slurm-wlm`; compose: `slurmctld` + 3× `slurmd`
      (cgroup mem caps), munge auth, shared volume.
      Fallback: patch community slurm-docker-cluster for arm64.
- [ ] Prove: `sinfo`, `sbatch`, `squeue`, partitions, gang-scheduled multi-node job.

## Milestone 2 — distributed training mechanics

- [ ] `sbatch → srun torchrun --nnodes=3` DDP (**gloo**, CPU) on a nanoGPT-scale model.
- [ ] **Scaling table**: samples/sec at 1→2→3 workers + comm-overhead analysis.
- [ ] **Elastic restart**: `docker kill` a worker mid-run, torchrun recovers — logged.
- [ ] **FSDP memory demo**: shard a model exceeding one container's memory cap;
      measured per-worker memory table (ZeRO-3-style story).

## Milestone 3 — Kubernetes side

- [ ] kind cluster + Helm; kube-prometheus-stack; Grafana dashboard for job/node metrics.
- [ ] *Stretch*: slurmd-as-pods (Soperator-style narrative — Nebius's own product).

## Constraints / risks

16 GB contention → run Slurm compose OR kind, not both (except final demo). One heavy
stack at a time. Never claim GPU scale.

## Interview narrative

"I stood up a Slurm cluster and a K8s cluster on my own hardware, ran gang-scheduled
multi-node DDP training jobs with torchrun over gloo, measured the scaling and comm
overhead, demonstrated elastic recovery from a killed worker, and sharded a model FSDP-
style across memory-capped workers — the same allocate-place-launch mechanics as a GPU
cluster, at laptop scale."
