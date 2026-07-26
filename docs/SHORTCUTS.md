# Shortcuts — command crib sheet

```bash
make cluster-up       # docker compose up: slurmctld + 3x slurmd + munge
make cluster-down
make shell            # exec into slurmctld (where you sbatch from)
make k8s-up           # kind create cluster + helm install kube-prometheus-stack
make k8s-down
make grafana          # port-forward Grafana
```

## Slurm from inside the controller

```bash
sinfo                             # partitions + node states
sbatch jobs/train_ddp.sbatch      # submit the multi-node DDP job
squeue                            # queue
scancel <jobid>
srun --nodes=3 hostname           # smoke test: does gang scheduling work
tail -f /shared/slurm-<jobid>.out
```

## Demos

```bash
make scaling          # samples/sec at 1 -> 2 -> 3 workers, writes docs/figures/scaling.md
make elastic          # kill a worker mid-run, show torchrun recovery
make fsdp-memory      # per-worker memory with/without sharding
```

## Gotchas

- **Docker VM must be ≥6 CPU / 10 GB** (default 2/4 is too small — verified).
- **One heavy stack at a time**: Slurm compose *or* kind, not both, except the final demo.
- **munge keys must match** across containers or every Slurm command fails auth — the
  shared key is baked into the image build, so rebuild all containers together.
- arm64: build Slurm from Debian `slurm-wlm` packages; most community images are amd64.
