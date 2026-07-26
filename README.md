# gpu-cluster-lab — Slurm + Kubernetes, and real distributed-training mechanics

A miniature AI-cloud substrate on a laptop: a **Slurm cluster in Docker** (one controller,
three workers) and a **multi-node Kubernetes cluster** via kind, running genuine
gang-scheduled distributed training jobs.

> **What this does and does not claim.** Docker on macOS has no GPU passthrough, so this
> runs on CPU over the **gloo** backend rather than NCCL. What it demonstrates is the
> *orchestration and distributed mechanics* — allocation, gang scheduling, rendezvous,
> rank/world-size wiring, gradient all-reduce, node failure and recovery. Those are
> backend-independent. It is not a claim about GPU-scale training, and every number here is
> measured at laptop scale.

## Why this exists

"How do you train a model across multiple machines?" has a layered answer, and the layers
are what people conflate:

```
sbatch    →  "give me 3 nodes, all at once"          the SCHEDULER   (Slurm)
srun      →  "start this command on each of them"    the LAUNCHER
torchrun  →  "make these processes a process group"  the FRAMEWORK   (PyTorch)
gloo/NCCL →  "move the gradients"                    the TRANSPORT
```

This repo makes all four concrete and runnable. On a GPU cluster the only differences are
`--gres=gpu:N` in the submission and NCCL instead of gloo.

## Quickstart

```bash
make vm-size        # resize the Colima VM: the 2 CPU / 4 GB default cannot host 3 workers
make cluster-build  # build the Slurm image (installs torch — first build is slow)
make cluster-up     # slurmctld + c1..c3, then waits for nodes to register
make sinfo          # partition and node state
make scaling        # the headline demo: DDP at 1, 2, 3 nodes -> scaling table
```

## What's in here

| path | what it is |
|---|---|
| `cluster/slurm/Dockerfile` | one image, two roles; built from Debian's `slurm-wlm` because community images are almost all amd64-only |
| `cluster/slurm/slurm.conf` | `NodeName` / `PartitionName` — the lines that turn machines into a schedulable pool |
| `cluster/slurm/docker-compose.yml` | controller + 3 memory-capped workers on a shared volume |
| `jobs/train_ddp.sbatch` | the canonical submission: `sbatch` → `srun` → `torchrun` |
| `jobs/train_ddp.py` | nanoGPT-scale DDP: rendezvous, `DistributedSampler` sharding, all-reduce, throughput measurement |
| `jobs/scaling.sh` | runs the job at 1/2/3 nodes serially and tabulates |
| `jobs/elastic_demo.sh` | kill a worker mid-job; watch Slurm detect, fail, and requeue |
| `cluster/k8s/kind-config.yaml` | multi-node kind cluster — single-node can't demonstrate scheduling |

## Details worth knowing

**Gang scheduling.** `--nodes=3` allocates all three atomically. A distributed job that
starts with two of three nodes doesn't run slower — it hangs forever at rendezvous, because
`init_process_group` blocks until every rank arrives. That all-or-nothing property is the
core thing a batch scheduler provides over "run this container somewhere."

**Rendezvous.** Every rank must agree on one `MASTER_ADDR:MASTER_PORT`. The sbatch script
elects the first allocated node via `scontrol show hostnames`. A job that hangs at startup
is nearly always a hostname or network problem, not a training problem.

**Memory caps are load-bearing.** Each worker is capped at ~1.5 GB in compose. That's what
makes the FSDP sharding demo real rather than theatre: a model that genuinely does not fit
in one worker, and does once sharded.

**munge.** Every Slurm RPC is signed with a shared key. A single key is baked into the image
here, which is fine for a disposable lab and wrong for anything real — in production it's
distributed as a secret and never lives in an image layer. Clock skew between nodes breaks
authentication too, and is the usual first suspect when a working cluster starts failing.

## Status

Built and reviewed; **the measured results below are pending the first full run.** Nothing
is reported here until it has actually been run and recorded — see `docs/DECISIONS.md` D4.

- [ ] scaling table (samples/sec at 1 → 2 → 3 nodes, with efficiency vs linear)
- [ ] elastic restart: worker killed mid-job, detected, requeued, rejoined
- [ ] FSDP memory demo: per-worker memory with and without sharding
- [ ] kind + Helm + Prometheus/Grafana dashboard
