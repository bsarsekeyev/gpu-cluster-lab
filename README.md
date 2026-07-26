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

## Results

All measured on this cluster: 3 workers × 2 CPUs, 1.5 GB each, gloo over TCP.
Raw JSON in `docs/results/`.

### Scaling — and why the runs are serialized

| nodes | samples/sec | per node | speedup | efficiency |
|---|---|---|---|---|
| 1 | 44.4 | 44.4 | 1.00× | 100% |
| 2 | 76.6 | 38.3 | 1.73× | 86% |
| 3 | 107.5 | 35.8 | 2.42× | **81%** |

The efficiency column is the interesting one: **~19% of the theoretical speedup is lost to
gradient all-reduce over TCP.** That gap is exactly what NCCL over NVLink/InfiniBand exists
to reclaim on real hardware.

The first version of this study submitted all three jobs at once. Slurm's backfill scheduler
ran the 1-node and 2-node jobs **side by side** — together they fit the cluster — so they
contended for the same six host cores. The single-node baseline came out 13% low, which
**overstated 3-node efficiency by 11 points**: 94% contended, versus 83% and 81% on two
subsequent serialized runs. `scaling.sh` now chains the jobs with `--dependency=afterany` so
each has the machine to itself. Same code, same cluster; the only change is measurement
discipline.

Read the table as ±2 points — that is the run-to-run spread of the two serialized runs on a
shared laptop VM, and this table reports one run rather than an average. Which is the honest
framing: the noise floor is ~2 points, and the methodology error was 11.

### Optimizer-state sharding — a model that fits only when split

Same 60.3M-parameter model, same three workers, same 1.5 GB cap:

| mode | optimizer state | outcome | peak RSS / rank |
|---|---|---|---|
| DDP | replicated on every rank | **SIGKILL — OOM** | > 1500 MB |
| ZeRO-1 | sharded across 3 ranks | **survived** | **1256 MB** |

Measured per-parameter cost, from running both modes at 25.2M params against a 323 MB
runtime floor: **DDP 22.96 bytes/param, ZeRO-1 16.72** — a real saving of 6.2, against the
5.33 theory predicts from splitting Adam's 8 bytes three ways.

Worth stating plainly: the textbook figure (4 weights + 4 gradients + 8 Adam = 16
bytes/param) **under-predicted actual usage by ~40%**, because it ignores DDP's flat
all-reduce bucket, ZeRO's broadcast buffers, and the Python/torch/gloo floor. Sizing this
demo from theory failed three times before the constants were measured directly.

**This is ZeRO stage 1, not FSDP** — deliberately. PyTorch's FSDP refuses to initialise
without a non-CPU accelerator (`FSDP needs a non-CPU accelerator device`), and Docker on
macOS has no GPU passthrough, so stages 2 and 3 are not runnable here at all.
`ZeroRedundancyOptimizer` shards optimizer state over gloo on CPU and demonstrates the same
memory principle honestly.

### Node failure and recovery

A 3-node job was running; `docker kill c3` from the host:

```
c3 → down*          Slurm detects the dead node after SlurmdTimeout (30s)
job  R → PD         allocation fails, job requeued (--requeue)
c1, c2 → idle       the survivors are released back to the pool
docker start c3     node rejoins unaided (ReturnToService=2)
job  PD → R c[1-3]  requeued job picks up all three nodes and resumes
```

The distinction that matters: **the scheduler recovered, the training job did not.** Slurm
requeued and restarted the job from the beginning. A plain DDP job is not elastic — gloo's
process group is fixed at rendezvous, so losing a rank kills it. True elasticity needs
torchrun's c10d rendezvous with `--max-restarts` and a min/max node range so surviving ranks
re-form a group. People conflate those two layers constantly.

## Still to run

- [ ] kind + Helm + Prometheus/Grafana dashboard
- [ ] Slurm-on-Kubernetes (slurmd as a DaemonSet) — the Soperator parallel
- [ ] two-node cluster across real machines — see `docs/TWO-NODE-CLUSTER.md`
