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

## D5 — Debian trixie, because Slurm 22.05 cannot run in a container

**Decided:** build the image on `debian:trixie-slim` (Slurm 24.11) rather than
`bookworm-slim` (22.05).
**Why:** Slurm's cgroup/v2 plugin creates its slurmstepd scope over dbus/systemd. A
container has neither, so slurmd dies at startup with `cgroup_dbus_attach_to_scope: cannot
connect to dbus system daemon`. Autodetect always finds v2 when the host is unified-only,
which Colima's VM is, and **`CgroupPlugin=disabled` did not exist until 23.11** — so on
22.05 there is no configuration that avoids it. trixie ships 24.11, where cgroups can be
turned off outright.
**Cost:** nothing here. slurm.conf already used `proctrack/linuxproc` and `task/none`;
resource limits come from Docker (`cpus`, `mem_limit`) instead.

## D6 — /run/munge must be 0755, not 0700

**Decided:** `/etc/munge` and `/var/lib/munge` stay 0700; `/run/munge` is 0755.
**Why:** the first two hold the key. `/run/munge` holds the *socket*, and slurmctld/slurmd
run as `SlurmUser=slurm` — not as munge, not as root. A 0700 socket directory produces
`Failed to access /run/munge/munge.socket.2: Permission denied` on every RPC, which reads
like a munged startup failure rather than a permissions problem.

## D7 — Scaling runs are chained, not submitted together

**Decided:** `scaling.sh` chains jobs with `--dependency=afterany`.
**Why:** submitting all three at once lets backfill run the 1-node and 2-node jobs
concurrently — together they fit the cluster — so they contend for the same six host cores.
**Measured impact:** the contended single-node baseline was 13% low, which overstated
3-node efficiency by **11 points** — 94% contended, against 83% and 81% on two subsequent
serialized runs. The comment in the script had claimed the runs were serial the whole time;
they were not.
**Run-to-run variance:** those two serialized runs differ by 2 points, so that is the noise
floor on a shared laptop VM. It is well below the 11-point measurement error, which is the
point — but any single number here should be read as ±2, and the README table reports one
run rather than an average.

## D8 — ZeRO-1 rather than FSDP, and constants measured rather than derived

**Decided:** demonstrate optimizer-state sharding with `ZeroRedundancyOptimizer`, and size
the demo from measured constants.
**Why FSDP is out:** PyTorch's FSDP raises `FSDP needs a non-CPU accelerator device`.
Docker on macOS has no GPU passthrough, so stages 2 and 3 are simply not runnable here.
ZeRO-1 shards optimizer state over gloo on CPU and shows the same principle.
**Why measured:** the textbook 16 bytes/param under-predicted real usage by ~40% — it
ignores DDP's flat all-reduce bucket, ZeRO's broadcast buffers, and a ~323 MB
Python/torch/gloo floor. Sizing from theory OOM-killed both arms three times. Measured at
25.2M params: **DDP 22.96 B/param, ZeRO-1 16.72 B/param**, floor 323 MB.

## D9 — numpy is installed explicitly

**Decided:** `pip install numpy` as its own step in the Dockerfile.
**Why:** the PyTorch CPU wheel index does not carry it, and without numpy
`dist.all_gather_object` fails at runtime with `RuntimeError: Numpy is not available`. That
surfaces as one rank exiting 1 and every other rank taking SIGTERM — indistinguishable at a
glance from an OOM, which is exactly how it was first misdiagnosed here.
