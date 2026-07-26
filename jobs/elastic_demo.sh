#!/usr/bin/env bash
# What happens when a node dies mid-job.
#
# This is the demo that separates "I read about Slurm" from "I have run Slurm". A plain DDP
# job is NOT elastic: gloo's process group is fixed at rendezvous, so losing a rank kills
# the job. What Slurm provides is detection and requeue — it marks the node DOWN, fails the
# allocation, and (with --requeue) puts the job back in the queue to run on what's left.
#
# Real elasticity needs torchrun's c10d rendezvous with --max-restarts and a min/max node
# range, so surviving ranks re-form a group. Worth saying out loud: people conflate
# "the scheduler recovered" with "the training job recovered", and they are different layers.
set -euo pipefail

STEPS="${STEPS:-400}"

echo "== submitting a long 3-node job =="
JOBID=$(sbatch --parsable --requeue --nodes=3 /jobs/train_ddp.sbatch "$STEPS" 8)
echo "job $JOBID"

echo "== waiting for it to start running =="
for _ in $(seq 1 60); do
  STATE=$(squeue -h -j "$JOBID" -o "%t" 2>/dev/null || echo "")
  [ "$STATE" = "R" ] && break
  sleep 2
done
squeue -j "$JOBID" || true

echo
echo "== node state before =="
sinfo -Nel | sed 's/^/  /'

echo
echo "== killing worker c3 from the host =="
echo "   (run this on the host, then re-run 'sinfo' here:)"
echo "   docker kill c3"
echo
echo "   Slurm will mark c3 DOWN after SlurmdTimeout (30s in slurm.conf),"
echo "   fail the allocation, and requeue the job because --requeue was set."
echo
echo "   Bring it back with:  docker start c3"
echo "   ReturnToService=2 lets it rejoin on its own rather than staying DOWN."
