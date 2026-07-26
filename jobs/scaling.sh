#!/usr/bin/env bash
# Scaling study: run the same DDP job at 1, 2 and 3 nodes and tabulate throughput.
#
# Run from inside the controller (`make shell`). Submits each job, waits for the queue to
# drain, then builds the table. The interesting column isn't raw samples/sec — it's how far
# it falls short of linear, because that gap IS the communication overhead.
set -euo pipefail

STEPS="${STEPS:-60}"
BATCH="${BATCH:-8}"
RESULTS=/shared/results

mkdir -p "$RESULTS"
rm -f "$RESULTS"/ddp_ws*.json

for N in 1 2 3; do
  echo "== submitting world_size=$N =="
  sbatch --nodes="$N" --job-name="ddp$N" /jobs/train_ddp.sbatch "$STEPS" "$BATCH"
done

echo "== waiting for the queue to drain =="
# Serially, on purpose: concurrent jobs would contend for the same cores and every
# throughput number would be measuring contention rather than scaling.
while squeue -h -o "%i" | grep -q .; do
  squeue -h -o "  %.6i %.9P %.8j %.2t %.10M %.6D %R" || true
  sleep 5
done

echo
python3 /jobs/tabulate_scaling.py "$RESULTS"
