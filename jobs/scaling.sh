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

# Chained with --dependency=afterany so each run has the machine to itself.
#
# Submitting all three at once does NOT achieve this: Slurm's backfill scheduler will
# happily run the 1-node and 2-node jobs side by side, because together they fit the
# cluster. They then contend for the same 6 host cores, the single-node baseline is
# depressed, and every speedup computed against it is overstated. The dependency chain is
# what makes the numbers mean what the table says they mean.
PREV=""
for N in 1 2 3; do
  echo "== submitting world_size=$N =="
  DEP=""
  [ -n "$PREV" ] && DEP="--dependency=afterany:$PREV"
  PREV=$(sbatch --parsable $DEP --nodes="$N" --job-name="ddp$N" \
                /jobs/train_ddp.sbatch "$STEPS" "$BATCH")
  echo "   job $PREV ${DEP:+(waits for the previous)}"
done

echo "== waiting for the queue to drain =="
while squeue -h -o "%i" | grep -q .; do
  squeue -h -o "  %.6i %.9P %.8j %.2t %.10M %.6D %R" || true
  sleep 5
done

echo
python3 /jobs/tabulate_scaling.py "$RESULTS"
