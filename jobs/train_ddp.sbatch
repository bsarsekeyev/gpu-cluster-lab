#!/bin/bash
#SBATCH --job-name=ddp
#SBATCH --partition=lab
#SBATCH --nodes=3                  # ALL of these are allocated atomically — gang scheduling
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --output=/shared/slurm-%j.out
#SBATCH --error=/shared/slurm-%j.out
#
# The canonical multi-node training submission: sbatch allocates the nodes, srun launches
# one task per node, and torchrun spawns and wires the actual training processes.
#
#   sbatch  -> "give me 3 nodes, all at once"        (the scheduler's job)
#   srun    -> "start this command on each of them"   (the launcher's job)
#   torchrun-> "make these processes a process group" (the framework's job)
#
# Those three layers are the whole answer to "how do you train across multiple boxes". On a
# GPU cluster the only differences are --gres=gpu:N here and NCCL instead of gloo.
set -euo pipefail

STEPS="${1:-60}"
BATCH="${2:-8}"

# Rendezvous address: every rank must agree on one host:port to meet at. Slurm reports the
# allocated nodes; the first one is elected the coordinator.
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_ADDR
export MASTER_PORT=29500
export GLOO_SOCKET_IFNAME=eth0     # containers have several interfaces; pin the right one

echo "job $SLURM_JOB_ID | nodes=$SLURM_JOB_NUM_NODES | nodelist=$SLURM_JOB_NODELIST"
echo "master=$MASTER_ADDR:$MASTER_PORT"

srun --kill-on-bad-exit=1 bash -c '
  torchrun \
    --nnodes='"$SLURM_JOB_NUM_NODES"' \
    --nproc_per_node=1 \
    --node_rank=$SLURM_PROCID \
    --master_addr='"$MASTER_ADDR"' \
    --master_port='"$MASTER_PORT"' \
    /jobs/train_ddp.py --steps '"$STEPS"' --batch-size '"$BATCH"'
'
