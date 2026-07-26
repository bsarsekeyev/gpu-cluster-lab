#!/bin/bash
#SBATCH --job-name=shard
#SBATCH --partition=lab
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --output=/shared/slurm-%j.out
#SBATCH --error=/shared/slurm-%j.out
#
# Usage:  sbatch /jobs/shard_memory.sbatch ddp     <- expected to OOM
#         sbatch /jobs/shard_memory.sbatch zero1    <- expected to survive
#
# Same model, same nodes, same memory cap. The only difference is whether the parameters,
# gradients and optimizer state are replicated on every worker or sharded across them.
set -euo pipefail

MODE="${1:-zero1}"
WIDTH="${2:-2048}"
DEPTH="${3:-24}"

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_ADDR
export MASTER_PORT=29501
export GLOO_SOCKET_IFNAME=eth0

echo "job $SLURM_JOB_ID | mode=$MODE | nodes=$SLURM_JOB_NUM_NODES | width=$WIDTH depth=$DEPTH"

srun --kill-on-bad-exit=1 bash -c '
  torchrun \
    --nnodes='"$SLURM_JOB_NUM_NODES"' \
    --nproc_per_node=1 \
    --node_rank=$SLURM_PROCID \
    --master_addr='"$MASTER_ADDR"' \
    --master_port='"$MASTER_PORT"' \
    /jobs/shard_memory.py --mode '"$MODE"' --width '"$WIDTH"' --depth '"$DEPTH"'
'
