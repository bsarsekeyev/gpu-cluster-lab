"""Optimizer-state sharding: a model that fits only when its optimizer state is split.

The claim behind ZeRO and FSDP, and behind every "how do you train a 70B model" answer:
**parameters, gradients and optimizer state are what fill memory, and they can be split
across workers.** The arithmetic, per parameter, for fp32 AdamW:

    weights     4 bytes
    gradients   4 bytes
    Adam m      4 bytes   \\  8 bytes of OPTIMIZER STATE — the largest single block,
    Adam v      4 bytes   /   and the first thing worth sharding
    ---------------------
    ~16 bytes/param   ->  a 100M-parameter model needs ~1.6 GB before any activations

DDP replicates all sixteen bytes on every worker, so N workers cost N x memory and buy only
throughput. Sharding the optimizer state across N ranks drops it to 4 + 4 + 8/N.

**Why ZeroRedundancyOptimizer and not FSDP.** PyTorch's FSDP refuses to initialise without
a non-CPU accelerator ("FSDP needs a non-CPU accelerator device"), and Docker on macOS has
no GPU passthrough — so full parameter+gradient sharding is not runnable here at all.
`ZeroRedundancyOptimizer` is ZeRO **stage 1**: it shards optimizer state only, it works over
gloo on CPU, and it demonstrates the same memory principle honestly. Stages 2 and 3
(gradients, then parameters) need the accelerator path.

Run with --mode ddp and it should be killed by the container memory cap; run with
--mode zero1 and it should survive. The failure is the demonstration.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.nn.parallel import DistributedDataParallel as DDP

# Empirical constants, measured on this cluster (3 ranks, gloo, fp32 AdamW):
#   floor        ~323 MB  — Python + torch + gloo, from a 0.3M-param run
#   DDP        22.96 B/param — weights + grads + DDP bucket + full Adam state
#   ZeRO-1     16.72 B/param — same, but Adam state split across ranks
# The 6.2 B/param saving is close to the 5.33 theory predicts from sharding Adam's
# 8 bytes three ways; ZeRO also avoids some buffers.
RUNTIME_FLOOR_MB = 323.0
DDP_BYTES_PER_PARAM = 22.96
ZERO1_BYTES_PER_PARAM = 16.72


class WideMLP(nn.Module):
    """Parameter-heavy and compute-light on purpose: this measures memory, not speed."""

    def __init__(self, width: int, depth: int):
        super().__init__()
        layers: list[nn.Module] = []
        for _ in range(depth):
            layers += [nn.Linear(width, width), nn.ReLU()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def peak_rss_mb() -> float:
    """Peak resident set size. getrusage reports kilobytes on Linux."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ddp", "zero1"], required=True)
    ap.add_argument("--width", type=int, default=2048)
    ap.add_argument("--depth", type=int, default=24)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--out", default="/shared/results")
    a = ap.parse_args()

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    torch.set_num_threads(2)

    model = WideMLP(a.width, a.depth)
    n_params = sum(p.numel() for p in model.parameters())
    # MEASURED on this cluster, not derived from the textbook 16 bytes/param. The textbook
    # figure counts weights + gradients + Adam's two moments and ignores DDP's flat
    # all-reduce bucket, ZeRO's broadcast buffers, and a ~323 MB Python/torch/gloo floor.
    # Predicting from it under-estimated real usage by ~40% and sized this demo wrong three
    # times running. Constants below come from measuring both modes at 25.2M params.
    replica_gb = (RUNTIME_FLOOR_MB + DDP_BYTES_PER_PARAM * n_params / 1e6) / 1000
    sharded_gb = (RUNTIME_FLOOR_MB + ZERO1_BYTES_PER_PARAM * n_params / 1e6) / 1000

    if rank == 0:
        print(f"[rank 0] mode={a.mode} params={n_params/1e6:.1f}M world_size={world_size}",
              flush=True)
        print(f"[rank 0] predicted per-rank peak: DDP {replica_gb:.2f} GB · "
              f"ZeRO-1 {sharded_gb:.2f} GB (measured constants)", flush=True)

    wrapped = DDP(model)
    if a.mode == "ddp":
        opt = torch.optim.AdamW(wrapped.parameters(), lr=1e-4)
    else:
        # Each rank keeps Adam's moments for only its 1/N slice of the parameters, and
        # broadcasts its updated slice after step(). Same maths, 1/N the optimizer memory.
        opt = ZeroRedundancyOptimizer(
            wrapped.parameters(), optimizer_class=torch.optim.AdamW, lr=1e-4
        )

    x = torch.randn(8, a.width)
    started = time.time()
    for _ in range(a.steps):
        loss = wrapped(x).square().mean()
        loss.backward()
        opt.step()          # optimizer state is allocated here — the real memory cliff
        opt.zero_grad(set_to_none=True)
    elapsed = time.time() - started

    gathered: list = [None] * world_size
    dist.all_gather_object(gathered, {"rank": rank, "peak_rss_mb": round(peak_rss_mb(), 1)})

    if rank == 0:
        result = {
            "mode": a.mode,
            "world_size": world_size,
            "params_millions": round(n_params / 1e6, 1),
            "predicted_ddp_gb": round(replica_gb, 2),
            "predicted_zero1_gb": round(sharded_gb, 2),
            "per_rank_peak_rss_mb": gathered,
            "seconds": round(elapsed, 2),
        }
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"shard_{a.mode}_ws{world_size}.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
