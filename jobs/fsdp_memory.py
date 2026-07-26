"""FSDP sharding demo: a model that does not fit on one worker, and does once sharded.

The claim being demonstrated is the one behind ZeRO/FSDP and behind every "how do you train
a 70B model" answer: **parameters, gradients and optimizer state are what fill memory, and
they can be split across workers.**

The arithmetic, per parameter, for standard mixed-precision AdamW training:

    weights    4 bytes (fp32)
    gradients  4 bytes
    Adam m     4 bytes
    Adam v     4 bytes
    -----------------------
    ~16 bytes/param   ->  a 1B-parameter model needs ~16 GB before a single activation

DDP replicates all of that on every worker, so N workers cost N x memory and buy only
throughput. FSDP shards it, so N workers cost ~1/N each — that is what turns "doesn't fit"
into "fits".

This job measures resident memory per rank under both, on a model deliberately sized to
exceed the 1.5 GB cap set on each worker in docker-compose.yml. Run it with DDP and it
should die; run it with FSDP and it should survive. The failure is the point.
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
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
from torch.nn.parallel import DistributedDataParallel as DDP


class WideMLP(nn.Module):
    """Deliberately parameter-heavy and compute-light: this measures memory, not speed."""

    def __init__(self, width: int, depth: int):
        super().__init__()
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(width, width), nn.ReLU()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def peak_rss_mb() -> float:
    """Peak resident set size. On Linux getrusage reports kilobytes."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ddp", "fsdp"], required=True)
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
    if rank == 0:
        # 16 bytes/param: fp32 weights + grads + Adam's two moments.
        print(f"[rank 0] mode={a.mode} params={n_params/1e6:.1f}M "
              f"predicted full-replica footprint ~{n_params * 16 / 1e9:.2f} GB", flush=True)

    if a.mode == "ddp":
        wrapped = DDP(model)
    else:
        # Shard anything above 1M params. Without a wrap policy FSDP wraps only the root
        # module, which shards nothing useful and quietly behaves like DDP.
        import functools

        policy = functools.partial(size_based_auto_wrap_policy, min_num_params=1_000_000)
        wrapped = FSDP(model, auto_wrap_policy=policy, use_orig_params=True)

    opt = torch.optim.AdamW(wrapped.parameters(), lr=1e-4)
    x = torch.randn(8, a.width)

    started = time.time()
    for _ in range(a.steps):
        loss = wrapped(x).square().mean()
        loss.backward()
        opt.step()          # optimizer state is allocated here — often the real cliff
        opt.zero_grad(set_to_none=True)
    elapsed = time.time() - started

    rss = peak_rss_mb()
    gathered = [None] * world_size
    dist.all_gather_object(gathered, {"rank": rank, "peak_rss_mb": round(rss, 1)})

    if rank == 0:
        result = {
            "mode": a.mode,
            "world_size": world_size,
            "params_millions": round(n_params / 1e6, 1),
            "predicted_replica_gb": round(n_params * 16 / 1e9, 2),
            "per_rank_peak_rss_mb": gathered,
            "seconds": round(elapsed, 2),
        }
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"fsdp_{a.mode}_ws{world_size}.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
