"""Multi-node distributed data-parallel training — the payload the cluster exists to run.

A nanoGPT-scale character transformer. The model is deliberately small and uninteresting;
what is being demonstrated is the *distributed machinery* around it:

- **Rendezvous** — every rank finds the others via MASTER_ADDR/MASTER_PORT, set by torchrun.
- **Rank / world size** — who am I, how many of us are there, which shard of data is mine.
- **DDP all-reduce** — after every backward pass, gradients are averaged across all ranks
  so every replica applies an identical update and the models never diverge.
- **Throughput measurement** — samples/sec per rank and in aggregate, which is what the
  scaling table is built from.

Backend is **gloo**, not NCCL, because Docker on macOS has no GPU passthrough. Everything
above is backend-independent; on real hardware this is a one-line change and NCCL rides the
NVLink/InfiniBand fabric instead of TCP.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

VOCAB = 96          # printable ASCII
SEQ_LEN = 128


class CharDataset(Dataset):
    """Synthetic token stream. Generated rather than downloaded so the job has no network
    dependency — an air-gapped cluster shouldn't need one to run its own benchmark."""

    def __init__(self, n_samples: int, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.data = torch.randint(0, VOCAB, (n_samples, SEQ_LEN + 1), generator=g)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i):
        row = self.data[i]
        return row[:-1], row[1:]          # inputs, next-token targets


class TinyGPT(nn.Module):
    def __init__(self, d_model: int = 256, n_layer: int = 4, n_head: int = 4):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, d_model)
        self.pos = nn.Embedding(SEQ_LEN, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_head, dim_feedforward=4 * d_model, batch_first=True, dropout=0.0
        )
        self.blocks = nn.TransformerEncoder(layer, n_layer)
        self.head = nn.Linear(d_model, VOCAB)
        self.register_buffer(
            "mask", torch.triu(torch.ones(SEQ_LEN, SEQ_LEN) * float("-inf"), diagonal=1)
        )

    def forward(self, idx):
        t = idx.shape[1]
        h = self.tok(idx) + self.pos(torch.arange(t, device=idx.device))
        h = self.blocks(h, mask=self.mask[:t, :t])
        return self.head(h)


def setup() -> tuple[int, int, int]:
    """Read the topology torchrun injected, and join the process group."""
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    # This call blocks until ALL ranks arrive — the rendezvous. A job that hangs here is
    # almost always a network/hostname problem, not a training problem.
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    return rank, world_size, local_rank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=8, help="per rank")
    ap.add_argument("--samples", type=int, default=20000)
    ap.add_argument("--out", default="/shared/results")
    a = ap.parse_args()

    rank, world_size, _ = setup()
    torch.manual_seed(0)          # identical init on every rank; DDP assumes this
    torch.set_num_threads(2)      # match the CPUs allocated per node

    dataset = CharDataset(a.samples)
    # DistributedSampler gives each rank a disjoint shard, so an "epoch" covers the data
    # once across the whole cluster rather than once per rank.
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    loader = DataLoader(dataset, batch_size=a.batch_size, sampler=sampler, drop_last=True)

    model = DDP(TinyGPT())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss()

    if rank == 0:
        params = sum(p.numel() for p in model.parameters())
        print(f"[rank 0] world_size={world_size} params={params/1e6:.2f}M "
              f"per_rank_batch={a.batch_size} global_batch={a.batch_size * world_size}",
              flush=True)

    # Warm up before timing: the first steps include lazy allocation and the initial
    # all-reduce handshake, which would otherwise be charged to throughput.
    it = iter(loader)
    for _ in range(5):
        x, y = next(it)
        loss = loss_fn(model(x).reshape(-1, VOCAB), y.reshape(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    dist.barrier()
    started = time.time()
    seen, last = 0, 0.0
    for step in range(a.steps):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(loader)
            x, y = next(it)
        loss = loss_fn(model(x).reshape(-1, VOCAB), y.reshape(-1))
        loss.backward()          # gradients all-reduced across ranks here
        opt.step()
        opt.zero_grad(set_to_none=True)
        seen += x.shape[0]
        last = float(loss)
        if rank == 0 and (step + 1) % 20 == 0:
            print(f"[rank 0] step {step+1}/{a.steps} loss {last:.4f}", flush=True)
    dist.barrier()
    elapsed = time.time() - started

    # Aggregate throughput: sum the per-rank sample counts. This is the number that should
    # scale with world_size if communication isn't the bottleneck.
    counted = torch.tensor([seen], dtype=torch.float64)
    dist.all_reduce(counted, op=dist.ReduceOp.SUM)
    total = float(counted.item())

    if rank == 0:
        result = {
            "world_size": world_size,
            "steps": a.steps,
            "per_rank_batch": a.batch_size,
            "seconds": round(elapsed, 2),
            "samples_total": int(total),
            "samples_per_sec": round(total / elapsed, 1),
            "samples_per_sec_per_rank": round(total / elapsed / world_size, 1),
            "final_loss": round(last, 4),
            "backend": "gloo",
        }
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"ddp_ws{world_size}.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
