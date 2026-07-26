"""Turn the per-run JSON files into the scaling table that goes in the README.

The honest column is `efficiency`: measured throughput divided by what perfect linear
scaling would predict from the single-node baseline. Anything under 100% is communication
overhead — gradient all-reduce after every backward pass, plus rendezvous and barriers.
Reporting only raw samples/sec would hide exactly the number that makes this interesting.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main():
    results_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/shared/results")
    runs = []
    for path in sorted(results_dir.glob("ddp_ws*.json")):
        runs.append(json.loads(path.read_text()))
    if not runs:
        print(f"no results in {results_dir}")
        return 1

    runs.sort(key=lambda r: r["world_size"])
    baseline = next((r for r in runs if r["world_size"] == 1), runs[0])
    base_rate = baseline["samples_per_sec"]
    base_ws = baseline["world_size"]

    header = (f"| {'nodes':>5} | {'samples/sec':>11} | {'per node':>9} | "
              f"{'speedup':>7} | {'efficiency':>10} | {'seconds':>7} |")
    print(header)
    print("|" + "-" * 7 + "|" + "-" * 13 + "|" + "-" * 11 + "|"
          + "-" * 9 + "|" + "-" * 12 + "|" + "-" * 9 + "|")

    rows = []
    for r in runs:
        ws = r["world_size"]
        speedup = r["samples_per_sec"] / base_rate
        ideal = ws / base_ws
        efficiency = speedup / ideal
        print(f"| {ws:>5} | {r['samples_per_sec']:>11.1f} | "
              f"{r['samples_per_sec_per_rank']:>9.1f} | {speedup:>6.2f}x | "
              f"{efficiency:>9.0%} | {r['seconds']:>7.1f} |")
        rows.append({**r, "speedup": round(speedup, 3), "efficiency": round(efficiency, 3)})

    (results_dir / "scaling_table.json").write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {results_dir / 'scaling_table.json'}")

    worst = min(rows, key=lambda r: r["efficiency"])
    if worst["efficiency"] < 0.9:
        print(f"\nAt {worst['world_size']} nodes, {1 - worst['efficiency']:.0%} of the "
              f"theoretical speedup is lost to gradient all-reduce over TCP. On a GPU "
              f"cluster this is what NCCL over NVLink/InfiniBand exists to reclaim.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
