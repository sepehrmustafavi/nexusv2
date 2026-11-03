"""Evaluate only frozen-plan final runs; never recursively test all HPO candidates."""

import argparse
from pathlib import Path
from nexus.util import read_json
from nexus.config import Run
from nexus.train import test_run
from nexus.senticvec import test_senticvec

p = argparse.ArgumentParser()
p.add_argument("--plan", default="configs/final.json")
p.add_argument("--runs", default="runs")
p.add_argument("--limit", type=int, default=1)
a = p.parse_args()
plan = read_json(a.plan)
done = 0
for row in plan["runs"]:
    if done >= a.limit:
        break
    cfg = Run(**{k: v for k, v in row.items() if k not in ("group", "key")})
    root = Path(a.runs) / cfg.key
    if (root / "finished.json").exists() and not (root / "test_metrics.json").exists():
        print(root, flush=True)
        test_run(root)
        done += 1
for row in plan["external"]:
    if done >= a.limit:
        break
    candidates = [
        p
        for p in Path(a.runs).glob(f"{row['dataset']}-senticvec-s{row['seed']}-*")
        if (p / "finished.json").exists()
    ]
    if len(candidates) > 1:
        raise ValueError("Multiple external protocols; select one output directory")
    if candidates and not (candidates[0] / "test_metrics.json").exists():
        test_senticvec(candidates[0])
        done += 1
print(f"Evaluated {done} selected runs.")
