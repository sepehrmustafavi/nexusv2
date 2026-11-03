"""Create equal two-trial validation searches; controlled ablations inherit NEXUS LR."""

import argparse
from pathlib import Path
from nexus.config import Run, evaluation_plan
from nexus.experiment import selection_key
from nexus.util import write_json

p = argparse.ArgumentParser()
p.add_argument("--output", default="configs/hpo")
p.add_argument("--dora", action="store_true")
a = p.parse_args()
unique = {}
for row in evaluation_plan(a.dora)["runs"]:
    if row["group"] == "ablation" or row["seed"] != 11:
        continue
    cfg = Run(**{k: v for k, v in row.items() if k != "group"})
    unique[selection_key(cfg)] = cfg
for key, cfg in sorted(unique.items()):
    write_json(Path(a.output) / (key + ".json"), cfg.dict())
print(
    f"{len(unique)} search cells, 2 validation-only learning-rate trials each; seed 11 selected runs reused."
)
