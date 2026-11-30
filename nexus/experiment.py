from dataclasses import replace
from pathlib import Path

from .config import Run, evaluation_plan
from .train import train
from .util import read_json, write_json, source_hash, sha256


def selection_key(config):
    return f"{config.model}-{config.dataset}-{config.variant}-{config.adaptation}"


def tune(
    config,
    prepared,
    output="runs/hpo",
    selection_dir="selections",
    max_updates=None,
    mirror=None,
):
    """Two full-budget validation trials, equal per compared method; no test readout."""
    if config.seed != 11:
        raise ValueError("Tuning uses seed 11; final evaluation uses 11/29/47")
    candidates = (1e-5, 2e-5) if config.adaptation == "flex" else (1e-4, 2e-4)
    scored = []
    for lr in candidates:
        trial = replace(config, lr=lr)
        root = train(trial, prepared, output, max_updates, mirror)
        if not (root / "finished.json").exists():
            return {"status": "paused", "run": str(root)}
        protocol = read_json(root / "protocol.json")
        scored.append(
            dict(
                lr=lr,
                score=read_json(root / "finished.json")["best_validation"],
                path=str(root),
                protocol=protocol,
            )
        )
    best = max(scored, key=lambda r: (r["score"], -r["lr"]))
    selected = replace(config, lr=best["lr"])
    record = dict(
        config=selected.dict(),
        trials=[{k: v for k, v in x.items() if k != "protocol"} for x in scored],
        data_sha256=best["protocol"]["manifest_sha256"],
        code_sha256=best["protocol"]["code_sha256"],
        rule="Maximum validation primary metric; lower LR breaks ties; test never inspected",
    )
    write_json(Path(selection_dir) / (selection_key(config) + ".json"), record)
    return record


def resolved_plan(selection_dir, include_dora=False, **options):
    plan = evaluation_plan(include_dora, **options)
    runs = []
    for spec in plan["runs"]:
        group = spec.pop("group")
        cfg = Run(**spec)
        lookup = replace(cfg, seed=11)
        # Controlled ablations inherit the full NEXUS hyperparameters.
        if group == "ablation":
            lookup = replace(lookup, variant="nexus")
        p = Path(selection_dir) / (selection_key(lookup) + ".json")
        if not p.exists():
            raise FileNotFoundError(f"Tune first: {p}")
        selected = read_json(p)
        if selected.get("code_sha256") != source_hash():
            raise ValueError(f"HPO source differs from current code: {p}")
        fixed = lambda d: {
            k: v for k, v in d.items() if k not in ("lr", "head_lr", "seed")
        }
        if fixed(selected["config"]) != fixed(lookup.dict()):
            raise ValueError(f"HPO fixed settings differ from final plan: {p}")
        cfg = replace(
            cfg, lr=selected["config"]["lr"], head_lr=selected["config"]["head_lr"]
        )
        runs.append(
            dict(
                group=group,
                key=cfg.key,
                selection={
                    "data_sha256": selected["data_sha256"],
                    "code_sha256": selected["code_sha256"],
                    "selection_sha256": sha256(p),
                },
                **cfg.dict(),
            )
        )
    return dict(
        plan, runs=runs, hyperparameters_selected=True, code_sha256=source_hash()
    )


def validate_selection(row, prepared):
    selection = row.get("selection")
    if not selection:
        raise ValueError("Freeze a new final plan with --selections first")
    if selection["code_sha256"] != source_hash():
        raise ValueError("Frozen HPO source differs from current code")
    if selection["data_sha256"] != sha256(Path(prepared) / "manifest.json"):
        raise ValueError("Frozen HPO data differ from prepared data")
