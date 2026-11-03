"""Tables from measured artifacts only; paired clustered statistical comparison."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .config import DATASETS
from .util import read_json, read_jsonl, write_json


def csv_file(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("status\nno_measured_artifacts\n")
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)


def collect(root, output="reports"):
    output = Path(output)
    runs = []
    for path in sorted(Path(root).rglob("test_metrics.json")):
        run = path.parent
        if not (run / "finished.json").exists():
            continue
        meta = read_json(run / "protocol.json")
        cfg = meta["config"]
        result = read_json(path)["metrics"]
        runs.append(
            dict(
                path=str(run),
                config=cfg,
                metrics=result,
                training=read_json(run / "finished.json"),
                environment=meta["environment"],
            )
        )
    grouped = defaultdict(list)
    for run in runs:
        cfg = run["config"]
        key = (cfg["dataset"], cfg["model"], cfg["variant"], cfg["adaptation"])
        grouped[key].append(run)
    summary = []
    for key, group in sorted(grouped.items()):
        seeds = [r["config"]["seed"] for r in group]
        if len(seeds) != len(set(seeds)):
            raise ValueError(
                f"Duplicate seed results (possibly multiple HPO trials tested): {key}"
            )
        lrs = {r["config"]["lr"] for r in group}
        if len(lrs) != 1:
            raise ValueError(f"Mixed selected hyperparameters: {key}")
        row = dict(zip(("dataset", "model", "variant", "adaptation"), key))
        row.update(
            n_seeds=len(seeds),
            seeds=";".join(map(str, sorted(seeds))),
            complete_three_seeds=set(seeds) == {11, 29, 47},
        )
        for metric in (
            "macro_f1",
            "micro_f1",
            "accuracy",
            "brier",
            "ece",
            "marginal_ece",
            "official_macro_recall",
        ):
            values = [r["metrics"][metric] for r in group if metric in r["metrics"]]
            if values:
                row[metric + "_mean"] = float(np.mean(values))
                row[metric + "_std"] = (
                    float(np.std(values, ddof=1)) if len(values) > 1 else None
                )
        summary.append(row)
    csv_file(output / "4.5_overall.csv", summary)
    csv_file(
        output / "4.8_baselines.csv",
        [
            r
            for r in summary
            if r["variant"] in ("text", "nexus", "static", "paper_mlp")
        ],
    )
    csv_file(
        output / "4.6_ablation.csv",
        [
            r
            for r in summary
            if r["variant"] not in ("text", "nexus", "static", "paper_mlp")
        ],
    )
    csv_file(
        output / "4.7_training_cost.csv",
        [
            dict(
                dataset=r["config"]["dataset"],
                model=r["config"]["model"],
                variant=r["config"]["variant"],
                adaptation=r["config"]["adaptation"],
                seed=r["config"]["seed"],
                **r["training"],
            )
            for r in runs
        ],
    )
    csv_file(
        output / "4.1_environment.csv",
        [
            dict(
                path=r["path"],
                python=r["environment"]["python"],
                gpu=str(r["environment"]["gpu"]),
                cpu_count=r["environment"]["cpu_count"],
                container_limits=str(r["environment"].get("container_limits", {})),
                packages=str(r["environment"]["packages"]),
            )
            for r in runs
        ],
    )
    datasets = []
    seen = set()
    for run in runs:
        meta = read_json(Path(run["path"]) / "protocol.json")
        p = Path(meta["prepared"]) / "manifest.json"
        if p.exists() and str(p) not in seen:
            seen.add(str(p))
            m = read_json(p)
            datasets.append(
                dict(
                    dataset=run["config"]["dataset"],
                    model=run["config"]["model"],
                    manifest=str(p),
                    details=str(m.get("stats", m.get("protocol"))),
                )
            )
    csv_file(output / "4.2_datasets.csv", datasets)
    write_json(
        output / "4.3_metric_definitions.json",
        dict(
            primary_exclusive="Macro-F1 over fixed full class inventory",
            primary_multilabel="Micro-F1; validation-selected global threshold",
            uncertainty="Sample SD across seeds; paired clustered hierarchical bootstrap separately",
            explanations="Knowledge-branch arithmetic and recomputed interventions, not whole-model rationales",
        ),
    )
    tuning = []
    for p in sorted(Path("selections").glob("*.json")):
        r = read_json(p)
        for t in r["trials"]:
            tuning.append(dict(selection=p.stem, selected_lr=r["config"]["lr"], **t))
    csv_file(output / "4.4_hyperparameters.csv", tuning)
    diagnostics = []
    latency = []
    for r in runs:
        p = Path(r["path"])
        if (p / "diagnostics/summary.json").exists():
            diagnostics.append(
                dict(path=str(p), **read_json(p / "diagnostics/summary.json"))
            )
        if (p / "complexity.json").exists():
            for row in read_json(p / "complexity.json")["inference"]:
                latency.append(dict(path=str(p), **row))
    write_json(output / "4.9_diagnostics.json", diagnostics)
    csv_file(output / "4.7_latency.csv", latency)
    write_json(
        output / "inventory.json",
        dict(
            evaluated_runs=len(runs),
            aggregated_groups=len(summary),
            incomplete_groups=[r for r in summary if not r["complete_three_seeds"]],
        ),
    )
    return dict(evaluated_runs=len(runs), groups=len(summary), output=str(output))


def fast_f1(y, pred, multi, classes):
    if multi:
        tp = np.sum((y == 1) & (pred == 1))
        fp = np.sum((y == 0) & (pred == 1))
        fn = np.sum((y == 1) & (pred == 0))
        return float(2 * tp / max(1, 2 * tp + fp + fn))
    matrix = np.bincount(
        classes * y.astype(int) + pred.astype(int), minlength=classes**2
    ).reshape(classes, classes)
    tp = np.diag(matrix)
    denom = matrix.sum(0) + matrix.sum(1)
    return float(
        np.divide(
            2 * tp, denom, out=np.zeros(classes, dtype=float), where=denom != 0
        ).mean()
    )


def paired_compare(paths_a, paths_b, output, draws=2000, seed=2026):
    if len(paths_a) != len(paths_b) or not paths_a:
        raise ValueError("Provide paired seed directories")
    rng = np.random.default_rng(seed)
    pairs = []
    seed_ids = []
    task = None
    for pa, pb in zip(paths_a, paths_b):
        ca = read_json(Path(pa) / "protocol.json")["config"]
        cb = read_json(Path(pb) / "protocol.json")["config"]
        if ca["dataset"] != cb["dataset"] or ca["seed"] != cb["seed"]:
            raise ValueError("Dataset/seed mismatch")
        if task is not None and ca["dataset"] != task:
            raise ValueError("Mixed datasets")
        task = ca["dataset"]
        seed_ids.append(ca["seed"])
        a = read_jsonl(Path(pa) / "test_predictions.jsonl")
        b = read_jsonl(Path(pb) / "test_predictions.jsonl")
        a = sorted(a, key=lambda r: r["id"])
        b = sorted(b, key=lambda r: r["id"])
        if [(r["id"], r["label"], r["group"]) for r in a] != [
            (r["id"], r["label"], r["group"]) for r in b
        ]:
            raise ValueError(
                "Paired predictions must have identical IDs, labels and sentence groups"
            )
        if pairs and [r["id"] for r in a] != pairs[0]["ids"]:
            raise ValueError("Seeds use different test samples")
        multi = DATASETS[task]["multilabel"]
        classes = DATASETS[task]["classes"]

        def prediction(rows):
            p = np.array([r["probabilities"] for r in rows])
            return (
                p >= np.array([r["threshold"] for r in rows])[:, None]
                if multi
                else p.argmax(1)
            )

        pairs.append(
            dict(
                y=np.array([r["label"] for r in a]),
                a=prediction(a),
                b=prediction(b),
                ids=[r["id"] for r in a],
                groups=[r["group"] for r in a],
            )
        )
    if len(set(seed_ids)) != len(seed_ids):
        raise ValueError("Duplicate seed")
    groups = sorted(set(pairs[0]["groups"]))
    indices = {g: np.flatnonzero(np.array(pairs[0]["groups"]) == g) for g in groups}

    def effect(pair, idx):
        return fast_f1(pair["y"][idx], pair["a"][idx], multi, classes) - fast_f1(
            pair["y"][idx], pair["b"][idx], multi, classes
        )

    n = len(pairs[0]["y"])
    observed = float(np.mean([effect(p, np.arange(n)) for p in pairs]))
    boot = []
    extreme = 0
    for _ in range(draws):
        # Resample seeds as units, and sentence groups as units shared across seeds.
        idx = np.concatenate(
            [indices[g] for g in rng.choice(groups, len(groups), replace=True)]
        )
        chosen = rng.integers(0, len(pairs), len(pairs))
        boot.append(np.mean([effect(pairs[i], idx) for i in chosen]))
        # Cluster-level paired randomization, same swaps across seed replicates.
        swap_groups = set(np.array(groups)[rng.random(len(groups)) < 0.5])
        swap = np.array([g in swap_groups for g in pairs[0]["groups"]])
        if multi:
            swap = swap[:, None]
        perm = []
        for p in pairs:
            aa = np.where(swap, p["b"], p["a"])
            bb = np.where(swap, p["a"], p["b"])
            perm.append(
                fast_f1(p["y"], aa, multi, classes)
                - fast_f1(p["y"], bb, multi, classes)
            )
        extreme += abs(np.mean(perm)) >= abs(observed) - 1e-12
    result = dict(
        dataset=task,
        seeds=seed_ids,
        metric="micro_f1" if multi else "macro_f1",
        difference_a_minus_b=observed,
        ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
        paired_cluster_randomization_p=(extreme + 1) / (draws + 1),
        draws=draws,
        sample_unit="sentence group; seed resampling additionally used for CI",
    )
    write_json(output, result)
    return result


def holm(files, output):
    rows = [read_json(p) for p in files]
    order = np.argsort([r["paired_cluster_randomization_p"] for r in rows])
    maximum = 0
    for rank, i in enumerate(order):
        maximum = max(
            maximum, (len(rows) - rank) * rows[i]["paired_cluster_randomization_p"]
        )
        rows[i]["holm_adjusted_p"] = min(1.0, float(maximum))
    write_json(output, rows)
