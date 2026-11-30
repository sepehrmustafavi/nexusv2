"""Tables from measured artifacts only; paired clustered statistical comparison."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .config import CORE_VARIANTS, DATASETS, SEEDS, Run
from .util import read_json, read_jsonl, write_json, digest, sha256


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


def selected_runs(root, plan):
    """Resolve only frozen-plan runs; never discover test candidates recursively."""
    plan = read_json(plan) if not isinstance(plan, dict) else plan
    if not plan.get("hyperparameters_selected"):
        raise ValueError("Report requires a frozen validation-selected plan")
    selected, missing = {}, []
    for row in plan["runs"]:
        cfg = {k: v for k, v in row.items() if k not in ("group", "key", "selection")}
        key = Run(**cfg).key
        if row.get("key") != key:
            raise ValueError("Plan key/config mismatch")
        if not row.get("selection") or not all(
            row["selection"].get(k)
            for k in ("data_sha256", "code_sha256", "selection_sha256")
        ):
            raise ValueError("Frozen plan lacks HPO source/data provenance")
        path = Path(root) / key
        if str(path.resolve()) in selected:
            raise ValueError("Duplicate run in frozen plan")
        selected[str(path.resolve())] = dict(config=cfg, selection=row.get("selection"))
        if not all(
            (path / name).exists() for name in ("test_metrics.json", "finished.json")
        ):
            missing.append(key)
    for row in plan["external"]:
        candidates = list(
            Path(root).glob(f"{row['dataset']}-senticvec-s{row['seed']}-*")
        )
        if len(candidates) > 1:
            raise ValueError(
                "Multiple external protocols; use a clean final run directory"
            )
        if candidates:
            selected[str(candidates[0].resolve())] = dict(
                config=None,
                selection=None,
                external=row,
                code_sha256=plan.get("code_sha256"),
            )
        if not candidates or not all(
            (candidates[0] / name).exists()
            for name in ("test_metrics.json", "finished.json")
        ):
            missing.append(f"{row['dataset']}-senticvec-s{row['seed']}")
    return selected, missing


def collect(root, output="reports", plan=None, selections="selections"):
    output = Path(output)
    runs = []
    frozen = read_json(plan) if plan and not isinstance(plan, dict) else plan
    allowed, missing = selected_runs(root, frozen) if frozen else (None, [])
    paths = (
        sorted(Path(root).rglob("test_metrics.json"))
        if allowed is None
        else [
            Path(p) / "test_metrics.json"
            for p in sorted(allowed)
            if (Path(p) / "test_metrics.json").exists()
        ]
    )
    for path in paths:
        run = path.parent
        if not (run / "finished.json").exists():
            continue
        meta = read_json(run / "protocol.json")
        cfg = meta["config"]
        scored = read_json(path)
        finished = read_json(run / "finished.json")
        if meta.get("fingerprint") and any(
            artifact.get("fingerprint") != meta["fingerprint"]
            for artifact in (scored, finished)
        ):
            raise ValueError("Scored artifact/protocol fingerprint mismatch")
        if allowed is not None:
            expected = allowed[str(run.resolve())]
            if expected.get("external"):
                e = expected["external"]
                if (
                    cfg["model"] != "senticvec"
                    or cfg["dataset"] != e["dataset"]
                    or cfg["seed"] != e["seed"]
                ):
                    raise ValueError("External run differs from frozen plan")
                if (
                    expected.get("code_sha256")
                    and meta["code_sha256"] != expected["code_sha256"]
                ):
                    raise ValueError("External run source differs from frozen plan")
            if expected["config"] is not None and cfg != expected["config"]:
                raise ValueError("Run config differs from frozen plan")
            selection = expected["selection"]
            if selection and any(
                meta.get(k) != selection[v]
                for k, v in (
                    ("manifest_sha256", "data_sha256"),
                    ("code_sha256", "code_sha256"),
                )
            ):
                raise ValueError("Run data/code differ from frozen HPO selection")
        result = scored["metrics"]
        runs.append(
            dict(
                path=str(run),
                config=cfg,
                metrics=result,
                training=read_json(run / "finished.json"),
                environment=meta["environment"],
                identity=digest(
                    dict(
                        config={k: v for k, v in cfg.items() if k != "seed"},
                        manifest=meta.get("manifest_sha256"),
                        code=meta.get("code_sha256"),
                        packages=meta.get("packages"),
                    )
                ),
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
        if len({r["identity"] for r in group}) != 1:
            raise ValueError(f"Mixed data/code/config/package protocols: {key}")
        row = dict(zip(("dataset", "model", "variant", "adaptation"), key))
        row.update(
            n_seeds=len(seeds),
            seeds=";".join(map(str, sorted(seeds))),
            complete_three_seeds=set(seeds) == {11, 29, 47},
        )
        metric_names = sorted(
            {
                k
                for r in group
                for k, v in r["metrics"].items()
                if v is None or isinstance(v, (int, float))
            }
        )
        for metric in metric_names:
            values = [
                r["metrics"][metric]
                for r in group
                if r["metrics"].get(metric) is not None
            ]
            if values:
                row[metric + "_n_seeds"] = len(values)
                row[metric + "_mean"] = float(np.mean(values))
                row[metric + "_std"] = (
                    float(np.std(values, ddof=1)) if len(values) > 1 else None
                )
        summary.append(row)
    csv_file(output / "all_method_groups.csv", summary)
    csv_file(
        output / "4.5_overall.csv",
        [
            r
            for r in summary
            if r["variant"] in CORE_VARIANTS and r["adaptation"] == "lora"
        ],
    )
    per_label = []
    for key, group in sorted(grouped.items()):
        vectors = [r["metrics"].get("per_label_f1") for r in group]
        if all(v is not None for v in vectors):
            for i, values in enumerate(np.asarray(vectors).T):
                per_label.append(
                    dict(
                        zip(("dataset", "model", "variant", "adaptation"), key),
                        label_id=i,
                        n_seeds=len(values),
                        mean=float(values.mean()),
                        sample_sd=float(values.std(ddof=1))
                        if len(values) > 1
                        else None,
                    )
                )
    csv_file(output / "4.3_per_label_f1.csv", per_label)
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
                system_ram_bytes=r["environment"].get("system_ram_bytes"),
                cuda_runtime=r["environment"].get("cuda_runtime"),
                platform=r["environment"].get("platform"),
                git_commit=r["environment"].get("git_commit"),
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
            for split, stats in m.get("stats", {}).items():
                datasets.append(
                    dict(
                        dataset=run["config"]["dataset"],
                        model=run["config"]["model"],
                        split=split,
                        manifest=str(p),
                        label_names=str(m.get("label_names")),
                        knowledge_version=m.get("knowledge_version"),
                        **stats,
                    )
                )
    csv_file(output / "4.2_datasets.csv", datasets)
    write_json(
        output / "4.3_metric_definitions.json",
        dict(
            primary_exclusive="Macro-F1 over fixed full class inventory",
            primary_multilabel="Micro-F1; validation-selected global threshold",
            exclusive_secondary="Accuracy, NLL, multiclass Brier, 15-bin confidence ECE; TweetEval macro recall",
            multilabel_secondary="Macro/per-label F1, subset accuracy, mean marginal Brier, pooled 15-bin marginal ECE, macro average precision over labels with positives",
            pr_auc_scope="Average precision, not trapezoidal PR integration; export contributing-label count",
            uncertainty="Sample SD across seeds; paired clustered hierarchical bootstrap separately",
            explanations="Knowledge-branch arithmetic and recomputed interventions, not whole-model rationales",
        ),
    )
    tuning = []
    expected_selections = (
        {row["selection"]["selection_sha256"] for row in frozen["runs"]}
        if frozen
        else None
    )
    found_selections = set()
    for p in sorted(Path(selections).glob("*.json")):
        checksum = sha256(p)
        if expected_selections is not None and checksum not in expected_selections:
            continue
        found_selections.add(checksum)
        r = read_json(p)
        for t in r["trials"]:
            tuning.append(dict(selection=p.stem, selected_lr=r["config"]["lr"], **t))
    csv_file(output / "4.4_hyperparameters.csv", tuning)
    diagnostics = []
    latency = []
    utility, deletion, external, behavioral, grounding = [], [], [], [], []
    for r in runs:
        p = Path(r["path"])
        if (p / "diagnostics/summary.json").exists():
            detail = read_json(p / "diagnostics/summary.json")
            diagnostics.append(dict(path=str(p), **detail))
            meta = dict(
                path=str(p),
                **{
                    k: r["config"][k]
                    for k in ("dataset", "model", "variant", "adaptation", "seed")
                },
            )
            if "utility" in detail:
                u = detail["utility"]
                utility.append(
                    dict(
                        meta,
                        **{
                            k: v
                            for k, v in u.items()
                            if not isinstance(v, (dict, list))
                        },
                    )
                )
            deletion.extend(dict(meta, **x) for x in detail.get("deletion", []))
        if (p / "complexity.json").exists():
            for row in read_json(p / "complexity.json")["inference"]:
                latency.append(dict(path=str(p), **row))
        if (p / "end_to_end_latency.json").exists():
            latency.append(
                dict(path=str(p), **read_json(p / "end_to_end_latency.json"))
            )
        for name, dest in (("ood", external), ("behavior", behavioral)):
            artifact = p / f"{name}_metrics.json"
            if artifact.exists():
                dest.append(
                    dict(path=str(p), config=r["config"], **read_json(artifact))
                )
        if (p / "grounding_audit.json").exists():
            grounding.append(dict(path=str(p), **read_json(p / "grounding_audit.json")))
    write_json(output / "4.9_diagnostics.json", diagnostics)
    csv_file(output / "4.7_latency.csv", latency)
    csv_file(output / "4.9_knowledge_utility.csv", utility)
    csv_file(output / "4.9_deletion_curves.csv", deletion)
    write_json(output / "4.9_ood.json", external)
    write_json(output / "4.9_behavior.json", behavioral)
    write_json(output / "4.9_grounding_audit.json", grounding)
    artifact_gaps = []
    for r in runs:
        p = Path(r["path"])
        required = ["complexity.json"]
        if r["config"]["model"] != "senticvec":
            required += ["end_to_end_latency.json"]
        if r["config"]["variant"] == "nexus":
            required += ["diagnostics/summary.json"]
        absent = [name for name in required if not (p / name).exists()]
        if absent:
            artifact_gaps.append(dict(path=str(p), missing=absent))
    write_json(
        output / "inventory.json",
        dict(
            evaluated_runs=len(runs),
            aggregated_groups=len(summary),
            incomplete_groups=[r for r in summary if not r["complete_three_seeds"]],
            frozen_plan_verified=allowed is not None,
            missing_planned_runs=missing,
            performance_matrix_complete=bool(runs)
            and allowed is not None
            and not missing
            and all(r["complete_three_seeds"] for r in summary),
            missing_analysis_artifacts=artifact_gaps,
            missing_hpo_selection_hashes=sorted(expected_selections - found_selections)
            if expected_selections is not None
            else [],
            discussion_checks=dict(
                ood_available=bool(external),
                behavior_available=bool(behavioral),
                human_grounding_available=bool(grounding),
            ),
            report_complete=bool(runs)
            and allowed is not None
            and not missing
            and not artifact_gaps
            and bool(tuning)
            and expected_selections is not None
            and not (expected_selections - found_selections)
            and bool(external)
            and bool(behavioral)
            and bool(grounding)
            and all(r["complete_three_seeds"] for r in summary),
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


def compare_primary(root, plan, output, draws=2000):
    """Compare the three matched DeBERTa arms across the fixed six-dataset family."""
    selected, _ = selected_runs(root, plan)
    paths = {}
    for path, item in selected.items():
        cfg = item["config"]
        if (
            cfg is not None
            and cfg["model"] == "deberta"
            and cfg["adaptation"] == "lora"
            and cfg["variant"] in CORE_VARIANTS
        ):
            cell = (cfg["dataset"], cfg["variant"], cfg["seed"])
            if cell in paths:
                raise ValueError(f"Multiple selected jobs for {cell}")
            paths[cell] = Path(path)
    for dataset in DATASETS:
        data_hashes = set()
        for variant in CORE_VARIANTS:
            for seed in SEEDS:
                cell = (dataset, variant, seed)
                path = paths.get(cell)
                if path is None or not all(
                    (path / name).is_file()
                    for name in (
                        "finished.json",
                        "test_metrics.json",
                        "test_predictions.jsonl",
                    )
                ):
                    raise ValueError(f"Missing selected test results for {cell}")
                protocol = read_json(path / "protocol.json")
                item = selected[str(path)]
                if (
                    protocol["config"] != item["config"]
                    or protocol["manifest_sha256"] != item["selection"]["data_sha256"]
                    or protocol["code_sha256"] != item["selection"]["code_sha256"]
                ):
                    raise ValueError(f"Run differs from frozen selection for {cell}")
                fingerprint = protocol.get("fingerprint")
                if fingerprint and any(
                    read_json(path / name).get("fingerprint") != fingerprint
                    for name in ("finished.json", "test_metrics.json")
                ):
                    raise ValueError(
                        f"Scored artifact differs from protocol for {cell}"
                    )
                data_hashes.add(protocol["manifest_sha256"])
        if len(data_hashes) != 1:
            raise ValueError(
                f"Primary methods use different prepared data for {dataset}"
            )

    output = Path(output)
    family = []
    for dataset in DATASETS:
        for baseline in ("text", "static"):
            comparison_file = output / f"{dataset}-nexus-vs-{baseline}.json"
            result = paired_compare(
                [paths[dataset, "nexus", seed] for seed in SEEDS],
                [paths[dataset, baseline, seed] for seed in SEEDS],
                comparison_file,
                draws,
            )
            write_json(
                comparison_file, dict(result, method_a="nexus", method_b=baseline)
            )
            family.append(comparison_file)
    adjusted = output / "primary_holm.json"
    holm(family, adjusted)
    return dict(comparisons=len(family), adjusted=str(adjusted))
