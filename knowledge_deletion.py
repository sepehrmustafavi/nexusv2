"""Run a checkpoint-only supplemental knowledge-record deletion evaluation."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path
from statistics import mean

DATASETS = ("mams", "semeval14")
METHODS = ("nexus", "static")
SEEDS = (11, 29, 47)
FRACTIONS = (0.1, 0.25, 0.5, 0.75)
REPEATS = 5


def read_json(path):
    return json.loads(path.read_text())


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def selected_runs(campaign):
    rows = read_json(campaign / "configs/final.json")["runs"]
    selected = {}
    for row in rows:
        cell = (row["dataset"], row["variant"], row["seed"])
        dataset, variant, seed = cell
        if dataset not in DATASETS or variant not in METHODS or seed not in SEEDS:
            continue
        if row["model"] != "deberta" or row["adaptation"] != "lora":
            continue
        if cell in selected:
            raise ValueError(f"Duplicate frozen configuration: {cell}")
        selected[cell] = row
    if len(selected) != len(DATASETS) * len(METHODS) * len(SEEDS):
        raise ValueError("Expected both methods and all three seeds for both datasets")
    return selected


def responses(path):
    """Return one signed margin response per order per eligible test example."""
    traces = {
        row["id"]: row for row in read_rows(path / "traces.jsonl")
    }
    cells = {}
    for row in read_rows(path / "deletion_curves.jsonl"):
        if (row["fraction"] not in FRACTIONS or row["label_scope"] != "class_contrast"
                or len(traces[row["id"]]["records"]) < 2):
            continue
        cells.setdefault(row["id"], {})[row["fraction"], row["order"]] = row
    result = {}
    for example_id, values in cells.items():
        by_fraction = []
        for fraction in FRACTIONS:
            support = values[fraction, "support"]
            reverse = values[fraction, "reverse"]
            random = [values[fraction, f"random{i}"] for i in range(REPEATS)]
            if any(row["removed"] != support["removed"] for row in [reverse, *random]):
                raise ValueError(f"Unmatched deletion size for {example_id}")
            by_fraction.append([
                support["recomputed_effect"],
                mean(row["recomputed_effect"] for row in random),
                reverse["recomputed_effect"],
            ])
        result[example_id] = (
            traces[example_id]["group"],
            [mean(column) for column in zip(*by_fraction)],
        )
    return result


def compare(results):
    summary = {}
    for dataset in DATASETS:
        effect_by_seed = []
        expected = None
        for seed in SEEDS:
            nexus, static = (responses(results[dataset, method, seed]) for method in METHODS)
            identities = {key: value[0] for key, value in nexus.items()}
            if not identities or identities != {key: value[0] for key, value in static.items()}:
                raise ValueError(f"Sample identity or group mismatch: {dataset} seed {seed}")
            if expected is not None and identities != expected:
                raise ValueError(f"Seeds sampled different examples: {dataset}")
            expected = identities
            # Preserve the pairing within each model's original class contrast, then
            # compare the change over its own random baseline on matched examples.
            a = mean(values[0] - values[1] for _, values in nexus.values())
            b = mean(values[0] - values[1] for _, values in static.values())
            effect_by_seed.append({"seed": seed, "nexus_top_minus_random": a,
                                   "static_top_minus_random": b, "paired_gap": a - b})
        summary[dataset] = {
            "eligible_examples": len(expected),
            "sentence_groups": len(set(expected.values())),
            "by_seed": effect_by_seed,
            "mean_paired_gap": mean(row["paired_gap"] for row in effect_by_seed),
        }
    return summary


def run(campaign, output, phase, revision):
    from nexus.diagnostics import diagnose
    from nexus.util import source_hash

    campaign, output = campaign.resolve(), output.resolve()
    if output == campaign or campaign in output.parents or output in campaign.parents:
        raise ValueError("Input and output must use separate directories")
    limit = 12 if phase == "pilot" else 150
    plan = selected_runs(campaign)
    package_hash = source_hash()
    metadata = {}
    for cell, row in plan.items():
        dataset, variant, seed = cell
        root = campaign / "runs-core" / row["key"]
        prepared = campaign / "data/prepared" / dataset / "deberta"
        protocol = read_json(root / "protocol.json")
        finished = read_json(root / "finished.json")
        existing = read_json(root / "test_metrics.json")
        manifest = read_json(prepared / "manifest.json")
        config = {k: v for k, v in row.items() if k not in ("group", "key", "selection")}
        if protocol["config"] != config or protocol["code_sha256"] != package_hash:
            raise ValueError(f"Training configuration or source mismatch: {row['key']}")
        if (protocol["manifest_sha256"] != digest(prepared / "manifest.json")
                or existing["split_sha256"] != manifest["files"]["test"]
                or finished["fingerprint"] != protocol["fingerprint"]
                or existing["fingerprint"] != protocol["fingerprint"]):
            raise ValueError(f"Frozen provenance mismatch: {row['key']}")
        metadata[cell] = (root, prepared, {
            "run_id": row["key"],
            "fingerprint": protocol["fingerprint"],
            "checkpoint_sha256": digest(root / "best.pt"),
            "test_sha256": existing["split_sha256"],
            "analysis_revision": revision,
            "runner_sha256": digest(Path(__file__)),
            "training_source_sha256": package_hash,
            "limit_per_run": limit,
            "random_repeats": REPEATS,
            "phase": phase,
        })
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for cell, (root, prepared, provenance) in metadata.items():
        destination = output / root.name
        if destination.exists():
            if (read_json(destination / "provenance.json") != provenance
                    or any(not (destination / f).is_file()
                           for f in ("traces.jsonl", "deletion_curves.jsonl", "summary.json"))):
                raise ValueError(f"Previous output is inconsistent: {destination}")
        else:
            start = time.monotonic()
            with tempfile.TemporaryDirectory(dir=output, prefix=".work-") as directory:
                temp = Path(directory)
                for name in ("best.pt", "finished.json", "protocol.json"):
                    (temp / name).symlink_to(root / name)
                diagnostics = Path(diagnose(temp, prepared, limit=limit, repeats=REPEATS))
                write_json(diagnostics / "provenance.json", provenance)
                write_json(diagnostics / "timing.json", {"seconds": time.monotonic() - start})
                diagnostics.rename(destination)
        results[cell] = destination
        print(json.dumps({"completed": len(results), "total": len(metadata),
                          "run_id": root.name, "phase": phase}), flush=True)
    write_json(output / "comparison.json", {
        "phase": phase,
        "endpoint": "mean signed recomputed margin reduction over four fractions, top minus random",
        "class_pair": "each model's original winner and runner-up, fixed during interventions",
        "inference": "descriptive effects per seed; no confirmatory significance claim",
        "results": compare(results),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=["pilot", "full"])
    parser.add_argument("--revision", required=True, help="Immutable analysis source commit")
    args = parser.parse_args()
    run(args.campaign, args.output, args.phase, args.revision)
