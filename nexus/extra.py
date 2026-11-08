"""Inference-only transfer, end-to-end timing, behavior sets, and audit sampling."""

import gzip
import heapq
import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import DATASETS
from .data import tokenize_row
from .knowledge import Knowledge
from .metrics import compute, probabilities
from .train import restore_run, predict, device_context, move
from .util import digest, write_json, write_jsonl, read_json, read_jsonl, sha256


def prepare_amazon(inputs, output="data/amazon_ood.jsonl", per_class_category=2500):
    """inputs maps category to local official review JSONL[.gz].

    Full-file hash-priority sample, not the first N lines. Rating 3 excluded.
    Only reviews dated >=2022-01-01 UTC. IDs/dedup are content-derived.
    """
    expected = {"Electronics", "Home_and_Kitchen"}
    if set(inputs) != expected:
        raise ValueError(f"Expected categories: {expected}")
    all_rows = []
    sources = {}
    for category, path in sorted(inputs.items()):
        heaps = {0: [], 1: []}
        selected = {0: set(), 1: set()}
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt", encoding="utf8") as f:
            for line in f:
                r = json.loads(line)
                if int(r.get("timestamp", 0)) < 1640995200000:
                    continue
                rating = float(r["rating"])
                if rating == 3:
                    continue
                y = 0 if rating <= 2 else 1
                text = (r.get("title", "") + " " + r.get("text", "")).strip()
                if not text:
                    continue
                h = digest(" ".join(text.casefold().split()))
                if h in selected[y]:
                    continue
                priority = int(h, 16)
                item = (
                    -priority,
                    h,
                    dict(
                        id=f"amazon:{category}:{h[:24]}",
                        group=h[:24],
                        text=text,
                        target=None,
                        label=y,
                        category=category,
                        product=r.get("parent_asin"),
                        timestamp=r["timestamp"],
                    ),
                )
                heap = heaps[y]
                if len(heap) < per_class_category:
                    heapq.heappush(heap, item)
                    selected[y].add(h)
                elif priority < -heap[0][0]:
                    old = heapq.heapreplace(heap, item)
                    selected[y].remove(old[1])
                    selected[y].add(h)
        for y in (0, 1):
            if len(heaps[y]) < per_class_category:
                raise ValueError(f"Insufficient eligible {category}/{y}")
            all_rows.extend(item[2] for item in heaps[y])
        sources[category] = dict(path=str(path), sha256=sha256(path))
    # Cross-category duplicate reviews are excluded deterministically; report final
    # counts instead of silently manufacturing replacement examples.
    unique = {}
    for row in sorted(all_rows, key=lambda r: r["id"]):
        unique.setdefault(row["group"], row)
    rows = sorted(unique.values(), key=lambda r: r["id"])
    write_jsonl(output, rows)
    write_json(
        str(output) + ".manifest.json",
        dict(
            sources=sources,
            count=len(rows),
            requested_per_class_category=per_class_category,
            sha256=sha256(output),
            sample_rule="SHA256 priority, date>=2022, ratings1-2/4-5, content dedup",
            cross_category_duplicates_removed=len(all_rows) - len(rows),
        ),
    )
    return output


@torch.no_grad()
def evaluate_external(root, input_jsonl, resource, output_name="ood", behavior=False):
    from transformers import AutoTokenizer

    model, collate, device, cfg, manifest, data, saved = restore_run(root)
    if not behavior and cfg.dataset != "imdb":
        raise ValueError("Amazon transfer requires an IMDb-trained model")
    kg = Knowledge(resource)
    if kg.sha != manifest["knowledge_sha256"]:
        raise ValueError("External test must use the training resource")
    tokenizer = AutoTokenizer.from_pretrained(
        Path(read_json(Path(root) / "protocol.json")["prepared"]) / "tokenizer"
    )
    raw = read_jsonl(input_jsonl)
    if behavior and any(r.get("reviewed") is not True for r in raw):
        raise ValueError("Behavioral gold labels must be manually reviewed first")
    if behavior and any(
        not isinstance(r.get("phenomenon"), str) or not r["phenomenon"] for r in raw
    ):
        raise ValueError("Behavioral examples require phenomenon labels")
    source_texts = {
        digest(" ".join(r["text"].casefold().split()))
        for rows in data.values()
        for r in rows
    }
    excluded = 0
    rows = []
    for r in raw:
        if (
            not behavior
            and digest(" ".join(r["text"].casefold().split())) in source_texts
        ):
            excluded += 1
            continue
        rows.append(
            tokenize_row(
                r, tokenizer, kg, DATASETS[cfg.dataset]["length"], cfg.max_records
            )
        )
    if not rows:
        raise ValueError("Empty external set")
    z = predict(model, rows, collate, device, cfg)
    multi = DATASETS[cfg.dataset]["multilabel"]
    p = probabilities(z, multi)
    metrics = compute([r["label"] for r in rows], p, multi, saved["threshold"])
    result = dict(
        metrics=metrics,
        source_sha256=sha256(input_jsonl),
        count=len(rows),
        excluded_source_duplicates=excluded,
        threshold=saved["threshold"],
        training_fingerprint=saved["fingerprint"],
    )
    if behavior:
        result["by_phenomenon"] = {
            name: compute(
                [r["label"] for r in rows if r["phenomenon"] == name],
                p[[i for i, r in enumerate(rows) if r["phenomenon"] == name]],
                multi,
                saved["threshold"],
            )
            for name in sorted({r["phenomenon"] for r in rows})
        }
    write_json(Path(root) / f"{output_name}_metrics.json", result)
    write_jsonl(
        Path(root) / f"{output_name}_predictions.jsonl",
        [
            dict(
                id=r["id"],
                group=r["group"],
                label=r["label"],
                logits=a.tolist(),
                probabilities=b.tolist(),
                threshold=saved["threshold"],
            )
            for r, a, b in zip(rows, z, p)
        ],
    )
    return result


def behavior_template(output):
    """200 reviewable draft cases; never claimed as a validated benchmark."""
    positive = [
        "good",
        "excellent",
        "wonderful",
        "great",
        "delightful",
        "superb",
        "pleasant",
        "fantastic",
        "impressive",
        "outstanding",
    ]
    negative = ["bad", "awful", "terrible", "poor", "disappointing", "unpleasant"]
    neutral = ["ordinary", "average", "standard", "unremarkable", "typical"]
    rows = []

    def add(text, target, label, phenomenon, pair):
        start = text.index(target)
        rows.append(
            dict(
                id=f"behavior:{len(rows)}",
                group=pair,
                text=text,
                target=[start, start + len(target)],
                label=label,
                phenomenon=phenomenon,
                pair_id=pair,
                reviewed=False,
            )
        )

    for i in range(60):
        text = (
            f"The food was {positive[i % 10]} but the service was {negative[i // 10]}."
        )
        add(text, "food", 2, "target_switch", f"contrast:{i}")
        add(text, "service", 0, "target_switch", f"contrast:{i}")
    for i, adjective in enumerate(positive):
        for target in ("food", "service"):
            pair = f"negation:{i}:{target}"
            add(f"The {target} was {adjective}.", target, 2, "negation", pair)
            add(f"The {target} was not {adjective}.", target, 0, "negation", pair)
    for i in range(20):
        target = ("food", "service")[i % 2]
        weak, strong = neutral[(i // 2) % 5], positive[(i // 2) % 10]
        template = (
            "The {target} was {adj}." if i < 10 else "I found the {target} {adj}."
        )
        pair = f"intensity:{i}"
        add(template.format(target=target, adj=weak), target, 1, "intensity", pair)
        add(template.format(target=target, adj=strong), target, 2, "intensity", pair)
    write_jsonl(output, rows)


def audit_sample(root, output, limit=100):
    protocol = read_json(Path(root) / "protocol.json")
    rows = read_jsonl(Path(protocol["prepared"]) / "test.jsonl")
    selected = sorted((r for r in rows if r["records"]), key=lambda r: digest(r["id"]))[
        :limit
    ]
    write_jsonl(
        output,
        [
            dict(
                id=r["id"],
                text=r["text"],
                target=r["target"],
                records=r["records"],
                grounding_correct=None,
                contextually_relevant=None,
                annotator=None,
                notes="",
            )
            for r in selected
        ],
    )


def summarize_audit(root, input_file):
    """Summarize real, complete example-level annotations of the frozen sample."""
    import tempfile

    annotations = read_jsonl(input_file)
    if not annotations:
        raise ValueError("No grounding annotations supplied")
    # Reconstruct the sampling frame and validate text/records, not just IDs.
    with tempfile.TemporaryDirectory() as temporary:
        expected_file = Path(temporary) / "sample.jsonl"
        audit_sample(root, expected_file, len(annotations))
        expected = {r["id"]: r for r in read_jsonl(expected_file)}
    if len(annotations) != len(expected) or len({r["id"] for r in annotations}) != len(
        annotations
    ):
        raise ValueError("Audit must contain the complete unique sampled examples")
    for row in annotations:
        reference = expected.get(row["id"])
        if reference is None or any(
            row.get(k) != reference[k] for k in ("text", "target", "records")
        ):
            raise ValueError("Audit does not match the frozen grounding sample")
        if not row.get("annotator") or any(
            type(row.get(k)) is not bool
            for k in ("grounding_correct", "contextually_relevant")
        ):
            raise ValueError(
                "Actual annotator and boolean judgments are required for every example"
            )
    result = dict(
        sample_count=len(annotations),
        annotation_sha256=sha256(input_file),
        annotators=sorted({r["annotator"] for r in annotations}),
        unit="Example-level judgment of its complete grounded record set",
        grounding_correct_rate=float(
            np.mean([r["grounding_correct"] for r in annotations])
        ),
        contextually_relevant_rate=float(
            np.mean([r["contextually_relevant"] for r in annotations])
        ),
        interpretation="Descriptive human review; no inter-annotator agreement estimate",
    )
    write_json(Path(root) / "grounding_audit.json", result)
    return result


@torch.no_grad()
def benchmark_end_to_end(root, resource, repetitions=30, prepared=None):
    from transformers import AutoTokenizer
    from .diagnostics import _sync

    if repetitions < 1:
        raise ValueError("Positive repetitions required")
    model, collate, device, cfg, manifest, data, saved = restore_run(root, prepared)
    kg = Knowledge(resource)
    if kg.sha != manifest["knowledge_sha256"]:
        raise ValueError("Resource mismatch")
    tokenizer = AutoTokenizer.from_pretrained(
        Path(prepared or read_json(Path(root) / "protocol.json")["prepared"])
        / "tokenizer"
    )
    ordered = sorted(data["test"], key=lambda r: digest(r["id"]))
    if not ordered:
        raise ValueError("Nonempty test split required for timing")
    items = [ordered[i % len(ordered)] for i in range(repetitions + 5)]
    times = []
    grounding = []
    for i, row in enumerate(items):
        _sync(device)
        start = time.perf_counter()
        prepared = tokenize_row(
            row,
            tokenizer,
            kg if cfg.variant != "text" else None,
            DATASETS[cfg.dataset]["length"],
            cfg.max_records,
        )
        elapsed = time.perf_counter() - start
        batch = move(collate([prepared]), device)
        with device_context(device, cfg.precision):
            model(batch)
        _sync(device)
        if i >= 5:
            times.append(1000 * (time.perf_counter() - start))
            grounding.append(1000 * elapsed)
    result = dict(
        batch=1,
        device=str(device),
        precision=cfg.precision if device.type == "cuda" else "fp32",
        repetitions=len(times),
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        preprocessing_median_ms=float(np.median(grounding)),
        scope="Warm model/resource, uncached tokenization+grounding+collation+transfer+forward; excludes process startup",
    )
    write_json(Path(root) / "end_to_end_latency.json", result)
    return result
