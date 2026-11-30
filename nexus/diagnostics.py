"""Knowledge-branch interventions with cached text states; no token deletion claims."""

import math
import time
from pathlib import Path

import numpy as np
import torch

from .config import DATASETS
from .metrics import compute, probabilities
from .train import restore_run, move, device_context
from .util import write_json, write_jsonl, digest
from .analysis import utility_summary, deletion_summary, multilabel_deletion_targets


@torch.no_grad()
def diagnose(root, prepared=None, limit=500, repeats=5):
    if limit < 1 or repeats < 1:
        raise ValueError("Positive diagnostic limit and repeats required")
    model, collate, device, cfg, manifest, data, saved = restore_run(root, prepared)
    if cfg.variant == "text":
        raise ValueError("Knowledge diagnostics require a knowledge variant")
    # Hash sampling is fixed by sample identity, independent of labels and method outputs.
    rows = sorted(data["test"], key=lambda r: digest(r["id"]))[:limit]
    multi = DATASETS[cfg.dataset]["multilabel"]
    traces, curves, robust = [], [], []
    for row in rows:
        batch = move(collate([row]), device)
        with device_context(device, cfg.precision):
            state = model.encode(batch)
        out = model(batch, state=state)
        m = int(batch["present"].sum())
        original = out["logits"][0]
        contribution = out["contributions"][0]
        if multi:
            targets = multilabel_deletion_targets(
                original.cpu().numpy(), saved["threshold"]
            )
            c, alt = targets["top_logit"][0], None
        else:
            c, alt = original.topk(2).indices.tolist()
            targets = {"class_contrast": [c]}
        reconstructed = out["text_logits"] + out["contributions"].sum(1)
        no_kg = model(batch, keep=torch.zeros_like(batch["present"]), state=state)[
            "logits"
        ]
        recs = []
        for i, record in enumerate(row["records"][:m]):
            recs.append(
                dict(
                    record,
                    alpha=float(out["alpha"][0, i]),
                    gate=float(out["gates"][0, i]),
                    beta=float(out["beta"][0, i]),
                    contribution=contribution[i].cpu().tolist(),
                )
            )
        traces.append(
            dict(
                id=row["id"],
                group=row["group"],
                label=row["label"],
                class_id=c,
                alternative=alt,
                deletion_targets=targets,
                logits=original.cpu().tolist(),
                text_logits=out["text_logits"][0].cpu().tolist(),
                eta=float(out["eta"][0]),
                coverage=float(out["coverage"][0]),
                records=recs,
                reconstruction_error=float((out["logits"] - reconstructed).abs().max()),
                empty_set_error=float((no_kg - out["text_logits"]).abs().max()),
                bound_excess=float(
                    (
                        out["correction"].abs().max() - cfg.bound * out["eta"][0]
                    ).clamp_min(0)
                ),
            )
        )
        rng = np.random.default_rng(int(digest(row["id"])[:8], 16))
        random_orders = {
            f"random{rep}": rng.permutation(m).tolist() for rep in range(repeats)
        }
        fixed_and_recomputed = {}
        for scope, labels in targets.items():
            for label in labels:
                scores = contribution[:, label]
                if alt is not None:
                    scores = scores - contribution[:, alt]
                orders = {
                    "support": torch.argsort(
                        scores[:m], descending=True, stable=True
                    ).tolist(),
                    "reverse": torch.argsort(scores[:m], stable=True).tolist(),
                    **random_orders,
                }
                for name, order in orders.items():
                    for fraction in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
                        removed = tuple(sorted(order[: math.ceil(fraction * m)]))
                        if removed not in fixed_and_recomputed:
                            indices = list(removed)
                            keep = batch["present"].clone()
                            keep[0, indices] = False
                            fixed_effect = contribution[indices].sum(0)
                            recomputed_effect = (
                                original
                                - model(batch, keep=keep, state=state)["logits"][0]
                            )
                            fixed_and_recomputed[removed] = (
                                fixed_effect,
                                recomputed_effect,
                            )
                        fixed_effect, recomputed_effect = fixed_and_recomputed[removed]
                        fixed_delta = fixed_effect[label]
                        recomputed_delta = recomputed_effect[label]
                        if alt is not None:
                            fixed_delta = fixed_delta - fixed_effect[alt]
                            recomputed_delta = recomputed_delta - recomputed_effect[alt]
                        curves.append(
                            dict(
                                id=row["id"],
                                label_scope=scope,
                                class_id=label,
                                order=name,
                                fraction=fraction,
                                removed=len(removed),
                                fixed_effect=float(fixed_delta),
                                recomputed_effect=float(recomputed_delta),
                            )
                        )
        for drop in (0.0, 0.25, 0.5, 0.75, 1.0):
            for rep in range(repeats):
                # Same example/resource/mask seed for every compared method.
                rng = np.random.default_rng(int(digest([row["id"], drop, rep])[:8], 16))
                keep = batch["present"].clone()
                keep[0, :m] &= torch.tensor(rng.random(m) >= drop, device=device)
                z = model(batch, keep=keep, state=state)["logits"][0].cpu().tolist()
                robust.append(
                    dict(
                        id=row["id"],
                        label=row["label"],
                        drop=drop,
                        repeat=rep,
                        logits=z,
                    )
                )
        # Replacement: permute external attribute vectors, hold text and availability
        # together with their resource vectors, then recompute selection.
        shuffled = {k: v.clone() for k, v in batch.items()}
        if m > 1:
            order = torch.arange(m - 1, -1, -1, device=device)
            for field in ("attributes", "available"):
                shuffled[field][0, :m] = batch[field][0, order]
        z = model(shuffled, state=state)["logits"][0]
        robust.append(
            dict(
                id=row["id"],
                label=row["label"],
                drop="attribute_reverse",
                repeat=0,
                logits=z.cpu().tolist(),
            )
        )
    outdir = Path(root) / "diagnostics"
    write_jsonl(outdir / "traces.jsonl", traces)
    write_jsonl(outdir / "deletion_curves.jsonl", curves)
    write_jsonl(outdir / "knowledge_robustness.jsonl", robust)
    metrics = []
    for drop in (0.0, 0.25, 0.5, 0.75, 1.0, "attribute_reverse"):
        for rep in range(1 if isinstance(drop, str) else repeats):
            selected = [r for r in robust if r["drop"] == drop and r["repeat"] == rep]
            metrics.append(
                dict(
                    drop=drop,
                    repeat=rep,
                    metrics=compute(
                        [r["label"] for r in selected],
                        probabilities([r["logits"] for r in selected], multi),
                        multi,
                        saved["threshold"],
                    ),
                )
            )
    write_json(
        outdir / "summary.json",
        dict(
            sample_count=len(rows),
            mask_repeats=repeats,
            interpretation="Knowledge pathway only; fixed and recomputed effects are distinct.",
            source_test_sha256=manifest["files"]["test"],
            robustness=metrics,
            max_reconstruction_error=max(r["reconstruction_error"] for r in traces),
            max_empty_set_error=max(r["empty_set_error"] for r in traces),
            utility=utility_summary(
                traces,
                multi,
                saved["threshold"],
                cfg.bound if cfg.variant not in ("unbounded", "static") else None,
            ),
            deletion=deletion_summary(curves, traces),
        ),
    )
    return outdir


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def benchmark(root, prepared=None, batches=(1, 32), repetitions=30, warmup=5):
    if repetitions < 1 or warmup < 0 or not batches or min(batches) < 1:
        raise ValueError(
            "Positive batch sizes/repetitions and nonnegative warmup required"
        )
    model, collate, device, cfg, manifest, data, saved = restore_run(root, prepared)
    result = []
    for size in batches:
        rows = (data["test"] * math.ceil(size / len(data["test"])))[:size]
        batch = move(collate(rows), device)
        times = []
        for i in range(warmup + repetitions):
            _sync(device)
            start = time.perf_counter()
            with device_context(device, cfg.precision):
                model(batch)
            _sync(device)
            if i >= warmup:
                times.append((time.perf_counter() - start) * 1000)
        result.append(
            dict(
                batch=size,
                device=str(device),
                precision=cfg.precision if device.type == "cuda" else "fp32",
                median_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times, 95)),
                scope="cached knowledge, device inputs; excludes tokenization and grounding",
            )
        )
    write_json(
        Path(root) / "complexity.json",
        dict(
            inference=result,
            training=__import__("nexus.util", fromlist=["read_json"]).read_json(
                Path(root) / "finished.json"
            ),
        ),
    )
    return result
