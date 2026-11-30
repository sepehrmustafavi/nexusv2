"""Aggregate measured knowledge-path effects; no whole-encoder explanation claims."""

import numpy as np

from .metrics import compute, probabilities


def threshold_logit(threshold):
    if not 0 < threshold < 1:
        raise ValueError("Multilabel threshold must be in (0, 1)")
    return np.log(threshold) - np.log1p(-threshold)


def multilabel_deletion_targets(logits, threshold):
    boundary = threshold_logit(threshold)
    return {
        "top_logit": [int(logits.argmax())],
        "predicted_active": np.flatnonzero(
            probabilities(logits, True) >= threshold
        ).tolist(),
        "nearest_threshold": [int(np.abs(logits.astype(float) - boundary).argmin())],
    }


def utility_summary(traces, multilabel, threshold=0.5, bound=None):
    """Compare augmented output with the SAME trained model's internal text head."""
    if not traces:
        return {"sample_count": 0}
    y = np.asarray([r["label"] for r in traces])
    z = np.asarray([r["logits"] for r in traces])
    text = np.asarray([r["text_logits"] for r in traces])
    full_p, text_p = probabilities(z, multilabel), probabilities(text, multilabel)
    full_pred = full_p >= threshold if multilabel else full_p.argmax(1)
    text_pred = text_p >= threshold if multilabel else text_p.argmax(1)
    full_ok, text_ok = full_pred == y, text_pred == y
    eta = np.asarray([r["eta"] for r in traces])
    coverage = np.asarray([r["coverage"] for r in traces])
    changed = full_pred != text_pred
    result = dict(
        sample_count=len(traces),
        reference="Internal text pathway of the same trained model",
        decision_unit="binary label decision" if multilabel else "example",
        corrected=int((full_ok & ~text_ok).sum()),
        harmed=int((~full_ok & text_ok).sum()),
        unchanged=int((~changed).sum()),
        changed_still_wrong=int((changed & ~full_ok & ~text_ok).sum()),
        total_decisions=int(full_ok.size),
        decision_change_rate=float(changed.mean()),
        zero_coverage_count=int((coverage == 0).sum()),
        eta_quantiles=np.quantile(eta, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        coverage_quantiles=np.quantile(coverage, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        text_metrics=compute(y, text_p, multilabel, threshold),
        full_metrics=compute(y, full_p, multilabel, threshold),
        max_reconstruction_error=max(r["reconstruction_error"] for r in traces),
        max_empty_set_error=max(r["empty_set_error"] for r in traces),
    )
    if multilabel:
        result["examples_with_any_label_change"] = int(changed.any(1).sum())
    strata = []
    for field, values in (("coverage", coverage), ("eta", eta)):
        for name, mask in (
            ("zero", values == 0),
            ("low", (values > 0) & (values <= 0.25)),
            ("medium", (values > 0.25) & (values <= 0.75)),
            ("high", values > 0.75),
        ):
            if mask.any():
                strata.append(
                    dict(
                        field=field,
                        stratum=name,
                        count=int(mask.sum()),
                        text_metrics=compute(
                            y[mask], text_p[mask], multilabel, threshold
                        ),
                        full_metrics=compute(
                            y[mask], full_p[mask], multilabel, threshold
                        ),
                    )
                )
    result["strata"] = strata
    if bound is not None:
        excess = np.maximum(np.abs(z - text).max(1) - bound * eta, 0)
        result["max_bound_excess"] = float(excess.max())
        result["bound_violation_count"] = int((excess > 1e-5).sum())
        if multilabel:
            margin = np.abs(text - threshold_logit(threshold))
            eligible = margin > bound * eta[:, None] + 1e-5
            result["threshold_margin_condition_count"] = int(eligible.sum())
            result["threshold_margin_preservation_violations"] = int(
                (eligible & changed).sum()
            )
        else:
            top = np.argsort(text, axis=1)[:, -2:]
            ids = np.arange(len(text))
            margin = text[ids, top[:, 1]] - text[ids, top[:, 0]]
            eligible = margin > 2 * bound * eta + 1e-5
            result["margin_condition_count"] = int(eligible.sum())
            result["margin_preservation_violations"] = int(
                (eligible & (full_pred != text_pred)).sum()
            )
    return result


def deletion_summary(curves, traces):
    """Sample SD, not CI; repeated random orders are averaged within each example."""
    covered = {r["id"] for r in traces if r["records"]}
    cells = {}
    for r in curves:
        # A zero-record sample is not evidence about deletion ordering quality.
        if r["id"] not in covered:
            continue
        order = "random" if r["order"].startswith("random") else r["order"]
        for effect in ("fixed_effect", "recomputed_effect"):
            key = (r.get("label_scope", "class_contrast"), order, r["fraction"], effect)
            units = cells.setdefault(key, {}).setdefault(r["id"], {})
            units.setdefault(r.get("class_id"), []).append(r[effect])
    rows = []
    for (label_scope, order, fraction, effect), examples in sorted(cells.items()):
        values = np.array(
            [
                np.mean([np.mean(repeats) for repeats in labels.values()])
                for labels in examples.values()
            ]
        )
        rows.append(
            dict(
                label_scope=label_scope,
                label_decisions=sum(len(labels) for labels in examples.values()),
                order=order,
                fraction=fraction,
                effect=effect,
                examples=len(values),
                mean=float(values.mean()),
                sample_sd=float(values.std(ddof=1)) if len(values) > 1 else None,
            )
        )
    return rows
