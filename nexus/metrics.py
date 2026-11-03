import numpy as np
from scipy.special import expit, softmax
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    recall_score,
)


def probabilities(logits, multilabel=False):
    logits = np.asarray(logits, dtype=np.float64)
    return expit(logits) if multilabel else softmax(logits, axis=-1)


def choose_threshold(labels, probs):
    # One global threshold, selected on validation only. Fixed tie rule.
    values = np.arange(0.1, 0.901, 0.05)
    scores = [
        f1_score(labels, probs >= t, average="micro", zero_division=0) for t in values
    ]
    return float(values[int(np.argmax(scores))])


def compute(labels, probs, multilabel=False, threshold=0.5, tweet=False):
    y, p = np.asarray(labels), np.asarray(probs)
    pred = (p >= threshold).astype(int) if multilabel else p.argmax(-1)
    result = {
        "macro_f1": float(
            f1_score(
                y,
                pred,
                average="macro",
                zero_division=0,
                **({} if multilabel else {"labels": list(range(p.shape[1]))}),
            )
        ),
        "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),
    }
    result["per_label_f1"] = f1_score(
        y,
        pred,
        average=None,
        zero_division=0,
        **({} if multilabel else {"labels": list(range(p.shape[1]))}),
    ).tolist()
    if multilabel:
        active = y.sum(0) > 0
        result.update(
            subset_accuracy=float(accuracy_score(y, pred)),
            brier=float(np.mean((p - y) ** 2)),
            pr_auc_macro=float(
                average_precision_score(y[:, active], p[:, active], average="macro")
            )
            if active.any()
            else None,
            pr_auc_labels_with_positives=int(active.sum()),
        )
        # Marginal ECE pooled over binary label decisions, not multiclass confidence ECE.
        confidence = p.ravel()
        correct = y.ravel()
    else:
        result["accuracy"] = float(accuracy_score(y, pred))
        result["nll"] = float(
            -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()
        )
        result["brier"] = float(np.sum((p - np.eye(p.shape[1])[y]) ** 2, axis=1).mean())
        if tweet:
            result["official_macro_recall"] = float(
                recall_score(
                    y, pred, labels=[0, 1, 2], average="macro", zero_division=0
                )
            )
        confidence = p.max(-1)
        correct = pred == y
    ece = 0.0
    for i in range(15):
        mask = (confidence >= i / 15) & (
            confidence < (i + 1) / 15 if i < 14 else confidence <= 1
        )
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    result["marginal_ece" if multilabel else "ece"] = float(ece)
    return result


def primary(result, multilabel=False):
    return result["micro_f1" if multilabel else "macro_f1"]
