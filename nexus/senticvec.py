"""Paper-based SenticVec MLP reimplementation, Eqs. (9)-(11), ACL 2024.

This is NOT the unavailable authors' training code. Uses the released general
and POS-specific 19-dimensional vectors, spaCy lemmas/tags, POS embeddings,
two tokenwise ReLU layers, masked average pooling, and a classification layer.
"""

import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .metrics import compute, probabilities
from .util import (
    digest,
    read_json,
    write_json,
    read_jsonl,
    write_jsonl,
    sha256,
    seed_all,
    source_hash,
    environment,
    save_torch,
    rng_state,
    restore_rng,
)

POS = [
    "PAD",
    "ADJ",
    "ADP",
    "ADV",
    "AUX",
    "CCONJ",
    "DET",
    "INTJ",
    "NOUN",
    "NUM",
    "PART",
    "PRON",
    "PROPN",
    "PUNCT",
    "SCONJ",
    "SYM",
    "VERB",
    "X",
    "SPACE",
]


def vector(value):
    if isinstance(value, dict):
        # The released resource may serialize dimensions as JSON dictionary keys.
        keys = sorted(value, key=lambda x: int(x) if str(x).isdigit() else str(x))
        value = [value[k] for k in keys]
    v = np.asarray(value, dtype=np.float32)
    if v.shape != (19,) or not np.isfinite(v).all():
        raise ValueError("Expected a finite 19-dimensional SenticVec entry")
    return v.tolist()


def prepare_senticvec(
    task,
    lexicon_path,
    output="data/senticvec",
    raw_prepared="data/prepared",
    spacy_model="en_core_web_sm",
):
    if task not in ("sst5", "tweet_eval"):
        raise ValueError("The external comparison protocol uses SST-5 and TweetEval")
    import spacy

    nlp = spacy.load(spacy_model, disable=["parser", "ner"])
    lexicon = read_json(lexicon_path)
    vectors = {key: vector(value) for key, value in lexicon.items()}
    raw = Path(raw_prepared) / task / "raw"
    if not (raw / "manifest.json").exists():
        raise FileNotFoundError(
            "Prepare NEXUS data first to share exact raw partitions"
        )
    manifest = read_json(raw / "manifest.json")
    protocol = dict(
        dataset=task,
        lexicon_sha256=sha256(lexicon_path),
        spacy_model=spacy_model,
        spacy_version=spacy.__version__,
        spacy_meta=nlp.meta,
        raw_manifest_sha256=sha256(raw / "manifest.json"),
        max_words=256,
        implementation="paper-mlp-eq9-11-v1",
    )
    out = Path(output) / task
    if (out / "manifest.json").exists():
        previous = read_json(out / "manifest.json")
        if previous["protocol"] != protocol:
            raise ValueError("SenticVec cache protocol changed")
        return out
    files = {}
    for split in ("train", "dev", "test"):
        if sha256(raw / f"{split}.jsonl") != manifest["files"][split]:
            raise ValueError("Modified raw data")
        rows = read_jsonl(raw / f"{split}.jsonl")
        prepared = []
        for row, doc in zip(rows, nlp.pipe([r["text"] for r in rows], batch_size=128)):
            tags, features = [], []
            for token in list(doc)[:256]:
                lemma = token.lemma_.lower()
                pos = token.pos_
                general = vectors.get(lemma, [0.0] * 19)
                tagged = vectors.get(f"{lemma}#{pos}", [0.0] * 19)
                tags.append(POS.index(pos) if pos in POS else POS.index("X"))
                features.append(general + tagged)
            if not tags:
                tags = [POS.index("X")]
                features = [[0.0] * 38]
            prepared.append(
                dict(
                    id=row["id"],
                    group=row["group"],
                    label=row["label"],
                    pos=tags,
                    features=features,
                )
            )
        write_jsonl(out / f"{split}.jsonl", prepared)
        files[split] = sha256(out / f"{split}.jsonl")
    write_json(out / "manifest.json", dict(protocol=protocol, files=files))
    return out


class SenticVecMLP(nn.Module):
    def __init__(self, classes, pos_dim=10, hidden=100):
        super().__init__()
        self.pos = nn.Embedding(len(POS), pos_dim, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Linear(38 + pos_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden, classes)

    def forward(self, tags, features):
        mask = tags != 0
        h = self.mlp(torch.cat([self.pos(tags), features], -1))
        pooled = (h * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return self.head(pooled)


def collate(rows):
    b, t = len(rows), max(len(r["pos"]) for r in rows)
    tags = torch.zeros(b, t, dtype=torch.long)
    features = torch.zeros(b, t, 38)
    for i, r in enumerate(rows):
        n = len(r["pos"])
        tags[i, :n] = torch.tensor(r["pos"])
        features[i, :n] = torch.tensor(r["features"])
    return tags, features, torch.tensor([r["label"] for r in rows])


@torch.no_grad()
def predict(model, rows, device):
    model.eval()
    logits = []
    for start in range(0, len(rows), 256):
        tags, x, _ = collate(rows[start : start + 256])
        logits.extend(model(tags.to(device), x.to(device)).cpu().tolist())
    return np.asarray(logits)


def run_senticvec(prepared, output="runs", seed=11, max_updates=None, mirror=None):
    from .config import DATASETS
    import shutil

    path = Path(prepared)
    manifest = read_json(path / "manifest.json")
    task = manifest["protocol"]["dataset"]
    data = {}
    for split, h in manifest["files"].items():
        if sha256(path / f"{split}.jsonl") != h:
            raise ValueError("SenticVec prepared data changed")
        data[split] = read_jsonl(path / f"{split}.jsonl")
    cfg = dict(
        dataset=task,
        model="senticvec",
        variant="paper_mlp",
        adaptation="none",
        seed=seed,
        epochs=50,
        batch=20,
        lr=0.001,
        patience=5,
        pos_dim=10,
        hidden=100,
    )
    protocol = dict(
        config=cfg,
        manifest_sha256=sha256(path / "manifest.json"),
        code_sha256=source_hash(),
        packages=environment()["packages"],
    )
    fingerprint = digest(protocol)
    root = Path(output) / f"{task}-senticvec-s{seed}-{fingerprint[:10]}"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "protocol.json").exists():
        if read_json(root / "protocol.json")["fingerprint"] != fingerprint:
            raise ValueError("Protocol changed")
        if (root / "finished.json").exists():
            return root
    else:
        write_json(
            root / "protocol.json",
            dict(
                protocol,
                fingerprint=fingerprint,
                prepared=str(path.resolve()),
                environment=environment(),
            ),
        )
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = SenticVecMLP(DATASETS[task]["classes"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    state = dict(
        epoch=0,
        next_batch=0,
        step=0,
        best=-1,
        bad=0,
        elapsed=0.0,
        peak_vram_bytes=0 if device.type == "cuda" else None,
        sessions=0,
    )
    if (root / "last.pt").exists():
        ck = torch.load(root / "last.pt", map_location="cpu", weights_only=False)
        if ck["fingerprint"] != fingerprint:
            raise ValueError("SenticVec checkpoint protocol mismatch")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        state = ck["state"]
        restore_rng(ck["rng"])
    state["sessions"] = state.get("sessions", 0) + 1
    start = time.perf_counter()
    base = state["elapsed"]
    initial = state["step"]

    def checkpoint():
        state["elapsed"] = base + time.perf_counter() - start
        if device.type == "cuda":
            state["peak_vram_bytes"] = max(
                state.get("peak_vram_bytes") or 0, torch.cuda.max_memory_allocated()
            )
        save_torch(
            root / "last.pt",
            dict(
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                schedule_epoch=state["epoch"],
                state=dict(state),
                rng=rng_state(),
                fingerprint=fingerprint,
            ),
        )
        if mirror:
            dest = Path(mirror) / root.name
            dest.mkdir(parents=True, exist_ok=True)
            for file in ("last.pt", "best.pt", "protocol.json"):
                if (root / file).exists():
                    temp = dest / (file + ".tmp")
                    shutil.copy2(root / file, temp)
                    temp.replace(dest / file)

    while state["epoch"] < 50 and state["bad"] < 5:
        for group in optimizer.param_groups:
            group["lr"] = 0.001 * (0.5 ** (state["epoch"] // 10))
        order = np.random.default_rng(seed + state["epoch"] * 100003).permutation(
            len(data["train"])
        )
        count = math.ceil(len(order) / 20)
        for bi in range(state["next_batch"], count):
            model.train()
            tags, x, y = collate(
                [data["train"][i] for i in order[bi * 20 : (bi + 1) * 20]]
            )
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(tags.to(device), x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            state.update(step=state["step"] + 1, next_batch=bi + 1)
            if state["step"] % 100 == 0:
                checkpoint()
            if max_updates and state["step"] - initial >= max_updates:
                checkpoint()
                return root
        z = predict(model, data["dev"], device)
        metrics = compute([r["label"] for r in data["dev"]], probabilities(z))
        # Match the paper's validation-accuracy early stopping. This difference
        # from the NEXUS primary-metric rule is explicit in protocol docs.
        if metrics["accuracy"] > state["best"]:
            state.update(best=metrics["accuracy"], bad=0)
            save_torch(
                root / "best.pt",
                dict(
                    model=model.state_dict(),
                    validation=metrics,
                    fingerprint=fingerprint,
                ),
            )
        else:
            state["bad"] += 1
        state.update(epoch=state["epoch"] + 1, next_batch=0)
        checkpoint()
    write_json(
        root / "finished.json",
        dict(
            train_seconds=state["elapsed"],
            epochs=state["epoch"],
            trainable_parameters=sum(p.numel() for p in model.parameters()),
            total_parameters=sum(p.numel() for p in model.parameters()),
            best_validation=state["best"],
            checkpoint_bytes=(root / "best.pt").stat().st_size,
            peak_vram_bytes=state.get("peak_vram_bytes"),
            sessions=state["sessions"],
            timing_scope="Cumulative training/validation/checkpoint loop; excludes model loading and session downtime",
            fingerprint=fingerprint,
        ),
    )
    return root


def restore_senticvec(root):
    from .config import DATASETS

    root = Path(root)
    protocol = read_json(root / "protocol.json")
    if not (root / "finished.json").exists():
        raise ValueError("Resume training first")
    path = Path(protocol["prepared"])
    manifest = read_json(path / "manifest.json")
    if (
        sha256(path / "manifest.json") != protocol["manifest_sha256"]
        or sha256(path / "test.jsonl") != manifest["files"]["test"]
    ):
        raise ValueError("Prepared data changed")
    rows = read_jsonl(path / "test.jsonl")
    task = protocol["config"]["dataset"]
    model = SenticVecMLP(DATASETS[task]["classes"])
    ck = torch.load(root / "best.pt", map_location="cpu", weights_only=False)
    if ck["fingerprint"] != protocol["fingerprint"]:
        raise ValueError("SenticVec checkpoint protocol mismatch")
    if source_hash() != protocol["code_sha256"]:
        raise ValueError("Restore the original training code before scoring")
    model.load_state_dict(ck["model"])
    return model, rows, task, protocol


def test_senticvec(root):
    root = Path(root)
    model, rows, task, protocol = restore_senticvec(root)
    device = torch.device("cpu")
    z = predict(model, rows, device)
    p = probabilities(z)
    metrics = compute([r["label"] for r in rows], p, tweet=task == "tweet_eval")
    write_json(
        root / "test_metrics.json",
        dict(metrics=metrics, threshold=0.5, fingerprint=protocol["fingerprint"]),
    )
    write_jsonl(
        root / "test_predictions.jsonl",
        [
            dict(
                id=r["id"],
                group=r["group"],
                label=r["label"],
                logits=a.tolist(),
                probabilities=b.tolist(),
                threshold=0.5,
            )
            for r, a, b in zip(rows, z, p)
        ],
    )
    return metrics


@torch.no_grad()
def benchmark_senticvec(root, repetitions=30, batches=(1, 32), warmup=5):
    """Forward-only baseline timing; POS tagging/resource lookup are excluded."""
    from .diagnostics import _sync

    if repetitions < 1 or warmup < 0 or not batches or min(batches) < 1:
        raise ValueError(
            "Positive batch sizes/repetitions and nonnegative warmup required"
        )
    model, rows, task, protocol = restore_senticvec(root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    results = []
    for size in batches:
        tags, x, _ = collate((rows * math.ceil(size / len(rows)))[:size])
        tags, x = tags.to(device), x.to(device)
        times = []
        for i in range(warmup + repetitions):
            _sync(device)
            start = time.perf_counter()
            model(tags, x)
            _sync(device)
            if i >= warmup:
                times.append((time.perf_counter() - start) * 1000)
        results.append(
            dict(
                batch=size,
                device=str(device),
                precision="fp32",
                median_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times, 95)),
                scope="Cached POS/lexicon features on device; excludes preprocessing",
            )
        )
    write_json(Path(root) / "complexity.json", dict(inference=results))
    return results
