"""Resumable optimizer-boundary training; test evaluation is a separate command."""

import contextlib
import gc
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from .config import DATASETS, Run
from .data import Collate, load_prepared
from .metrics import compute, probabilities, choose_threshold, primary
from .model import Nexus
from .util import (
    digest,
    environment,
    read_json,
    write_json,
    write_jsonl,
    seed_all,
    rng_state,
    restore_rng,
    save_torch,
    source_hash,
    sha256,
)


def device_context(device, precision):
    if precision == "bf16" and device.type == "cuda":
        if not torch.cuda.is_bf16_supported():
            raise ValueError(
                "BF16 unavailable; explicitly choose fp32 for this protocol"
            )
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def build(config, manifest, device):
    backbone = AutoModel.from_pretrained(
        manifest["model_id"], revision=manifest["model_revision"]
    )
    model = Nexus(
        backbone, DATASETS[config.dataset]["classes"], len(manifest["fields"]), config
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(
        manifest["_tokenizer_path"], use_fast=True
    )
    collate = Collate(
        tokenizer.pad_token_id,
        len(manifest["fields"]),
        DATASETS[config.dataset]["multilabel"],
        config.max_records,
        use_knowledge=config.variant != "text",
    )
    return model, collate


def move(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def predict(model, rows, collate, device, config):
    model.eval()
    logits = []
    for start in range(0, len(rows), config.eval_batch):
        batch = move(collate(rows[start : start + config.eval_batch]), device)
        with device_context(device, config.precision):
            out = model(batch)
        logits.extend(out["logits"].float().cpu().tolist())
    return np.asarray(logits)


def evaluate_rows(model, rows, collate, device, config, threshold=None):
    multi = DATASETS[config.dataset]["multilabel"]
    z = predict(model, rows, collate, device, config)
    p = probabilities(z, multi)
    labels = [r["label"] for r in rows]
    if threshold is None:
        threshold = choose_threshold(labels, p) if multi else 0.5
    metrics = compute(labels, p, multi, threshold, config.dataset == "tweet_eval")
    return metrics, threshold, z


def train(config, prepared, output="runs", max_updates=None, mirror=None):
    """max_updates yields after this many optimizer steps in this invocation.

    Resume saves optimizer/scheduler/RNG, epoch permutation and next update index.
    The last partial accumulation uses its true example count, not a fixed divisor.
    """
    manifest, data = load_prepared(prepared)
    if manifest["dataset"] != config.dataset or manifest["model"] != config.model:
        raise ValueError("Prepared data/model mismatch")
    if manifest["max_records"] < config.max_records:
        raise ValueError("Cache contains fewer records than requested")
    if config.model_revision and config.model_revision != manifest["model_revision"]:
        raise ValueError("Model revision mismatch")
    root = Path(output) / config.key
    root.mkdir(parents=True, exist_ok=True)
    env = environment()
    protocol = dict(
        config=config.dict(),
        manifest_sha256=sha256(Path(prepared) / "manifest.json"),
        code_sha256=source_hash(),
        packages=env["packages"],
    )
    fingerprint = digest(protocol)
    if (root / "protocol.json").exists():
        if read_json(root / "protocol.json")["fingerprint"] != fingerprint:
            raise ValueError(
                "Code/data/config/package change: use a new output directory"
            )
        if (root / "finished.json").exists():
            return root
    else:
        write_json(
            root / "protocol.json",
            dict(
                protocol,
                fingerprint=fingerprint,
                prepared=str(Path(prepared).resolve()),
                environment=env,
            ),
        )
    seed_all(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    manifest["_tokenizer_path"] = str(Path(prepared) / "tokenizer")
    model, collate = build(config, manifest, device)
    groups = [
        dict(
            params=[
                p
                for n, p in model.named_parameters()
                if p.requires_grad and n.startswith("backbone.")
            ],
            lr=config.lr,
        ),
        dict(params=model.new_parameters(), lr=config.head_lr, weight_decay=0.0),
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=config.weight_decay)
    examples_per_update = config.batch * config.accumulation
    updates_per_epoch = math.ceil(len(data["train"]) / examples_per_update)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        int(config.warmup * updates_per_epoch * config.epochs),
        updates_per_epoch * config.epochs,
    )
    state = dict(
        epoch=0,
        next_group=0,
        step=0,
        best=-1.0,
        bad_epochs=0,
        threshold=0.5,
        history=[],
        elapsed=0.0,
        peak_vram_bytes=0 if device.type == "cuda" else None,
        sessions=0,
    )
    if (root / "last.pt").exists():
        saved = torch.load(root / "last.pt", map_location="cpu", weights_only=False)
        if saved["fingerprint"] != fingerprint:
            raise ValueError("Wrong checkpoint protocol")
        model.restore_trainable(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        state = saved["state"]
        restore_rng(saved["rng"])
    state["sessions"] = state.get("sessions", 0) + 1
    start = time.perf_counter()
    initial_step = state["step"]
    base_elapsed = state["elapsed"]

    def checkpoint():
        if device.type == "cuda":
            state["peak_vram_bytes"] = max(
                state.get("peak_vram_bytes") or 0, torch.cuda.max_memory_allocated()
            )
        state["elapsed"] = base_elapsed + time.perf_counter() - start
        save_torch(
            root / "last.pt",
            dict(
                fingerprint=fingerprint,
                model=model.trainable_state(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                state=dict(state),
                rng=rng_state(),
            ),
        )
        write_json(root / "progress.json", state)
        if mirror:
            dst = Path(mirror) / config.key
            dst.mkdir(parents=True, exist_ok=True)
            for name in ("last.pt", "best.pt", "protocol.json", "progress.json"):
                if (root / name).exists():
                    temp = dst / (name + ".tmp")
                    shutil.copy2(root / name, temp)
                    temp.replace(dst / name)

    while state["epoch"] < config.epochs and state["bad_epochs"] < config.patience:
        epoch = state["epoch"]
        order = np.random.default_rng(config.seed + epoch * 100003).permutation(
            len(data["train"])
        )
        for group in range(state["next_group"], updates_per_epoch):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            idx = order[group * examples_per_update : (group + 1) * examples_per_update]
            loss_sum = 0.0
            for lo in range(0, len(idx), config.batch):
                rows = [data["train"][i] for i in idx[lo : lo + config.batch]]
                batch = move(collate(rows), device)
                with device_context(device, config.precision):
                    out = model(batch)
                logits = out["logits"].float()
                labels = batch["labels"]
                loss = (
                    F.binary_cross_entropy_with_logits(logits, labels)
                    if DATASETS[config.dataset]["multilabel"]
                    else F.cross_entropy(logits, labels)
                )
                # Regularize only new trainable modules, never the base model.
                l2 = sum(p.float().square().sum() for p in model.new_parameters())
                objective = (loss + config.new_l2 * l2) * len(rows) / len(idx)
                if not torch.isfinite(objective):
                    raise FloatingPointError(
                        "Non-finite loss; checkpoint retains last completed update"
                    )
                objective.backward()
                loss_sum += loss.item() * len(rows)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                1.0,
                error_if_nonfinite=True,
            )
            optimizer.step()
            scheduler.step()
            state["step"] += 1
            state["next_group"] = group + 1
            if state["step"] % config.checkpoint_steps == 0:
                checkpoint()
            if max_updates and state["step"] - initial_step >= max_updates:
                checkpoint()
                return root
        # Preserve training RNG across validation so evaluation cannot change the next epoch.
        rng = rng_state()
        metrics, threshold, _ = evaluate_rows(
            model, data["dev"], collate, device, config
        )
        restore_rng(rng)
        score = primary(metrics, DATASETS[config.dataset]["multilabel"])
        record = dict(
            epoch=epoch + 1, step=state["step"], validation=metrics, threshold=threshold
        )
        state["history"].append(record)
        if score > state["best"]:
            state.update(best=score, bad_epochs=0, threshold=threshold)
            save_torch(
                root / "best.pt",
                dict(
                    model=model.trainable_state(),
                    fingerprint=fingerprint,
                    threshold=threshold,
                    validation=metrics,
                    epoch=epoch + 1,
                ),
            )
        else:
            state["bad_epochs"] += 1
        state["epoch"] += 1
        state["next_group"] = 0
        checkpoint()
        print(json.dumps(record), flush=True)
    checkpoint()
    summary = dict(
        best_validation=state["best"],
        epochs=state["epoch"],
        updates=state["step"],
        train_seconds=state["elapsed"],
        trainable_parameters=sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        total_parameters=sum(p.numel() for p in model.parameters()),
        peak_vram_bytes=state.get("peak_vram_bytes"),
        sessions=state["sessions"],
        timing_scope="Cumulative training-loop, validation and checkpoint time; excludes model loading and session downtime",
        checkpoint_bytes=(root / "best.pt").stat().st_size,
        fingerprint=fingerprint,
    )
    write_json(root / "finished.json", summary)
    if mirror:
        shutil.copy2(
            root / "finished.json", Path(mirror) / config.key / "finished.json"
        )
    model = optimizer = scheduler = None
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return root


def restore_run(root, prepared=None):
    root = Path(root)
    protocol = read_json(root / "protocol.json")
    if not (root / "finished.json").exists():
        raise ValueError("Training is not finished; resume it before evaluation")
    if source_hash() != protocol["code_sha256"]:
        raise ValueError(
            "Evaluation code differs from training; restore the original repository commit"
        )
    prepared = Path(prepared or protocol["prepared"])
    if sha256(prepared / "manifest.json") != protocol["manifest_sha256"]:
        raise ValueError("Prepared manifest differs from training")
    manifest, data = load_prepared(prepared)
    config = Run(**protocol["config"])
    seed_all(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest["_tokenizer_path"] = str(prepared / "tokenizer")
    model, collate = build(config, manifest, device)
    saved = torch.load(root / "best.pt", map_location="cpu", weights_only=False)
    if saved["fingerprint"] != protocol["fingerprint"]:
        raise ValueError("Checkpoint fingerprint mismatch")
    model.restore_trainable(saved["model"])
    model.eval()
    return model, collate, device, config, manifest, data, saved


def test_run(root, prepared=None, split="test"):
    model, collate, device, config, manifest, data, saved = restore_run(root, prepared)
    rows = data[split]
    metrics, threshold, z = evaluate_rows(
        model, rows, collate, device, config, saved["threshold"]
    )
    p = probabilities(z, DATASETS[config.dataset]["multilabel"])
    write_json(
        Path(root) / f"{split}_metrics.json",
        dict(
            metrics=metrics,
            threshold=threshold,
            fingerprint=saved["fingerprint"],
            split_sha256=manifest["files"][split],
        ),
    )
    write_jsonl(
        Path(root) / f"{split}_predictions.jsonl",
        [
            dict(
                id=r["id"],
                group=r["group"],
                label=r["label"],
                logits=zi.tolist(),
                probabilities=pi.tolist(),
                threshold=threshold,
            )
            for r, zi, pi in zip(rows, z, p)
        ],
    )
    return metrics
