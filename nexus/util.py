import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import torch


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf8",
    )
    os.replace(tmp, path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def read_jsonl(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_torch(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def source_hash():
    return digest(
        {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    )


def container_limits():
    def value(path):
        try:
            return Path(path).read_text().strip()
        except OSError:
            return None

    quota = value("/sys/fs/cgroup/cpu.max")
    cpu_quota = None
    if quota and not quota.startswith("max"):
        a, b = quota.split()
        cpu_quota = int(a) / int(b)
    elif not quota:
        a = value("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        b = value("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if a and b and int(a) > 0:
            cpu_quota = int(a) / int(b)
    memory = value("/sys/fs/cgroup/memory.max") or value(
        "/sys/fs/cgroup/memory/memory.limit_in_bytes"
    )
    return dict(
        cpu_quota_cores=cpu_quota,
        memory_limit_bytes=int(memory) if memory and memory != "max" else None,
        cpu_affinity_count=len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
    )


def environment():
    packages = {}
    for name in (
        "torch",
        "transformers",
        "peft",
        "datasets",
        "numpy",
        "scikit-learn",
        "accelerate",
        "spacy",
        "scipy",
        "tokenizers",
        "sentencepiece",
        "protobuf",
        "safetensors",
        "psutil",
        "huggingface-hub",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        git = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        git = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "container_limits": container_limits(),
        "system_ram_bytes": __import__("psutil").virtual_memory().total,
        "packages": packages,
        "git_commit": git,
        "cuda_runtime": torch.version.cuda,
        "gpu": [
            {
                "name": torch.cuda.get_device_name(i),
                "vram_bytes": torch.cuda.get_device_properties(i).total_memory,
                "compute_capability": list(torch.cuda.get_device_capability(i)),
            }
            for i in range(torch.cuda.device_count())
        ],
    }
