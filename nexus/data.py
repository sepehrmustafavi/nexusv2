"""Pinned sources, sentence-group splits, visible offsets, shared cached records."""

import xml.etree.ElementTree as ET
from pathlib import Path

import torch
from sklearn.model_selection import train_test_split, GroupShuffleSplit

from .config import DATASETS, MODELS
from .knowledge import Knowledge
from .util import digest, read_json, write_json, read_jsonl, write_jsonl, sha256

LABELS = {
    "imdb": ["negative", "positive"],
    "sst5": ["very negative", "negative", "neutral", "positive", "very positive"],
    "tweet_eval": ["negative", "neutral", "positive"],
    "semeval14": ["negative", "neutral", "positive"],
    "mams": ["negative", "neutral", "positive"],
    "goemotions": [
        "admiration",
        "amusement",
        "anger",
        "annoyance",
        "approval",
        "caring",
        "confusion",
        "curiosity",
        "desire",
        "disappointment",
        "disapproval",
        "disgust",
        "embarrassment",
        "excitement",
        "fear",
        "gratitude",
        "grief",
        "joy",
        "love",
        "nervousness",
        "optimism",
        "pride",
        "realization",
        "relief",
        "remorse",
        "sadness",
        "surprise",
        "neutral",
    ],
}
HF = {
    "imdb": ("stanfordnlp/imdb", None),
    "sst5": ("SetFit/sst5", None),
    "tweet_eval": ("cardiffnlp/tweet_eval", "sentiment"),
    "goemotions": ("google-research-datasets/go_emotions", "simplified"),
}
MAMS_REV = "cddcdb0f423b3fdb2c76b70744737abed3a00d17"


def parse_absa(path, split):
    root = ET.parse(path).getroot()
    rows, removed = [], 0
    for sentence in root.iter("sentence"):
        text = sentence.findtext("text")
        if text is None:
            continue
        group = digest(" ".join(text.casefold().split()))[:24]
        for i, aspect in enumerate(sentence.findall("./aspectTerms/aspectTerm")):
            polarity = aspect.attrib["polarity"]
            if polarity == "conflict":
                removed += 1
                continue
            if polarity not in ("negative", "neutral", "positive"):
                raise ValueError(f"Unsupported polarity: {polarity}")
            start, end = int(aspect.attrib["from"]), int(aspect.attrib["to"])
            if text[start:end] != aspect.attrib["term"] or end <= start:
                raise ValueError(f"Invalid gold target offsets in {path}")
            rows.append(
                dict(
                    id=f"{split}:{sentence.attrib.get('id', group)}:{i}",
                    group=group,
                    text=text,
                    target=[start, end],
                    label=["negative", "neutral", "positive"].index(polarity),
                )
            )
    return rows, removed


def load_raw(task, raw_dir=None):
    """Return train/dev/test; no test data is used to construct dev."""
    provenance = {"dataset": task, "label_names": LABELS[task], "split_seed": 2026}
    if task in HF:
        from datasets import load_dataset
        from huggingface_hub import HfApi

        repo, subset = HF[task]
        revision = HfApi().dataset_info(repo).sha
        ds = (
            load_dataset(repo, subset, revision=revision)
            if subset
            else load_dataset(repo, revision=revision)
        )
        data = {}
        for split in ("train", "validation", "test"):
            if split not in ds:
                continue
            items = []
            for i, r in enumerate(ds[split]):
                text = r.get("text", r.get("sentence"))
                labels = r.get("labels") if task == "goemotions" else int(r["label"])
                y = (
                    [int(j in labels) for j in range(28)]
                    if task == "goemotions"
                    else labels
                )
                items.append(
                    dict(
                        id=f"{split}:{r.get('id', i)}",
                        group=digest(" ".join(text.casefold().split()))[:24],
                        text=text,
                        target=None,
                        label=y,
                    )
                )
            data["dev" if split == "validation" else split] = items
        if task == "imdb":
            # Group exact duplicate texts before stratified splitting.
            unique = {}
            for r in data["train"]:
                unique.setdefault(r["group"], []).append(r)
            groups = sorted(unique)
            a, b = train_test_split(
                groups,
                test_size=0.1,
                random_state=2026,
                stratify=[unique[g][0]["label"] for g in groups],
            )
            data["train"] = [r for g in a for r in unique[g]]
            data["dev"] = [r for g in b for r in unique[g]]
        provenance.update(repo=repo, subset=subset, revision=revision)
    elif task in ("mams", "semeval14"):
        raw_dir = Path(raw_dir or f"data/raw/{task}")
        if task == "mams":
            import urllib.request

            raw_dir.mkdir(parents=True, exist_ok=True)
            for filename in ("train.xml", "val.xml", "test.xml"):
                path = raw_dir / filename
                if not path.exists():
                    url = f"https://raw.githubusercontent.com/siat-nlp/MAMS-for-ABSA/{MAMS_REV}/data/MAMS-ATSA/raw/{filename}"
                    with urllib.request.urlopen(url, timeout=120) as src:
                        path.write_bytes(src.read())
            provenance["revision"] = MAMS_REV
        needed = ["train.xml", "test.xml"] + (["val.xml"] if task == "mams" else [])
        if any(not (raw_dir / n).exists() for n in needed):
            raise FileNotFoundError(
                "Place official Restaurant XML as train.xml/test.xml in " + str(raw_dir)
            )
        data, removed = {}, {}
        for name in needed:
            split = {"train.xml": "train", "val.xml": "dev", "test.xml": "test"}[name]
            data[split], removed[split] = parse_absa(raw_dir / name, split)
        if task == "semeval14":
            rows = data["train"]
            a, b = next(
                GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=2026).split(
                    rows, groups=[r["group"] for r in rows]
                )
            )
            data["train"], data["dev"] = [rows[i] for i in a], [rows[i] for i in b]
        provenance.update(
            raw_sha256={n: sha256(raw_dir / n) for n in needed},
            removed_conflict=removed,
            unit="sentence-target pair",
        )
    else:
        raise ValueError(task)
    # Audit rather than silently alter published train/test partitions.
    sets = {s: {r["group"] for r in rows} for s, rows in data.items()}
    provenance["cross_split_duplicate_text_groups"] = {
        f"{a}:{b}": len(sets[a] & sets[b])
        for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]
    }
    if sets["train"] & sets["dev"] and task in ("imdb", "semeval14"):
        raise ValueError("Constructed validation overlaps training sentences")
    provenance["counts"] = {s: len(rows) for s, rows in data.items()}
    return data, provenance


def tokenize_row(row, tokenizer, knowledge, length, max_records):
    text = row["text"]
    plain = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = plain["input_ids"], plain["offset_mapping"]
    budget = length - tokenizer.num_special_tokens_to_add(pair=False)
    start = 0
    if len(ids) > budget and row.get("target"):
        a, b = row["target"]
        target_positions = [i for i, (s, e) in enumerate(offsets) if e > a and s < b]
        if (
            not target_positions
            or target_positions[-1] - target_positions[0] + 1 > budget
        ):
            raise ValueError("Target cannot fit into the visible window")
        center = (target_positions[0] + target_positions[-1]) // 2
        start = max(0, min(len(ids) - budget, center - budget // 2))
    # Fast-tokenizer post processing preserves original offsets while adding
    # model-specific BOS/EOS/CLS/SEP. prepare_for_model cannot build a special
    # token mask from raw IDs for all fast tokenizers.
    encoding = plain.encodings[0]
    encoding.truncate(start + budget, direction="right")
    encoding.truncate(budget, direction="left")
    packed = tokenizer.backend_tokenizer.post_process(encoding, add_special_tokens=True)
    packed_offsets = packed.offsets
    valid = [
        not bool(s) and b > a
        for s, (a, b) in zip(packed.special_tokens_mask, packed_offsets)
    ]
    if not any(valid):
        raise ValueError("No valid visible text tokens")
    target = [False] * len(valid)
    if row.get("target"):
        a, b = row["target"]
        target = [v and e > a and s < b for v, (s, e) in zip(valid, packed_offsets)]
        if not any(target):
            raise ValueError("Target was lost in truncation")
    records = (
        knowledge.ground(text, packed_offsets, valid, max_records) if knowledge else []
    )
    return dict(
        row,
        input_ids=packed.ids,
        valid=valid,
        target_mask=target,
        records=records,
        offsets=packed_offsets,
        truncated=len(ids) > budget,
    )


def prepare(
    task, model, resource, output="data/prepared", raw_dir=None, max_records=32
):
    from transformers import AutoTokenizer
    from huggingface_hub import HfApi

    out = Path(output) / task / model
    if (out / "manifest.json").exists():
        manifest, _ = load_prepared(out)
        if (
            manifest["knowledge_sha256"] != sha256(resource)
            or manifest["max_records"] != max_records
        ):
            raise ValueError(
                "Prepared cache uses another resource/protocol; use another output path"
            )
        return out
    raw_path = Path(output) / task / "raw"
    if (raw_path / "manifest.json").exists():
        provenance = read_json(raw_path / "manifest.json")
        data = {
            s: read_jsonl(raw_path / f"{s}.jsonl") for s in ("train", "dev", "test")
        }
        if any(sha256(raw_path / f"{s}.jsonl") != provenance["files"][s] for s in data):
            raise ValueError("Raw cache changed")
    else:
        data, provenance = load_raw(task, raw_dir)
        for split, rows in data.items():
            write_jsonl(raw_path / f"{split}.jsonl", rows)
        provenance["files"] = {s: sha256(raw_path / f"{s}.jsonl") for s in data}
        write_json(raw_path / "manifest.json", provenance)
    model_revision = HfApi().model_info(MODELS[model]).sha
    tokenizer = AutoTokenizer.from_pretrained(
        MODELS[model], revision=model_revision, use_fast=True
    )
    if not tokenizer.is_fast:
        raise ValueError("Offset alignment requires a fast tokenizer")
    tokenizer.padding_side = "right"
    kg = Knowledge(resource)
    files, stats = {}, {}
    for split, rows in data.items():
        prepared = [
            tokenize_row(r, tokenizer, kg, DATASETS[task]["length"], max_records)
            for r in rows
        ]
        write_jsonl(out / f"{split}.jsonl", prepared)
        files[split] = sha256(out / f"{split}.jsonl")
        stats[split] = dict(
            count=len(rows),
            truncated=sum(r["truncated"] for r in prepared),
            with_knowledge=sum(bool(r["records"]) for r in prepared),
            label_counts=[
                sum(
                    r["label"][i] if DATASETS[task]["multilabel"] else r["label"] == i
                    for r in rows
                )
                for i in range(DATASETS[task]["classes"])
            ],
            sentence_groups=len({r["group"] for r in rows}),
            records=sum(len(r["records"]) for r in prepared),
        )
    tokenizer.save_pretrained(out / "tokenizer")
    write_json(
        out / "manifest.json",
        dict(
            dataset=task,
            model=model,
            model_id=MODELS[model],
            model_revision=model_revision,
            knowledge_sha256=kg.sha,
            knowledge_source=kg.source,
            knowledge_version=kg.version,
            fields=kg.fields,
            max_records=max_records,
            label_names=LABELS[task],
            files=files,
            stats=stats,
            raw=provenance,
            tokenizer_sha256={
                p.name: sha256(p)
                for p in sorted((out / "tokenizer").iterdir())
                if p.is_file()
            },
            preprocessing="visible-offsets-v2",
        ),
    )
    return out


def load_prepared(path):
    path = Path(path)
    manifest = read_json(path / "manifest.json")
    data = {}
    for name, h in manifest.get("tokenizer_sha256", {}).items():
        if sha256(path / "tokenizer" / name) != h:
            raise ValueError("Modified tokenizer cache")
    for s, h in manifest["files"].items():
        if sha256(path / f"{s}.jsonl") != h:
            raise ValueError(f"Corrupt/modified prepared split: {s}")
        data[s] = read_jsonl(path / f"{s}.jsonl")
    return manifest, data


class Collate:
    def __init__(
        self, pad, attributes, multilabel=False, max_records=32, use_knowledge=True
    ):
        self.use_knowledge = use_knowledge
        self.pad, self.attributes, self.multilabel, self.max_records = (
            pad,
            attributes,
            multilabel,
            max_records,
        )

    def __call__(self, rows):
        b, t = len(rows), max(len(r["input_ids"]) for r in rows)
        m = (
            max(1, min(self.max_records, max(len(r["records"]) for r in rows)))
            if self.use_knowledge
            else 1
        )
        result = dict(
            input_ids=torch.full((b, t), self.pad, dtype=torch.long),
            attention_mask=torch.zeros(b, t, dtype=torch.long),
            valid=torch.zeros(b, t, dtype=torch.bool),
            target=torch.zeros(b, t, dtype=torch.bool),
            spans=torch.zeros(b, m, t, dtype=torch.bool),
            present=torch.zeros(b, m, dtype=torch.bool),
            attributes=torch.zeros(b, m, self.attributes),
            available=torch.zeros(b, m, self.attributes),
            metadata=torch.zeros(b, m, 2),
            labels=torch.tensor(
                [r["label"] for r in rows],
                dtype=torch.float32 if self.multilabel else torch.long,
            ),
        )
        for i, r in enumerate(rows):
            n = len(r["input_ids"])
            result["input_ids"][i, :n] = torch.tensor(r["input_ids"])
            result["attention_mask"][i, :n] = 1
            result["valid"][i, :n] = torch.tensor(r["valid"])
            result["target"][i, :n] = torch.tensor(r["target_mask"])
            for j, record in enumerate(r["records"][:m] if self.use_knowledge else []):
                result["present"][i, j] = True
                result["spans"][i, j, record["positions"]] = True
                result["attributes"][i, j] = torch.tensor(record["values"])
                result["available"][i, j] = torch.tensor(record["available"])
                result["metadata"][i, j] = torch.tensor(record["metadata"])
        return result
