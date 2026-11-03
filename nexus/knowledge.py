"""Deterministic occurrence grounding; resource values never use task labels."""

import ast
import math
import re
from pathlib import Path

from .util import read_json, write_json, sha256

WORDS = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
SENTIC_FIELDS = ("polarity", "introspection", "temper", "attitude", "sensitivity")


def canonical(text):
    return tuple(
        m.group().casefold().replace("’", "'")
        for m in WORDS.finditer(text.replace("_", " "))
    )


class Knowledge:
    def __init__(self, path):
        self.path = str(path)
        self.sha = sha256(path)
        self.raw = read_json(path)
        self.fields = self.raw["fields"]
        self.source = self.raw["source"]
        self.version = self.raw["version"]
        if not self.fields or not self.source or not self.version:
            raise ValueError("Resource needs fields, source and version")
        self.entries = {}
        self.trie = {}
        if not self.raw["entries"]:
            raise ValueError("Empty resource is not a valid research knowledge base")
        for name, values in sorted(self.raw["entries"].items()):
            key = canonical(name)
            if not key:
                continue
            if len(values) != len(self.fields):
                raise ValueError(f"Attribute schema mismatch for {name}")
            mask = [v is not None for v in values]
            vals = [0.0 if v is None else float(v) for v in values]
            if not all(math.isfinite(v) and -1 <= v <= 1 for v in vals):
                raise ValueError(f"Attributes must be finite in [-1,1]: {name}")
            if not any(mask):
                continue
            # Lexicographic priority is explicit and independent of iteration order.
            if key not in self.entries:
                self.entries[key] = dict(
                    concept=name, values=vals, available=mask, ambiguity=0
                )
            else:
                self.entries[key]["ambiguity"] = 1
            node = self.trie
            for word in key:
                node = node.setdefault(word, {})
            node[None] = key

    def ground(self, text, offsets, valid, max_records=32):
        words = list(WORDS.finditer(text))
        norm = [w.group().casefold().replace("’", "'") for w in words]
        candidates = []
        for i in range(len(words)):
            node = self.trie
            for j in range(i, len(words)):
                node = node.get(norm[j])
                if node is None:
                    break
                if j > i and not re.fullmatch(
                    r"[\s_-]*", text[words[j - 1].end() : words[j].start()]
                ):
                    break
                if None not in node:
                    continue
                start, end = words[i].start(), words[j].end()
                positions = [
                    t
                    for t, ((a, b), v) in enumerate(zip(offsets, valid))
                    if v and b > start and a < end
                ]
                # Reject candidates partially outside the visible encoder window.
                if not positions:
                    continue
                visible_start = min(offsets[t][0] for t in positions)
                visible_end = max(offsets[t][1] for t in positions)
                if visible_start > start or visible_end < end:
                    continue
                item = dict(self.entries[node[None]])
                item.update(
                    start=start,
                    end=end,
                    positions=positions,
                    source=self.source,
                    version=self.version,
                    metadata=[1.0, float(item["ambiguity"])],
                )
                candidates.append(item)
        accepted, occupied = [], set()
        # Global longest match first, then original offset, then concept identity.
        for item in sorted(
            candidates,
            key=lambda r: (-(r["end"] - r["start"]), r["start"], r["concept"]),
        ):
            chars = set(range(item["start"], item["end"]))
            if not chars.intersection(occupied):
                accepted.append(item)
                occupied.update(chars)
                if len(accepted) == max_records:
                    break
        return sorted(accepted, key=lambda r: (r["start"], r["end"], r["concept"]))


def convert_senticnet(source, output, version):
    """Read data-only Python dictionaries via literal_eval; never execute resource code.

    Official SenticNet Python records: 4 sentics, 2 mood tags, polarity label,
    polarity intensity, then semantic links. Only declared numeric affective
    attributes are retained; relation links are not treated as sentiment.
    """
    path = Path(source)
    if path.suffix == ".json":
        raw = read_json(path)
    else:
        tree = ast.parse(path.read_text(encoding="utf8"))
        raw = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "senticnet" for t in node.targets
            ):
                raw = ast.literal_eval(node.value)
            elif (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Subscript)
            ):
                target = node.targets[0]
                if (
                    isinstance(target.value, ast.Name)
                    and target.value.id == "senticnet"
                ):
                    if raw is None:
                        raw = {}
                    raw[ast.literal_eval(target.slice)] = ast.literal_eval(node.value)
        if raw is None:
            raise ValueError("Expected a data-only senticnet = {...} assignment")
    entries = {}
    for concept, item in raw.items():
        if isinstance(item, dict):
            sentics = item.get("sentics", item)
            polarity = item.get(
                "polarity_value", item.get("polarity_intense", item.get("polarity"))
            )
            values = [polarity] + [sentics.get(k) for k in SENTIC_FIELDS[1:]]
        elif isinstance(item, (list, tuple)) and len(item) >= 8:
            values = [item[7], *item[:4]]
        else:
            raise ValueError(f"Unrecognized SenticNet schema at {concept}")
        entries[concept] = [None if v is None else float(v) for v in values]
    write_json(
        output,
        dict(
            source="SenticNet",
            version=str(version),
            fields=list(SENTIC_FIELDS),
            original_sha256=sha256(path),
            entries=entries,
        ),
    )
    Knowledge(output)  # Fail immediately on a wrong file or undocumented value range.
