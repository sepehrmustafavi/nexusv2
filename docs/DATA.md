# Data and resource contracts

## Dataset sources and labels

| Name | Source/config | Ordered classes |
|---|---|---|
| IMDb | stanfordnlp/imdb | negative, positive |
| SST-5 | SetFit/sst5, sentence-level HF conversion | very negative, negative, neutral, positive, very positive |
| TweetEval | cardiffnlp/tweet_eval, sentiment | negative, neutral, positive |
| SemEval14 | official Restaurant XML | negative, neutral, positive |
| MAMS | siat-nlp/MAMS-for-ABSA, MAMS-ATSA/raw | negative, neutral, positive |
| GoEmotions | google-research-datasets/go_emotions, simplified | official 27 emotions followed by neutral |

HF conversions are named explicitly rather than represented as author-hosted
originals. Their exact revision and actual counts are saved. SST uses sentence
roots only; no phrase-expanded training. IMDb uses only labeled training/test,
with 10% training groups reserved for dev (seed 2026). SemEval excludes `conflict`
from every split and reports removals, then creates 15% dev by sentence groups
(seed 2026). MAMS uses official train/val/test. GoEmotions retains all 28 labels
with BCE/sigmoid; no forced argmax or seven-emotion collapse.

Official splits are preserved where available. Cross-split normalized-text
matches are audited and reported, not silently removed from a published test set.
Constructed IMDb/SemEval train/dev splits cannot share normalized sentence groups.
The paper should disclose official-split overlap if the audit finds it.

For target tasks, offsets must exactly match the XML term. Windows are centered
on the target when needed, and must retain the entire target span. Target-free
long inputs use the first allowed tokens. Grounding is limited to visible token
offsets; special tokens and padding are excluded. No extra target tokens or
knowledge facts are appended to the text encoder input.

## Normalized knowledge JSON

```json
{
  "source": "SenticNet",
  "version": "8",
  "fields": ["polarity", "introspection", "temper", "attitude", "sensitivity"],
  "entries": {
    "good": [0.8, 0.6, null, 0.0, 0.2]
  }
}
```

Numbers must be finite and in [-1,1] according to resource semantics. `null`
means unavailable; a real `0.0` is available. The above values demonstrate the
schema only and are not a redistributed SenticNet entry. At least one semantic
attribute must be available for a record to be retained. Lexicon empty at input
is an error. Source metadata is versioned and is not a truth/confidence score.

Canonicalization casefolds a separate lookup form and handles underscores and
apostrophes. Original text is unchanged. Whitespace/hyphen-separated phrases
can match underscore concepts; punctuation-separated unrelated words cannot be
joined into a phrase. Candidate spans are accepted globally longest-first, then
by start offset, then lexical concept name; overlaps are excluded and the first
32 accepted candidates are retained. Occurrences are returned in text order.
Repeated mentions are distinct. Colliding canonical concepts are resolved by
lexicographic priority and marked ambiguous. This is not contextual WSD.

## Prepared example

Each JSONL row includes original `text`, `id`, sentence `group`, `label`, optional
character-offset `target`, token IDs, visible/special/target masks and offsets,
plus independent knowledge records. Each record carries concept, original span,
visible token positions, attributes, availability, lookup metadata and provenance.

A manifest ties the dataset/model IDs and SHAs, raw source hashes, split counts,
truncation and lookup coverage, resource SHA, schema and maximum record count.
Do not edit a cached file without producing a separate preparation directory.

## SenticVec

English JSON keys are lemmatized forms such as `love` and `love#NOUN`, each mapped
to a 19-value vector (or a dimension-indexed dictionary). The two vectors are
concatenated to 38 features; unknown entries use zero vectors as in the paper.
spaCy model metadata and package version are recorded. POS tags/lemmas are
computed once and reused for all seeds. No neural encoder is present in this
external MLP baseline. Check resource upstream corpus overlap before making
claims about unseen supervision.

## Manual behavioral and grounding audit

`behavior-template` writes reviewable examples, never automatically validated
labels. Before scoring, supply `reviewed: true`, `phenomenon`, correct target
offsets and task-compatible labels. Targeted templates use ABSA's class order.
For other tasks provide a separate compatible reviewed JSONL. Keep paired
examples in the same `group`; original/revised inputs are processed independently.

`audit-sample` produces blank annotation fields for grounding correctness and
contextual relevance. Human judgment is additional evidence; the tool does not
invent annotation scores or inter-annotator agreement.
