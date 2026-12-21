# NEXUS v2 — reproducible sentiment-analysis evaluation

**Context-gated knowledge integration for sentiment analysis.** NEXUS is retained
as the project identifier. The revised model does not claim symbolic reasoning.

This repository implements the revised methodology and the agreed lean evaluation.
It trains separate classifiers per task; it does not claim one set of weights
solves all sentiment tasks. Knowledge traces describe the external-knowledge
branch, not the complete reasoning of the language encoder.

## What is implemented

- Six datasets: IMDb, SST-5, TweetEval sentiment, SemEval-2014 Restaurant
  aspect-term polarity, MAMS-ATSA, and 28-label GoEmotions.
- DeBERTa-v3-base on all six, with optional RoBERTa-base on SST-5, MAMS and GoEmotions.
- Independent text logits plus bounded, context-selected knowledge contributions.
- LoRA as the reference adaptation policy, with optional Flexible-TADA and DoRA comparisons.
- Matched Static Fusion baseline, three planned training ablations and optional SenticVec MLP.
- Separate validation tuning and final test scoring; three seeds: **11, 29, 47**.
- Exact optimizer-boundary resume, prediction traces, recomputed interventions,
  knowledge corruption/dropout, Amazon transfer, behavioral sets, paired statistics,
  timing and Chapter 4 CSV/JSON exports.

No benchmark accuracy or GPU runtime is bundled. Offline tests use randomly
initialized tiny models and synthetic fixtures. See [VALIDATION.md](VALIDATION.md).

[راهنمای کوتاه فارسی](docs/README.fa.md)

## Installation

Use Python 3.10–3.12 (the offline validation environment uses 3.12).
Install an appropriate CUDA PyTorch build **before** the project; retain a compatible
GPU-enabled installation supplied by the notebook service. Check GPU availability:

```bash
git clone https://github.com/sepehrmustafavi/nexusv2.git
cd nexusv2
python -m pip install -e .
python -m pip install pytest
python -m nexus environment --output reports/environment.json
python -m pytest -q
```

The environment command records the actual GPU, VRAM, CPU count, RAM, CUDA,
package versions, container CPU/RAM limits when exposed, and git commit.
Host-visible CPU/RAM totals are distinguished from container allocations. Do not describe another machine's resources as
the resources allocated to the notebook. Freeze the complete observed environment
with `python -m pip freeze > environment-lock.txt` after installation.
If running optional SenticVec, install its spaCy dependencies before HPO;
package versions are part of each run fingerprint and must remain stable.

## Required external inputs

Data/model/resource downloads need internet access on the execution machine.
Research resources are not redistributed here; obtain them under their own terms.
**Do not substitute the old pilot's SenticNet 6 package for SenticNet 8.**

1. Obtain the **SenticNet 8 English data-only Python dictionary or JSON equivalent**
   from the [official resource site](https://sentic.net/downloads/). The importer
   supports the standard numeric record layout and named `sentics` attributes.
   RDF/XML/OWL must first be exported to the documented JSON schema; it is not
   silently interpreted as Python. Set the version to the actual downloaded release.
   The unversioned publisher download now contains version 9. For this version-8
   protocol, a [July 2025 research mirror](https://github.com/emmagarcia08/fake-news-and-filter-bubble-analysis/blob/79ad691d14c88f2d6c5109783714e27dd5da68e1/sentiment_analysis/senticnet.py)
   accompanies a thesis that identifies its source as SenticNet 8. Its data-only
   file SHA256 is `7d19c6f63f809200a05baf432a66d587cd46d9f91961e2175ffd7dafe7901005`
   and it yields 295,293 records before canonicalization.
2. For SemEval, obtain official Restaurant training/test XML from
   [SemEval-2014 Task 4](https://alt.qcri.org/semeval2014/task4/), and place them as
   `data/raw/semeval14/train.xml` and `data/raw/semeval14/test.xml`.
3. For the external SenticVec comparison, obtain the released English general+POS
   JSON from [the authors' repository](https://github.com/SenticNet/SenticVec).
   The helper `python scripts/fetch_assets.py senticvec` downloads the official ZIP.
   If the host is unavailable, obtain the same release manually. The code fails
   rather than substituting another lexicon.

```bash
python -m nexus convert-knowledge \
  --input /path/to/senticnet8.py \
  --version 8 --output data/resources/senticnet8.json
```

All source and prepared files receive SHA256 fingerprints. Missing attributes
remain distinct from real zeros. No prediction labels enter grounding.
See [data and resources](docs/DATA.md) for label maps and input schemas.

## Prepare the data

Prepare the two representative tasks once for the main encoder:

```bash
python -m nexus prepare --dataset mams --model deberta \
  --resource data/resources/senticnet8.json
python -m nexus prepare --dataset goemotions --model deberta \
  --resource data/resources/senticnet8.json
```

MAMS is fetched from a pinned author-repository commit. HF dataset/model revisions
are resolved once and saved; subsequent preparation reuses and verifies the cache.

Continue directly to validation tuning below; a pilot is not required. Repeat a
bounded training/tuning command to resume it. Omitting `--max-updates` trains to
early stopping. BF16 requires compatible CUDA; CPU tests use FP32. A final partial
accumulation is weighted by its actual number of examples. Runtime estimates
must use measurements from the actual campaign; no daily free quota is assumed.

## Supplemental knowledge-record deletion evaluation

The completed predictive paper scope covers IMDb, SST-5, SemEval-2014 Restaurant,
and MAMS-ATSA. It contains 36 matched evaluations and nine MAMS ablations.
The six-dataset, 72-run template below remains available as the broader reference.

Run the supplemental analysis against a completed, read-only campaign. Use the
original training package on `PYTHONPATH` so restoration verifies the unchanged
training source and checkpoint fingerprints. This runner lives outside that
package. Use separate output folders for the pilot and full phases.

```bash
PYTHONPATH=/path/to/original-training-source python knowledge_deletion.py \
  --campaign /path/to/saved/nexus-campaign \
  --output /path/to/private/pilot \
  --phase pilot --revision <analysis-commit-sha>
```

The pilot takes 12 test examples per run. The full phase uses 150 and is invoked
with `--phase full` and a fresh output folder. Both use MAMS and SemEval-2014,
NEXUS and Static Fusion, and seeds 11, 29, and 47. Sampling hashes test IDs
before scoring. The primary descriptive endpoint averages the signed reduction
in the fixed winner–runner-up margin over deletion fractions 0.10, 0.25, 0.50,
and 0.75. It compares top-ranked deletion with five matched random orders
within each model. Reverse ordering and fixed-coefficient results remain in
the curves. The cross-model contrast pairs the within-model effects by sample
and seed. This post hoc diagnostic addresses fidelity to the knowledge branch.
It does not establish human plausibility or token-level faithfulness.
Keep all traces and predictions in private result storage.

## Reference evaluation: tune, freeze, train, test

The default protocol uses one backbone and matched comparisons on all six datasets.

| Block | Final training jobs |
|---|---:|
| DeBERTa + LoRA: 6 datasets × Text-only / Static Fusion / NEXUS × 3 seeds | 54 |
| DeBERTa + LoRA: MAMS and GoEmotions × context-free / no-gate / unbounded × 3 seeds | 18 |
| Total | 72 |

The **18 validation searches** each compare two learning rates with seed 11.
The 18 winning trials are reused as final runs, leaving **90 distinct training
jobs** total. No pilot stage is required. For each dataset, the three main
methods share the prepared examples, backbone revision, seeds and tuning budget.

Optional blocks must be declared before looking at test results. Pass the same
flags to both the HPO generator and the final plan command:

| Flag | Additional final jobs | Additional distinct training jobs with HPO |
|---|---:|---:|
| `--roberta`: all three main methods on SST-5, MAMS and GoEmotions | 27 | 36 |
| `--flex`: paired Text-only / NEXUS on MAMS and GoEmotions | 12 | 16 |
| `--dora`: paired Text-only / NEXUS on MAMS and GoEmotions | 12 | 16 |
| `--senticvec`: external MLP on SST-5 and TweetEval | 6 | 6 |

1. Prepare all required task/backbone combinations (same `prepare` command).
2. Generate HPO configurations:

```bash
python scripts/make_hpo_configs.py
```

3. For each generated config, run the equal-budget validation search. Example:

```bash
python -m nexus tune --config configs/hpo/deberta-mams-nexus-lora.json \
  --prepared data/prepared/mams/deberta --output runs --max-updates 200
```

Repeat until both trials finish and a selection file is written. This command
**never scores test predictions**. It may advance part of one trial, or finish one
and advance the other. Controlled ablations inherit the selected full-NEXUS rate.
See [protocol](docs/PROTOCOL.md) for fixed settings and fair comparison boundaries.

4. Freeze the final run plan after all required selections exist:

```bash
python -m nexus plan --selections selections --output configs/final.json
python -m nexus status --plan configs/final.json --output runs
```

`configs/plan.json` is the protocol template; it is **not** a tuned final plan.
Archive `selections/` and `configs/final.json` with your research artifacts before
testing. Do not change choices after reading test scores.

5. Advance one final job interactively:

```bash
python -m nexus next --plan configs/final.json --output runs --max-updates 200
```

Each invocation advances the next unfinished job. It does not start background
workers or bypass notebook session limits. Main training uses checkpointed
optimizer, scheduler, RNG, epoch permutation, and progress position.

6. Once the final choices are frozen and selected jobs finish, score only selected
runs (the helper defaults to one evaluation per invocation):

```bash
python scripts/evaluate_selected.py --plan configs/final.json --runs runs --limit 1
python -m nexus report --plan configs/final.json --runs runs --output reports
```

For one known run:

```bash
python -m nexus test --run runs/EXACT_RUN_DIRECTORY
```

Do **not** recursively score every HPO candidate. The report reads only the frozen
plan, rejects config/data/code mismatches, mixed seed protocols and duplicate
seeds, and flags incomplete groups and missing analyses in `inventory.json`.
The frozen plan binds HPO source/data fingerprints. Code changes require a new
campaign; existing checkpoints are not silently migrated across implementations.

## SenticVec external baseline

This is a paper-based reimplementation of Eqs. (9)–(11), **not an assertion that
an unpublished author training implementation has been reproduced exactly**.
It uses general and POS-specific 19-dimensional vectors, learned POS embeddings,
two tokenwise ReLU layers of width 100, masked mean pooling, and an output layer.
It has no language-model backbone. It runs on SST-5 and TweetEval, preserving their
5/3-class inventories. These benchmark choices differ from the paper's experiments.

```bash
python -m pip install -r requirements-senticvec.txt
python -m spacy download en_core_web_sm
python -m nexus senticvec-prepare --dataset sst5 --lexicon /path/to/english.json
python -m nexus senticvec-prepare --dataset tweet_eval --lexicon /path/to/english.json
python -m nexus senticvec-train --prepared data/senticvec/sst5 --seed 11 \
  --output runs --max-updates 200
```

Its maximum is 50 epochs, Adam LR 1e-3, half-rate every 10 epochs, batch 20,
validation-accuracy early stopping (patience 5). POS embedding dimension 10 and
patience are explicit implementation choices. Data/resource/spaCy versions are
fingerprinted. Preserve the downloaded lexicon and inspect its upstream training
corpora for resource/benchmark overlap; frozen external knowledge does not imply
absence of upstream supervision. SenticVec input requires 19 finite values per
entry; malformed resources fail immediately.

## Explanation, robustness, and efficiency

```bash
python -m nexus diagnose --run runs/EXACT_NEXUS_RUN --limit 500 --repeats 5
python -m nexus benchmark --run runs/EXACT_NEXUS_RUN \
  --resource data/resources/senticnet8.json --repetitions 30
python -m nexus audit-sample --run runs/EXACT_NEXUS_RUN \
  --output reports/grounding_review.jsonl
```

Diagnostics export full concept provenance/attributes/masks, relevance, gates,
class contributions, coverage and admitted mass. Fixed subtraction and recomputed
removal are distinct; the encoder state is held fixed in both. Signed class
contrast is measured against the original fixed alternative. Multilabel traces
retain all label contributions. Deletion curves report separate cohorts for
the top-logit label, all labels predicted active, and the label closest to the
frozen validation threshold in logit space. Cohorts may overlap. Empty knowledge recovers the **same trained model's
text logits**, not a separately trained text baseline.

Summaries include corrected/harmed decisions relative to that internal text head,
coverage/admitted-mass strata, observed bound excess, multiclass margin checks
and multilabel threshold-margin checks. Multilabel utility counts binary label
decisions. Deletion summaries exclude zero-record examples and average over
repetitions per label and labels per example before summarizing across examples.
These summaries describe the diagnostic sample, not necessarily the full test set.

Random deletion masks are shared by sample ID across methods. Attribute reversal
is a deterministic corruption stress test. These are not token-deletion tests.
Timing separates cached device-forward latency from warm-process, uncached
preprocessing + transfer + forward latency. Model/resource startup is excluded and
labeled. No energy claims are made without an actual measurement source.
Benchmark both matched text and knowledge runs on the same device. SenticVec
supports `benchmark --run ...` without `--resource` for cached-feature timing only;
its POS-tagging/lexicon preprocessing cost is not an end-to-end measurement.
Training peak allocated VRAM is the maximum across resumed sessions; cumulative
training-loop time excludes model loading and session downtime.

After annotating every sampled example with real boolean judgments and an
annotator identifier, aggregate the review (unfilled templates are rejected):

```bash
python -m nexus audit-summary --run runs/EXACT_NEXUS_RUN \
  --input reports/grounding_review.jsonl
```

The review unit is the complete grounded record set for one example; this is not
per-concept accuracy or an inter-annotator agreement estimate.

## Transfer and behavioral tests (no additional model training)

```bash
python -m nexus amazon-prepare --electronics /path/to/Electronics.jsonl.gz \
  --home /path/to/Home_and_Kitchen.jsonl.gz
python -m nexus ood --run runs/EXACT_IMDB_RUN \
  --input data/amazon_ood.jsonl --resource data/resources/senticnet8.json
python -m nexus behavior-template --output data/behavior_review.jsonl
```

Amazon preparation scans official category files, uses content-hash sampling,
retains reviews dated 2022 onward, maps ratings 1–2/4–5 to negative/positive,
excludes rating 3, and requests 2,500 examples per category/class. Exact duplicates
are excluded; final counts and source checksums are recorded. Source IMDb exact
matches are excluded at transfer evaluation. This is our custom test protocol,
not an official Amazon sentiment split or proof of pretraining non-contamination.

The 200 generated behavioral examples are **unreviewed drafts**. Extend/balance and manually review
labels and target offsets before setting `reviewed: true`. The evaluator refuses
unreviewed examples; do not report template generation as human validation.

```bash
python -m nexus behavior-test --run runs/EXACT_MAMS_RUN \
  --input data/behavior_review.jsonl --resource data/resources/senticnet8.json
```

## Statistical comparison and Chapter 4 exports

Generate the prespecified 12 paired tests and their joint Holm adjustment:

```bash
python -m nexus compare-primary --plan configs/final.json --runs runs
```

For additional comparisons:

```bash
python -m nexus compare --a RUN_A_SEED11 RUN_A_SEED29 RUN_A_SEED47 \
  --b RUN_B_SEED11 RUN_B_SEED29 RUN_B_SEED47 \
  --draws 2000 --output reports/comparison.json
python -m nexus holm --files reports/comparison1.json reports/comparison2.json \
  --output reports/comparisons_adjusted.json
```

Comparison validates paired IDs, labels, sentence groups and seeds. Confidence
intervals resample seed units and sentence clusters. Paired randomization swaps
method outputs by cluster with shared swaps across seeds. Seeds are not treated
as extra independent test examples. See [Chapter 4 mapping](docs/CHAPTER4.md).

## MoLab and persistence

Open [notebooks/molab.py](notebooks/molab.py) in marimo after installing the project.
It exposes a button that advances one bounded job. Read [MoLab instructions](docs/MOLAB.md)
before training. No daily GPU-hour guarantee is assumed. Runtime-generated files
may disappear on shutdown: copy the **whole run directory**, data manifests,
selections and frozen plan to durable storage. `--mirror /mounted/durable/path`
atomically mirrors checkpoints to an already mounted persistent destination;
a second directory on the same ephemeral disk is not durable storage.

## Repository layout

- `nexus/`: current methodology, data, training, diagnostics and reporting.
- `configs/`: the 72-run core protocol template and optional legacy pilot configs.
- `scripts/`: HPO config generation, selected evaluation, resource download.
- `tests/`: offline mathematical, adaptation and resume/integration checks.
- `docs/`: protocol, dataset schemas, reproduction and Chapter 4 mapping.
- `nexus_pilot/` and the Colab notebook: **historical exploratory scalar-fusion
  pilot**, preserved for provenance; not used in the revised paper's experiments.
  Its original notes are in [legacy pilot documentation](docs/legacy_pilot.md).

## References

- NEXUS methodology: the revised Sections 1–3 manuscript.
- LoRA: https://openreview.net/forum?id=nZeVKeeFYf9
- DoRA: https://arxiv.org/abs/2402.09353
- SenticVec: https://doi.org/10.18653/v1/2024.findings-acl.289
- MAMS: https://doi.org/10.18653/v1/D19-1654
- TweetEval: https://doi.org/10.18653/v1/2020.findings-emnlp.148
- GoEmotions: https://doi.org/10.18653/v1/2020.acl-main.372
