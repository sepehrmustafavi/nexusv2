# Validation record

## Core evaluation protocol checks

- 58 offline CPU tests passed. Coverage includes exact main-matrix matching,
  optional plan generation, frozen HPO selections, multilabel threshold-margin
  diagnostics, deletion cohort aggregation, and the 12-test Holm family.
- The CLI regenerated the committed 72-run template byte for byte. The HPO
  generator produced 18 core cells and 35 with all optional blocks selected.
- Ruff undefined-name/import checks and Python compilation passed.

## Audit revision checks, 2026-11-08

- `python -m pytest -q`: **56 passed** locally (CPU, 10.04 seconds).
- Ruff `--select F` checks over `nexus`, `scripts`, and `tests`, Python compilation,
  and `git diff --check` passed.
- Eight architecture arms now include `context_free`. Tests perturb BOTH query
  and local contextual states: relevance, gates and contributions remain unchanged
  for this ablation, while full-NEXUS admission responds to context.
- Training resume tests still reproduce uninterrupted tiny-model weights exactly,
  record session counts, run test scoring, and exercise utility/bound diagnostics.
- End-to-end latency executes the requested measured repetitions even on a tiny
  test set; cached SenticVec latency is exercised separately.
- Report tests exclude unselected HPO artifacts, export multilabel/per-label
  metrics and end-to-end timing/OOD results, reject mixed seed configurations and
  changed frozen source/data, and flag incomplete analyses.
- Utility tests cover corrected/harmed multiclass and binary-label decisions,
  sufficient margin preservation and deliberate bound violations. Deletion tests
  average repeated orders within examples and exclude zero-record examples.
- Human-audit tests reject unfilled annotations and altered sampling-frame text.
- Default generated protocol: **102 in-house + 6 external = 108 final runs**;
  optional DoRA: 114 in-house + 6 external = 120 final runs.

Environment: Python 3.12, CPU PyTorch 2.9.0+cpu, Transformers 4.57.1,
PEFT 0.17.1, Datasets 3.6.0, Accelerate 1.11.0. These are offline fixture tests;
no actual GPU training campaign, CUDA memory-peak measurement, or benchmark
superiority claim is established. See [audit mapping](docs/REPOSITORY_AUDIT.md).

## Local checks, 2026-11-03

- `python -m pytest -q`: 46 tests passed.
- Tiny randomly initialized BERT, RoBERTa and DeBERTa exercise LoRA,
  Flexible-TADA and DoRA trainable boundaries and forward/backward passes.
- All seven architecture arms, bounded/additive logits, missing/zero attributes,
  no-knowledge fallback, global longest-match grounding, repeated occurrences,
  visible-token/target-window alignment, and knowledge dropout are covered.
- A complete tiny training run and optimizer-boundary pause/resume yield exactly
  equal final trainable weights on CPU. Best checkpoint test scoring, diagnostics,
  cached latency, report generation and paired comparisons are exercised.
- Four HF dataset adapters are tested against offline source fixtures; both XML
  adapters, conflict exclusion and sentence-group validation splitting are checked.
- Official MAMS validation XML was additionally parsed: 1,332 target pairs, no conflicts.
- Equal-budget HPO reuses the selected completed trial without test scoring.
- SenticVec MLP resume/scoring, deterministic Amazon subset selection, protocol
  plan counts, corruption guards and behavioral target offsets are checked.
- Legacy pilot tests still pass and remain explicitly historical.
- `marimo check notebooks/molab.py`, Python compilation and Ruff F checks pass.

Environment: Python 3.12, CPU PyTorch 2.15.0, Transformers 4.57.1, PEFT 0.17.1,
Datasets 3.6.0, Accelerate 1.11.0. CI uses CPU PyTorch 2.9.0. The dependency
constraints preserve an already installed compatible CUDA build on GPU hosts.

## What these checks do not establish

No full benchmark training, MoLab GPU throughput measurement, or empirical
performance claim has been executed in this environment. The installed CPU
runtime cannot validate GPU kernels, Blackwell performance or daily service
availability. The official SenticVec download host was unavailable from this
execution environment; the adapter is checked with controlled-format inputs,
not with a downloaded complete official release. Users must obtain and verify
that resource on the execution machine. SemEval XML and SenticNet release files
are also external inputs, not bundled research data.

Human behavioral labels and grounding judgments require actual review.
`reviewed: false` is intentional and cannot be bypassed silently by the evaluator.
Random-model fixture scores must never be reported as paper results.
