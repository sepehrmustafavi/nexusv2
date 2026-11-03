# Validation record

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
