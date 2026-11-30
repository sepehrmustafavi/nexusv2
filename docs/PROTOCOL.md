# Frozen evaluation protocol

## Scientific unit

Train one model per dataset and seed. Main claim: reuse of the same knowledge
integration architecture across several English affective classification
formulations. No claim of simultaneous multitask training, universal weights,
aspect extraction, multilingual or multimodal coverage.

## Architecture versus adaptation

NEXUS determines information flow. LoRA/Flexible-TADA/DoRA determine which
backbone parameters can change. All new NEXUS modules remain trainable.

- LoRA/DoRA: query/value projections in every layer. DeBERTa uses
  `query_proj/value_proj`; RoBERTa uses `query/value`. Rank 16, alpha 32,
  adapter dropout .05; no bias training.
- Flexible-TADA: unfreeze the complete input embedding module (including its
  position/type embeddings and normalization) and final transformer block.
  Freeze all intermediate blocks. The classifier and NEXUS modules are trainable.
  This is supervised task fine-tuning, not unlabeled domain pretraining.
- Full/frozen: implemented for diagnostics but absent from the default matrix.

## Fixed settings

| Setting | Value |
|---|---|
| Main encoder | microsoft/deberta-v3-base |
| Optional confirmation encoder | FacebookAI/roberta-base |
| Seeds | 11, 29, 47 |
| Effective batch | 32 = microbatch 8 × accumulation 4 |
| Evaluation batch | 32 |
| IMDb token cap | 512 |
| Other token cap | 256 |
| Maximum epochs / patience | 10 / 2 validation evaluations |
| Optimizer | AdamW, backbone weight decay .01 |
| New-module optimizer decay | 0; explicit L2 coefficient 1e-6 |
| Warmup / schedule | 6% of maximum steps; linear decay |
| Gradient clip | global norm 1 |
| Precision | BF16 backbone on supported CUDA; new modules FP32 |
| Query / knowledge dimension | 128 / 64 |
| Maximum records | 32 |
| Correction bound B | 2.0 |
| Record / whole-set knowledge dropout | .1 / .1 |
| Value-map initialization | all zeros |
| Checkpoint interval | 100 optimizer updates, plus explicit yield/end-of-epoch |

The fixed bound is a starting protocol choice, not an empirical optimum or
confidence guarantee. Only the unbounded ablation removes it. Missing attributes
are represented by zero + availability mask. Concept identity is not a learned
embedding. Context enters selection/gating, not the external-only value map.

## Tuning and final evaluation

`make_hpo_configs.py` creates 18 core searches: one for each dataset and
each of Text-only, Static Fusion and NEXUS. Each searches two learning rates
with seed 11 and identical maximum training/early stopping rules:

- LoRA and optional DoRA: 1e-4, 2e-4.
- Optional Flexible-TADA: 1e-5, 2e-5.
- New modules: fixed 1e-3 in every arm.

Maximum validation Macro-F1 selects the trial for exclusive tasks; validation
Micro-F1 selects it for GoEmotions. Lower LR breaks ties. GoEmotions uses a
single global threshold selected over .10:.05:.90 on validation predictions.
The selected checkpoint/threshold is frozen before test evaluation. Ablations
inherit full-NEXUS selected rates; they are controlled removals, not separately
tuned competitors. Static fusion receives its own equal-budget search.

The core has 54 main runs and 18 ablations (72 final runs). The 18 unselected
HPO trials bring the total to 90 distinct training jobs. The optional
`--roberta`, `--flex`, `--dora`, and `--senticvec` blocks add 36, 16, 16, and
6 distinct jobs respectively. Freeze optional coverage before test scoring.
This is a restricted learning-rate search. Job count is not GPU hours.

## Main comparisons

NEXUS versus text uses identical task query/head and adaptation. Static fusion
uses the same projected records with uniform averaging and no contextual gate;
its output map is unrestricted. This baseline is defined here, not attributed to
a published method. SenticVec is a separate resource/model and not a
parameter-matched control. Do not attribute its differences solely to fusion.

The core training ablations on MAMS and GoEmotions are `no_gate`,
`unbounded`, and `context_free`. `uniform` and `no_dropout` remain supported
for explicit experiments outside the core plan. `context_free` removes query/local-state inputs
from BOTH relevance and admission, retaining the bounded value map, availability
masks, metadata and knowledge dropout. Its correction depends on the grounded
record set but not contextual hidden states. It is not identical to static fusion,
which also removes learned selection and boundedness. `no_gate` retains contextual
relevance; `uniform` retains contextual admission. A strict capacity-matched extra head and shuffled-resource retraining
are not part of the agreed reduced matrix; test-time attribute corruption does
not stand in for retraining on corrupted resources.

The primary statistical family contains 12 comparisons: NEXUS versus Text-only
and NEXUS versus Static Fusion on each of the six DeBERTa datasets. Pair all
three seed runs by test ID and apply Holm across that family. Ablations and
optional blocks are reported separately from the primary family.

## Diagnostics and boundaries

- Fixed subtraction is arithmetic accounting, not independent faithfulness proof.
- Recomputed removal reruns normalization/gating over remaining records and keeps
  the contextual state unchanged. No monotonic deletion behavior is assumed.
- Multilabel deletion uses the unmodified top-logit, predicted-active and
  nearest-threshold label scopes. The threshold-margin check counts binary
  decisions where the text-logit distance to the threshold exceeds B times
  admitted mass.
- Text interventions re-tokenize, re-encode and re-ground both paths.
- Zero-coverage inputs have zero correction. Coverage and admitted mass are not
  calibrated confidence probabilities.
- Default 500-example diagnostic samples use SHA256 ordering of IDs. Sampling
  is method-independent and does not use labels, but does not promise equal
  numbers of rare classes. Publish the selected IDs and counts.
- Bootstrap uses sentence clusters, particularly for multiple ABSA targets.
  Seed variation remains separate from the number of test examples.
- Report all planned outcomes, including regressions and suppressed/unused
  knowledge, rather than retaining only successful tasks.

## Resume and protocol guards

Checkpointing occurs after optimizer updates, never mid-accumulation. Epoch
permutations are regenerated deterministically; progress, Python/NumPy/Torch/CUDA
RNG states, optimizer, scheduler and trainable weights are restored. Interrupted
partial updates are rerun from the last complete checkpoint. Cached base weights
are reloaded at the pinned model revision.

Code, package versions, manifest and config hashes must match for resume.
A changed method requires a new output directory. CPU tests verify exact equality
of uninterrupted/resumed tiny-model weights. GPU kernels can be nondeterministic;
`warn_only` deterministic mode does not guarantee bitwise equality on every GPU.
Freezing a plan rejects HPO records from changed source or fixed settings.
Final training/scoring checks selected source/data hashes; reporting filters by
the frozen plan and validates artifact fingerprints and within-group identity.
Training peak allocated VRAM is persisted as the maximum across sessions. Time
is cumulative training/validation/checkpoint-loop time, excluding model reload
and downtime. Peak allocated memory is not total process/reserved GPU memory.

Save `protocol.json`, `last.pt`, `best.pt`, `progress.json`, `finished.json`, cached
manifests/tokenizers/data, selections, frozen plan and environment lock together.
`last.pt` includes optimizer state and must be treated as a trusted local artifact;
do not load arbitrary third-party pickle checkpoints.
