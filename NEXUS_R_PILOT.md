# NEXUS-R — exploratory MAMS evidence bottleneck

This standalone extension leaves prior NEXUS code, weights and study artifacts unchanged. It uses the frozen prepared manifest and E5 predictions/checkpoints from the private GE follow-up version 390796643, as a read-only reference. It checks every manifest file and E5 hash. No data or weight is redistributed in this repository.

## Prespecified arms

| ID | Configuration |
| --- | --- |
| B0 | Full-text DistilBERT + LoRA; also the full teacher |
| B1 | FRESH-inspired retention-based candidate ranking + independently trained rationale-only predictor |
| B2 | Reused E5 dev predictions after exact manifest, checkpoint and prediction validation (historical comparator) |
| R1 | OOF utility-trained lexical/aspect relevance selector + rationale-only predictor |
| R2 | R1 with available SenticNet node attributes and observed edge-neighbor features |
| R3 | R2 with deterministic different-sentence donor graph feature vectors (same budget and dimension) |

Only MAMS train is optimized; dev is evaluated for exploratory decisions; test is not scored. Three group-disjoint teacher folds generate training utility scores without held-out gold labels. Full teacher dev candidate scoring is evaluated without gold labels. Candidate windows contain 30% (ceil) of non-aspect visible WordPieces, retain aspect and special tokens, compact and re-encode. No selector hidden representations, graph vectors or positions enter predictor. R1/R2/R3 share candidates and ranking regression. R2's zero/donor graph interventions use its frozen selector and predictor. No claim of causal completeness: selector can encode signals through its choices, and input perturbations can be OOD. B1 is not an exact FRESH reproduction. R3 is donor feature mismatch, not certified contradictory knowledge. E5 graph-level metrics are not interchangeable with token-level diagnostics.

## Execution

Kaggle private, Internet for pinned DistilBERT revision, T4 x2. Actual GPU count, package versions and hashes are persisted; both visible GPUs are used via DataParallel. PyTorch, transformers 4.57.1, peft 0.17.1, numpy, scikit-learn and compatible CUDA needed. `python nexus_r_pilot.py --smoke` tests pure structural invariants, not GPU training. `--preflight` verifies real reference files before training. Run:
```bash
python nexus_r_pilot.py --reference /path/nexus-ge-followup --output /path/nexus-r --minutes 145
```
For a later private version, keep the same reference plus only the most recent validated NEXUS-R output, copy that output to the working directory, verify protocol and reuse checkpoint boundary. Save & Run All only if no active equivalent run and sufficient quota/space. No automatic test scoring. The six report configurations require 3 auxiliary OOF teacher fits in addition to the B0 and four rationale predictors; B2 is reused. The pilot measures accuracy, macro measures, joint, input-deletion/retention proxy and equal-budget random comparison, two-token infidelity proxy, paired cluster bootstrap, checkpoint hashes and measured training time. Heatmap and human agreement/ARTS are separate subsequent evaluations, not automatically claimed from MAMS. Single seed and repeatedly used development split are not confirmatory evidence.
