# Mapping outputs to Chapter 4

For the completed four-dataset paper scope, report the 45 approved tests and
eight paired primary comparisons. The broader reference protocol below retains
six datasets. The supplemental MAMS and SemEval-2014 checkpoint audit writes
per-run deletion curves, provenance, and a descriptive `comparison.json` for
Sections 4.6 and 4.9. See [the runner instructions](../README.md#supplemental-knowledge-record-deletion-evaluation).

| Manuscript section | Artifact / procedure |
|---|---|
| 4.1 Hardware and Software Environment | environment.json, per-run protocol.json, 4.1_environment.csv |
| 4.2 Datasets | prepared manifest.json, 4.2_datasets.csv; actual label/count audits |
| 4.3 Evaluation Metrics | 4.3_metric_definitions.json, 4.3_per_label_f1.csv; metrics.py |
| 4.4 Hyperparameter Optimization | selections/*.json, 4.4_hyperparameters.csv |
| 4.5 Overall Performance | 4.5_overall.csv; NEXUS vs matched Text-only and Static Fusion across all six datasets |
| 4.6 Ablation Study | 4.6_ablation.csv; context_free, no_gate and unbounded on MAMS and GoEmotions; deletion/robustness |
| 4.7 Complexity Analysis | finished.json, complexity.json, end_to_end_latency.json, 4.7_*.csv |
| 4.8 Baseline Comparison | 4.8_baselines.csv; Static Fusion across all six datasets, optional Flexible-TADA/DoRA and SenticVec |
| 4.9 Discussions | 4.9_diagnostics.json, knowledge_utility.csv, deletion_curves.csv, ood.json, behavior.json, grounding_audit.json (all prefixed 4.9_) |

`report` consumes measured artifacts only. Empty tables explicitly report no
measured artifacts. Single-seed groups receive no fabricated standard deviation;
three-seed completeness is explicit. Do not paste pilot accuracy into final
benchmark tables. SenticVec is a paper-based implementation evaluated under our
splits/class inventories, not a directly comparable number copied from its paper.
Use `report --plan configs/final.json`; test metrics from unselected HPO trials
are excluded. All numeric task metrics (including NLL, multilabel PR-AUC and
subset accuracy) are exported with their contributing seed count. Per-label F1
uses label IDs, mapped by the prepared manifest's label inventory. HPO selection
files can be located with `--selections`.

`inventory.json` distinguishes performance-matrix completeness from report
completeness and lists absent timing/diagnostic artifacts. A full report also
requires measured HPO, OOD, behavioral and grounding-review artifacts. These are
availability checks, not certification of scientific adequacy: verify planned
task/seed coverage, human annotations and paired statistical files yourself.

4.5 should explain the central predictive result. 4.8 should discuss alternatives
and their costs, rather than repeat the same table. Generate 12 primary comparison files (NEXUS against each baseline on every DeBERTa dataset) and apply Holm jointly with `python -m nexus compare-primary`. Do not average unrelated metric
scales into one headline score.

Diagnostics distinguish explainable branch accounting from empirical intervention
behavior. Plot support/random/reverse deletion curves with the fixed class pair,
show fixed and recomputed curves separately, and report examples without grounded
records. The no-record behavior is a structural property, not a performance win.

Report failure cases, coverage distributions and whether knowledge changes help
or hurt. Human checks require actual annotations. Template outputs are drafts.
Training-time costs and inference latencies have different scopes: cached device
forward timing must not be labeled end-to-end. Startup/download time is excluded
from warm timing and should be reported separately if relevant to the discussion.
