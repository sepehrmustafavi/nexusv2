# Method and Chapter 4 implementation audit — 2026-11-08

This revision fixes evaluation infrastructure. It does not contain completed
benchmark experiments or evidence that knowledge improves every task.

| Area | Implemented correction |
|---|---|
| Context dependence | `context_free` removes BOTH contextual relevance and admission inputs; bounded values and knowledge dropout stay active |
| Training cost | Peak allocated VRAM persists across resume sessions; session count and cumulative-loop timing scope are recorded for in-house and SenticVec runners |
| Selection integrity | Frozen plans bind selected config, HPO record hash, data and source; changed fixed settings/source are rejected |
| Final reporting | Only frozen-plan runs and HPO selection files are used; scored fingerprints and within-group config/data/code/package identity are checked |
| Task metrics | Every numeric metric and its contributing seed count is exported; per-label F1 has a separate table |
| Discussion | Corrected/harmed decisions, coverage/admission strata, empirical bound/margin checks, deletion summaries, OOD, behavioral and human-review outputs |
| Efficiency | Cached and end-to-end latency are both collected; SenticVec cached-feature timing is explicitly scoped |
| Reproduction | Documentation starts at preparation and HPO, without mandatory pilots; legacy exploratory code stays separate |

## Campaign size

Default: 102 in-house final runs plus six SenticVec runs = 108 final runs.
There are 24 two-trial validation searches: 48 trials, of which 24 selected
seed-11 runs are reused. Therefore there are 132 distinct training jobs total.
The new context-free control adds six final training jobs to the previous plan.
DoRA remains optional and adds 16 distinct training jobs. Full fine-tuning is
supported but not required by the default campaign. These are counts, not hours.

## Before writing Chapter 4

1. Use one fixed source/package environment for HPO and final runs. Previous-code
   checkpoints cannot silently resume under the new method implementation.
2. Prepare the official data/resources; complete validation tuning and archive
   `selections/`, the frozen plan and prepared manifests before test scoring.
3. Complete selected training and test scoring; run matched latency measurements
   on the same device. Archive all complete run directories outside the notebook.
4. Run knowledge diagnostics on the declared method/task/seed set. Diagnostic
   effects are relative to the internal text pathway of the same trained model,
   not the independently trained text baseline.
5. Supply actual human judgments for grounding and behavioral labels; generated
   templates are not validation. Grounding summaries are example-level reviews,
   not per-concept scores or inter-annotator agreement.
6. Run declared OOD/behavior comparisons and paired seed/cluster statistics with
   Holm adjustment. Collect the frozen-plan report and inspect `inventory.json`.
   Its completeness checks indicate artifact availability, not scientific quality.

The framework covers separate English classification formulations, including
target-conditioned and multilabel tasks. It does not implement every possible
sentiment-analysis formulation, multitask universal weights, or symbolic inference.
CPU tests establish structural behavior and reproducible tiny-model execution;
they do not establish GPU throughput, predictive superiority, or MoLab quota.
