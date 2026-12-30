# NEXUS-GE follow-up (exploratory)

Five single-change variants of P5 (node/observed-edge attention + bounded mid-layer bridge), trained from the same pretrained DistilBERT revision using LoRA, full frozen MAMS train/dev, seed 11, three epochs. No MAMS test scoring; the previous test has already been exposed. No old trained weights initialize new arms.

| ID | Single addition to P5 |
|---|---|
| E1 | Weak label-independent aspect-local grounding loss |
| E2 | Supervised contrastive objective |
| E3 | Distant-evidence deletion consistency |
| E4 | Null utility calibration: detached train-label CE utility of forced evidence relative to empty graph targets the null mass; no labels in forward/inference |
| E5 | Matched deletion signed-logit attribution alignment and retained-evidence prediction consistency; no claim of rationale annotation or causal truth |

E4/E5 loss weights are fixed exploratory design choices (0.15 utility, 0.10 utility temperature, 0.15 deletion alignment, 0.10 retention). Training lasts three epochs with best dev Macro-F1 checkpoint, as in primary wave. Preserves prior modules and checkpoints. Results include paired sentence-cluster bootstrap comparisons against P0/P5/P7, graph interventions, costs, and provenance. Attention and intervention diagnostics do not establish human rationale validity. Donor graphs need not be contradictory. Selecting a model requires independent data and multiple seeds later.

`python -m nexus.ge_followup --smoke` runs synthetic structural tests. `python -m nexus.ge_followup --root NEW_ROOT --reference PRIMARY_GE_OUTPUT --minutes 145` verifies the primary eight outputs and copies only frozen prepared data; never overwrite primary output. Use a single private verified reference source and no overlapping run. Kaggle notebook bundles the pinned original code and GE extension; no checkpoint/data/secret is part of the repository. New run fingerprints include the new source, settings, packages, GPU, and manifest.
