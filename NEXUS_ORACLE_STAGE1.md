# NEXUS-R stage 1: evidence utility audit

Exploratory, fixed seed 11, frozen MAMS dev (1,332 rows), no training and no test scoring. Use exactly one successful FRL output containing prepared, runs F0–F7, retrieval manifest and wave status. All checkpoint, prediction and diagnostic hashes and row alignment are verified before reporting. This does not change original models or fingerprints.

Run:
```bash
python nexus_oracle_audit.py --self-test
python nexus_oracle_audit.py --reference /path/to/nexus-frl --output /new/oracle-output
```

Or import NEXUS_Oracle_MAMS.ipynb into a private CPU notebook and attach the frozen FRL output as its only source. The notebook embeds the identical Python source with SHA-256 verification; no Internet needed.

The same-checkpoint oracle chooses a correct head if either full or empty is correct, using gold labels for this theoretical ceiling. It recovers exactly the empty-head correctness from help/hurt and full predictions. It separately reports the independently trained F0 versus full oracle (not a causal comparison). Confidence quartiles refer to the full head, not the text head. Overall joint scores use complete sentence groups. The human audit template is unreviewed and must not be interpreted as measured relevance. All data-derived output remains private. Empty-head class labels were not saved, so no oracle macro F1 is reported. Wrong-graph and polarity-flip interventions require fresh inference on the original frozen checkpoint and matching package/code; they are not simulated.

Primary F4 diagnostic threshold: 2 percentage points of theoretical accuracy ceiling above F4 full before investing in selector training; this is a proposed practical threshold, not significance or a paper claim. Examine difficult slices before deciding. Never tune on test. If evidence supports continuation, preregister a supervised selector and equal-budget random/heuristic/RL controls, then confirm across independent seeds and held-out data.
