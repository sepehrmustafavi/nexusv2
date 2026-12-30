# NEXUS-GE MAMS pilot

Run the self-contained NEXUS_GE_MAMS_Colab.ipynb with a free GPU and private mounted Drive. The independent Python extension is also supplied in NEXUS_GE_extension.zip. The historical ABSA source archive is verified at runtime. No dataset, model weights, outputs or secret are committed.

| ID | Configuration |
|---|---|
| P0 | DistilBERT + LoRA text only (legacy B1) |
| P1 | Static graph fusion (legacy B4) |
| P2 | Previous ABSA full (legacy A0) |
| P3 | Aspect-aware lexical and graph node evidence |
| P4 | P3 + observed directed edge attention |
| P5 | P4 + bounded intermediate hidden-state bridge |
| P6 | P5 + weak evidence grounding + supervised contrastive objective |
| P7 | P6 + graph intervention consistency; full GE |

Full MAMS train/dev, seed 11. Test is frozen but unscored. Results are exploratory, including paired sentence-cluster bootstrap CIs; not confirmatory. The prior test has already been exposed. Re-run primary controls under the same runtime; no reuse without matching provenance. SenticNet mirror is pinned by SHA, not directly publisher-verified; edge types are not available. Weak context-proximity anchors are not gold evidence annotations. Attention heatmaps are not proof of faithfulness. Donor graphs need not be contradictory. Report graph removal/retention, random controls, null mass and cost. No reinforcement learning in this wave.

Conditional ablations A1–A9 and approximate capacity control C0 are implemented but not launched by default; A0=P7, A7=P6. Enable only after reviewing dev results. No test-based selection. Use an unseen confirmatory holdout in the main study.

The notebook requires verified data preflight, durable storage, actual GPU, matching fingerprints, and no overlapping run. The 145-minute operational cap includes a 12-minute margin. Resume by rerunning the same notebook in a compatible runtime with the same Drive directory. A Drive lock is only advisory within a runtime; do not connect overlapping runtimes.
