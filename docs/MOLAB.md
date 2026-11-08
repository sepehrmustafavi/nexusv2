# Interactive MoLab execution

1. Clone the repository inside the marimo environment and install the project.
2. Attach the GPU using MoLab's own interface; run `nexus environment` and inspect
   the actual assigned hardware and CUDA support.
3. Obtain resources and prepare data. No pilot stage is required. Record observed
   throughput and checkpoint sizes during HPO; do not infer runtime from VRAM alone.
4. Run validation tuning, freeze the selections and final plan, then use the
   `notebooks/molab.py` button or bounded CLI invocations to advance selected jobs.
5. Persist artifacts outside the ephemeral session before it ends. Use a mounted
   durable directory with `--mirror`, or upload the complete artifact directories
   using your chosen storage service. Download/upload credentials must remain
   outside git. The repository does not assume a connected external storage account.
6. Restore run directories and the same prepared manifests/tokenizer caches,
   selections and plan in a new session; rerun the same command. Do not change
   hyperparameters to fit a partly completed run; use a new output path if the
   protocol must change.

The official docs currently describe up to 12 hours per session, idle shutdown
and reasonable free usage; this is not a guaranteed daily GPU quota. MoLab may
terminate noninteractive jobs. The launcher does not create background workers,
SSH tunnels, keep-alive loops or multiple-account workarounds.

MoLab's persistence rules do not retain arbitrary runtime-produced checkpoints.
Files above the service's sync limit are especially unsuitable for relying on
implicit persistence. A Flexible-TADA checkpoint includes trainable embeddings;
its optimizer checkpoint can be large. LoRA trainable-only snapshots are smaller.
`--mirror` helps only if its target really persists outside the running container.

On interruptions the last atomically saved optimizer boundary remains usable.
`last.pt` resumes training; `best.pt` is selected for test. Keep both, plus
`protocol.json`. Saving only best weights cannot resume optimizer dynamics.
If the original absolute prepared-data path changes, supply `--prepared` when
using train/test/diagnose/benchmark on the restored files. The manifest hash must
still match. The whole repository commit and package environment should stay fixed.

References (review service policies again before a large campaign):
- https://docs.marimo.io/guides/molab/
- https://molab.marimo.io/pages/molab/restrictions
- https://marimo.io/pages/molab/storage
