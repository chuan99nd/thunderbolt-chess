# data/

Datasets and evaluation assets. Contents are git-ignored except this file and
small manifests; the repo stores how to rebuild data, not the data.

## Rules

- **Every dataset has a manifest** committed under `data/manifests/`: an ID,
  the generating command, commit and config, seeds, row counts, file list
  with SHA-256, and licence/source of any external input.
- **Datasets are immutable.** A change makes a new dataset ID. Experiments
  cite the manifest ID and hash (INV-6).
- **Splits are frozen at creation.** Split by game, not by position, so that
  positions from one game never sit on both sides.
- **Evaluation assets are quarantined** (INV-8): opening suites and test
  positions live under `data/eval/`, are never read by training code, and are
  de-duplicated against training data when a dataset is built.
- **Generated on the laptop when possible.** Data generation cost is logged in
  CPU-hours with the dataset manifest
  ([docs/COMPUTE.md](../docs/COMPUTE.md)).
- **External data** needs its licence recorded before it is used (Q-003).

`runs/` (also git-ignored) holds checkpoints and logs of training runs; each
run directory carries the same provenance record.
