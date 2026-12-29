# data/

Datasets and evaluation assets. Files here are committed through Git LFS
(D-008), so git history holds only small pointers; this file and the manifests
are ordinary git files. Run `git lfs install` once per machine before cloning
or committing.

## Rules

- **Every dataset has a manifest** committed under `data/manifests/`: an ID,
  the generating command, commit and config, seeds, row counts, file list
  with SHA-256, licence/source of any external input, and the quality
  metrics of [docs/COMPUTE.md](../docs/COMPUTE.md) section 8 (size, label
  source and noise, coverage, leakage, cost, yield).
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

`runs/` (git-ignored) holds checkpoints and logs of training runs; each
run directory carries the same provenance record.
