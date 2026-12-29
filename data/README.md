# data/

Datasets and evaluation assets. Files here are committed through Git LFS
(D-008), so git history holds only small pointers; this file and the manifests
are ordinary git files. Run `git lfs install` once per machine before cloning
or committing.

Training data is a factor of every experiment, like the architecture or the
learning rate (D-012). So it is organised to answer one question exactly:
*which data did this model see?*

## Two objects: lots and recipes

**A lot** is one body of data made in one way for one purpose — what the
owner calls a "data batch". (In this repo "batch" alone always means a
minibatch.) A lot is immutable once registered.

**A recipe** is a named, immutable description of a training set: which lots,
in what proportions, filtered how, in what order. Models are trained from
recipes, never from loose files. Two models were trained on the same data if
and only if they cite the same recipe ID and hash.

```
data/
  lots/LOT-001-short-slug/          the files (Git LFS)
  eval/                             evaluation assets, quarantined (INV-8)
  manifests/lots/LOT-001-short-slug.yaml       ordinary git
  manifests/recipes/REC-001-short-slug.yaml    ordinary git
```

IDs (`LOT-nnn`, `REC-nnn`) are never reused. Create a folder or manifest
only when there is real data to put in it.

## Kinds of lot

| Kind | Contents | Typical use |
| --- | --- | --- |
| `games-human` | recorded games between people (game records, "cờ phổ") | imitation, opening knowledge |
| `games-engine` | games played by an external engine | imitation of a strong player |
| `games-selfplay` | games played by our own models | reinforcement, later-stage training |
| `positions-distill` | positions labelled by a teacher model or engine (move distribution, value) | distillation |
| `positions-endgame` | endgame positions, with or without labels | endgame training |
| `positions-tactics` | positions with a known best line | tactical training |

Add a kind when a lot does not fit; do not stretch an existing one.

## Lot manifest

| Field | Meaning |
| --- | --- |
| `id`, `kind`, `purpose` | purpose is `train` or `validation`; evaluation assets are not lots |
| `unit` | `game` (move sequences) or `position` (stand-alone); says which model families can use the lot |
| `labels` | what each item carries: move played, outcome, teacher policy, teacher value |
| `source` | where it came from; for external data, the licence (Q-003) |
| `teacher` | for labelled or engine lots: which engine or model, at what setting — this is prior knowledge on the budget card |
| `generated_by` | command, commit, config and seeds that produced it |
| `files` | each file with size and SHA-256; `content_hash` over all of them |
| `counts` | games, positions, unique positions |
| `quality` | the metrics of [docs/COMPUTE.md](../docs/COMPUTE.md) section 8 |
| `cost` | CPU-hours to generate |
| `leakage_check` | overlap with `data/eval/`, which must be zero |

## Recipe manifest

| Field | Meaning |
| --- | --- |
| `id` | `REC-nnn` |
| `lots` | each lot ID with its `content_hash` and its weight or share |
| `filters` | any selection applied (for example by game phase or by rating) |
| `stages` | the order, if training is staged (for example endgames first) |
| `sampling` | how items are drawn: with or without replacement, the seed rule |
| `split` | the frozen train/validation split, by game |
| `recipe_hash` | hash over everything above |

## Rules

- **Immutable.** A lot or recipe is never edited after it is registered. Any
  change — one more file, one different weight — is a new ID.
- **Stored in a model-neutral form.** Lots hold positions and games in plain
  notation, not tensors. Turning them into a model's input is derived and
  versioned in code, so two architectures can train on the *same* lot. A
  model family that cannot use a lot (a move-sequence model given stand-alone
  positions) is a stated difference between arms, not a silent one.
- **Lineage travels with the model.** Every run record and every checkpoint
  manifest carries the recipe ID and hash, each lot's ID and hash, the input
  encoding version, and the number of samples actually drawn from each lot.
  A model whose data cannot be traced is not a result (INV-6).
- **Verified on load.** The loader checks hashes and refuses data that does
  not match its manifest.
- **Same recipe to compare designs.** A claim that one design is better
  needs the same recipe on both arms ([docs/COMPUTE.md](../docs/COMPUTE.md)
  section 2). Changing the recipe *is* an experiment, with the model held
  fixed.
- **Self-play is the exception.** A model that makes its own data cannot
  share a recipe with another. What is held equal then is the generation
  rule and the data budget, and the comparison says so.
- **No checkpoints or run outputs here.** Everything under `data/` is
  committed, whatever its file type. Those belong in `runs/`.
- **Splits are frozen at creation**, by game, so positions from one game
  never sit on both sides.
- **Evaluation assets are quarantined** (INV-8): they live under
  `data/eval/`, are never read by training code, and every lot is
  de-duplicated against them when it is built.
- **Generated on the laptop when possible**; cost is logged in the manifest.

`runs/` (git-ignored) holds checkpoints and logs of training runs; each
run directory carries the same provenance record.
