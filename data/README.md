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
| `augmentation` | methods applied to the stored files; always `[]` (D-028). A manifest without the field (registered before it) holds no augmented data |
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
| `augmentation` | what the reader applies to training samples: each entry a `method`, by the names below, and a `share`, the probability a sample is transformed (D-029); `[]` for none |
| `sampling` | how items are drawn: positions, with replacement; the positions drawn depend on the run's seed alone |
| `notes` | free text; part of the hash |
| `split` | the frozen train/validation split, by game |
| `recipe_hash` | hash over everything above |

## Augmentation

Augmentation is applied by the loader while training and is never written
into a lot (D-028), so no stored copy can duplicate another.

| Name | Transform |
| --- | --- |
| `mirror-lr` | mirror the files, left to right, in positions and moves; values are unchanged |
| `color-swap` | swap the colours and rotate the board 180 degrees; a value for the side to move is unchanged |

The reader (`thunderbolt.data.recipes`) draws the methods independently
for each training sample and transforms the board, the side to move, every
column of moves and the game's result; validation samples are never
transformed. **A per-ply column whose name ends in `move` holds moves** and
is transformed with the board; any other column is taken to be unchanged in
the image, which holds for a score from the side to move's view. Two
recipes that differ only in `augmentation` read the same positions in the
same order for the same seed, so a pair of models can differ by the
augmentation alone (D-029).

A position and its image under either method, or both, are **the same
position** when data is split, de-duplicated or checked for leakage. No
code applies this equivalence yet: `unique_positions` and `duplicate_rate`
count exact positions only.

Register a recipe with `scripts/write_recipe.py` from a config under
`manifests/configs/`. Filters and staged training are not built; a recipe
that needs them is a new field and a new decision.

## Rules

- **Immutable.** A lot or recipe is never edited after it is registered. Any
  change — one more file, one different weight — is a new ID. One
  exception, by the owner: LOT-001's manifest gained `augmentation: []`
  (D-028), with files and `content_hash` unchanged.
- **Stored in a model-neutral form.** Lots hold games and positions in the
  compact binary schemas below (D-023), not tensors. Turning them into a
  model's input is derived and versioned in code, so two architectures can
  train on the *same* lot. A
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
  committed, whatever its file type. Run outputs belong in `runs/`, kept
  models in the model store ([models/README.md](../models/README.md)).
- **Splits are frozen at creation**, by game, so positions from one game
  never sit on both sides.
- **Evaluation assets are quarantined** (INV-8): they live under
  `data/eval/`, are never read by training code, and every lot is
  de-duplicated against them when it is built.
- **Generated on the laptop when possible**; cost is logged in the manifest.
- **Games from evaluation matches are never training data.** They start
  from the frozen opening suite, so training on them is training on the
  test (INV-8). Games kept for training come from matches run for that
  purpose, from other openings.

## File formats

Two schemas (D-023), written and read by `thunderbolt.data.lots`. Every
file is a flat little-endian array; `format.json` names the schema, the
counts and the columns, and is written last, so a directory without it is
an unfinished lot. Squares are `rank * 9 + file` and a move is
`from * 90 + to`, as in the rules engine; a piece code is its type 1–7
(K A B N R C P) plus 8 for Black.

### `games-v1` — games as move sequences

| File | Contents | Size |
| --- | --- | --- |
| `moves.bin` | every move of every game, end to end, `u16` | 2 bytes per ply |
| `games.bin` | per game: outcome `u8`, reason `u8`, plies `u16`, start `i32` | 8 bytes per game |
| `starts.bin` | packed start positions of the games that do not begin from the opening array; `start` is the byte offset, or −1 | 13–29 bytes each |
| `ply.<name>.bin` | an optional label per ply, aligned with `moves.bin`; one number or a fixed-length list | as declared |
| `game.<name>.bin` | an optional value per game | as declared |

Used for `games-human`, `games-engine`, `games-selfplay`, for opening
lines, and for endgame or tactical studies that come with a solution: the
study is the start position and the solution is the moves. A position
inside a game is not stored; it is rebuilt by replaying, so it has its full
history.

The outcome and reason are those of the rules engine. A game the rules
leave open is either unfinished (an opening line, a solution) or carries
reason 15, *adjudicated*: the source ended it. The writer replays every
game and refuses an illegal move, a move after the end, or a result the
rules contradict.

### `positions-v1` — stand-alone positions

| File | Contents | Size |
| --- | --- | --- |
| `positions.bin` | packed positions, end to end | 13 bytes + half a byte per piece |
| `position.<name>.bin` | an optional label per position | as declared |

A packed position is 12 bytes of occupancy (bit 90 set when Black is to
move), 1 byte of plies since the last capture (at most 255), then 4 bits
per piece in square order. It has no history and no move number. Used for
`positions-endgame`, `positions-tactics` and `positions-distill` where no
game leads to the position.

### What the formats do not hold yet

A column may hold several numbers per item (a dtype such as `(4,)<i2`),
which is how a lot stores the teacher's candidate moves and their scores.
Added when the first lot needs them, as a new column kind or a new schema
version: labels on only some plies, and text such as a study's name or a
game's source.

### Reading speed

Decoding happens inside the C core, a whole batch per call, so it is not
expected to limit training; the figures are in D-023. A move-sequence model
reads `moves.bin` directly. The NNUE family, whose network is small enough
to consume millions of positions per second, will need its feature indices
written by the same decoder; that is not built.

`runs/` (git-ignored) holds the working checkpoints and logs of training
runs; each run directory carries the same provenance record.
