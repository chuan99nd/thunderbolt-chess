# models/

Two things live here (D-024, D-037):

- **model versions** — what a model *is*: the code that builds it, its
  metadata and the reasons for its design, one folder per version;
- **the model store** — trained weights of those versions, registered
  under an ID the arena can call them by.

```
models/
  board-transformer/              a model name
    1.0.0/                        a version of it: the folder is the version
      model.py                    git: the code that builds the network
      metadata.yaml               git: what it is, its base, what is expected of it
      README.md                   git: architecture, reasons, costs
  manifests/MDL-001-short-slug.yaml   git: one set of trained weights and where it came from
  weights/MDL-001-short-slug/         not in git: the files, read-only
```

A version says how the network is built. A registered model (`MDL-nnn`)
is one training of a version: the same version is trained many times,
with other seeds and other data. `manifests` and `weights` are not model
names.

## Model versions

### Designing or changing a model

Read [docs/MODEL_DESIGN.md](../docs/MODEL_DESIGN.md) first.

1. Pick the base: the version the new one departs from. Copy its folder
   to the new version number (rules below). The first version of a new
   name has `base: null`.
2. Change `model.py`. It may import the shared interface and the ML
   framework, and nothing from another version: a version must stay
   readable and loadable on its own.
3. Write `metadata.yaml` and `README.md` before training anything: what
   changed against the base, why, and what the change is expected to do
   (INV-12). A version whose expectation was written after its result
   has no prediction.
4. A design choice that is new for the project gets its entry in
   [docs/DECISIONS.md](../docs/DECISIONS.md); the README links to it and
   does not repeat it.

Two versions are compared by `diff -r` on their folders and by the
`expected` field of the later one.

### Version numbers

`MAJOR.MINOR.PATCH`, compared with the version's `base`:

| Bump | When | Weights of the base |
| --- | --- | --- |
| MAJOR | what goes in or comes out changes: the input encoding, the outputs | do not fit; nor does the player adapter |
| MINOR | the network changes: layers, width, block, position encoding, heads' insides | do not fit; it is retrained |
| PATCH | nothing a result could see: a refactor, a speed-up, a comment | load and give the same outputs, shown by a test |

A change to training alone — data recipe, loss target or weights,
optimizer, schedule, seed — is **not** a version. It is a factor of the
run and belongs to the experiment's config. An ablation arm that changes
the network is a new MINOR version with the control as its `base`.

Numbers are never reused, and a version folder is never renamed.

### Frozen by its first weights

A version may be edited until weights of it are registered. From then
on its code is final: the manifest holds the hash of the version's
`*.py` files, and loading the weights fails if the code no longer has
that hash. A mistake in a frozen version is fixed in a new version; the
results of the old one keep the mistake, and the erratum goes in the
report that used it (INV-7). `metadata.yaml` and `README.md` may still
gain measured values and dated notes; the reasoning written before the
result is not rewritten.

### `metadata.yaml`

| Field | Meaning |
| --- | --- |
| `name`, `version` | the same as the folder's path |
| `base` | `<name>/<version>` this one departs from, or null |
| `summary` | one line: what it is |
| `changes` | what differs from the base; for a first version, "first version" |
| `expected` | the predicted effect against the base, with the metric, written before any result (INV-12) |
| `decisions` | IDs of the decisions that fix its design |
| `interface` | the version of the shared interface its code is written against |
| `hyperparameters` | everything `model.py` needs to build the network |
| `inputs`, `outputs` | what goes in and what comes out, in words and shapes |
| `budget` | parameters and FLOPs per evaluation: `estimated` now, `measured` once the counter exists |

### `README.md`

Written for a reader who has not seen the discussion: a block diagram
(Mermaid) and a table of parameters and FLOPs per block
([METHODOLOGY.md](../docs/METHODOLOGY.md) section 8); each design choice
with its reason and its decision; the base and what changed; what the
change is expected to do and what would count as it failing; known
costs and what the model cannot do.

### The shared interface

Defined once, in [`thunderbolt.models`](../src/thunderbolt/models.py): what
`model.py` must provide (`build` and `encode`), the shape of the policy and
the value, the mover's view, and `load`, which imports a version by name.
`thunderbolt.policy_player` turns weights into an arena player. They are
registered as one `.pt` file holding the network's state dict.

Its number, `INTERFACE`, is what `metadata.yaml` records under `interface`;
a version written against another number is refused.

The `measured` part of `budget` is printed by
`uv run python scripts/measure_model.py <name>/<version>`, and a test keeps
the file equal to the code.

## The model store

`weights/` always means the one in the **main checkout**: every git
worktree of this repository resolves to it, so code at any commit loads
the same files. Set `THUNDERBOLT_MODEL_STORE` to keep the files
elsewhere, for example on persistent storage on Colab.

A training run writes its checkpoints into its own run directory under
`runs/`, where they may be overwritten and deleted. A checkpoint becomes
a model only by being registered.

### Registering a model

Do this when a run has finished and one of its checkpoints is to be
kept: the final one, the best on the probe set, or a milestone for a
strength-against-training curve.

1. The run's record says `completed` and is not a debug run. A run that
   is still going, failed or was killed yields no model; finish it or
   rerun it.
2. Register:

   ```bash
   uv run python scripts/register_model.py runs/<run_id> short-slug \
       --model board-transformer/1.0.0 --step 20000 runs/<run_id>/final.pt
   ```

   The script takes the next free number, copies the files into the
   store, makes them read-only and writes the manifest. The version must
   exist and have code; registering freezes it. Add `--parent MDL-nnn`
   for a model derived from another (quantized, pruned, exported), and
   `--notes` for anything a reader will need.
3. Commit the manifest, in the same commit as the experiment's results
   if it belongs to an experiment, and name the model ID in that
   experiment's `report.md` and in its `REGISTRY.md` row.
4. `uv run python scripts/list_models.py` lists every model and checks
   its files.

A slug says which training this is, not how good it is: `plain-s1`, not
`best`. What the network is, the version already says.

### Naming several trainings of one version

Three things vary, and each has one place:

| What varies | Where it is written | Example |
| --- | --- | --- |
| the network | the version | `board-transformer/1.0.0` |
| the data | first word of the slug | `plain`, `mirror` |
| the seed | end of the slug | `s1` |

So a slug is `<data>-s<seed>`, and every combination is a model of its own.
Another seed or other data never makes a new version; a new network never
hides in a slug. Two versions may both have a `plain-s1`: the `MDL` number
tells them apart, so a model is never called by its slug alone. A table of
models has the version as its heading and one row per data, one column per
seed:

> `board-transformer/1.0.0`
>
> | Data | s1 | s2 | s3 |
> | --- | --- | --- | --- |
> | `plain` (REC-001) | MDL-001 | MDL-002 | MDL-003 |
> | `mirror` (REC-002) | MDL-004 | MDL-005 | MDL-006 |

An example: numbers are given in the order of registering.

### Manifest

Written by the script, never by hand.

| Field | Meaning |
| --- | --- |
| `id` | `MDL-nnn-slug`; the number alone (`MDL-nnn`) is enough to name it |
| `model` | the version these are weights of, `<name>/<version>` |
| `model_code_hash` | one hash over that version's `*.py` files at registration |
| `family` | the version's name; it picks the adapter that turns the model into a player (`thunderbolt.arena.ADAPTERS`) |
| `step` | training step of the checkpoint, if it is not the run's last |
| `parent` | the model this one was derived from, or null |
| `notes` | free text |
| `registered` | when |
| `run` | the producing run's `run.json`, whole: commit, resolved config, factors (data recipe and lot hashes, seeds, model and training config), hardware, library versions, experiment, and whether it was exploratory |
| `summary` | the producing run's `summary.json` |
| `files` | each file with its size and SHA-256 |
| `content_hash` | one hash over all the files |

A run that used a model records it as `MDL-nnn@<first 12 characters of
content_hash>`.

### Rules

- **Immutable.** A manifest is never edited or deleted, and neither are
  the files (the integrity tests check the manifests against git
  history). Any change — one more training step, another precision — is
  a new ID with `parent` set. A model that turns out to be wrong stays,
  and the erratum goes in the report that used it (INV-7).
- **Checked on every load.** `model_store.load` compares the files and
  the version's code with the manifest and refuses a difference. Never
  open a file in `weights/` by path.
- **Lineage comes from the run.** Nothing about the model's origin is
  typed in; a model from an exploratory run is marked so by its run
  record, and a result that uses it is exploratory too. The commit in
  the run record is that of the training code; the network's code is
  named by `model`.
- **Use it through the arena.** A match config names a player as
  `{kind: model, model: MDL-nnn}`.
- **One copy.** The store is not backed up by git: a lost disk loses the
  weights and keeps only the proof of what they were (Q-011). On Colab,
  point the store at persistent storage before registering.
- **Nothing else lives here.** Datasets go in `data/`, run outputs in
  `runs/`.
