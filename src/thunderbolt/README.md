# src/thunderbolt/

The one Python package. All logic lives here; `scripts/` and `notebooks/` only
call into it.

Modules are created when first needed, each with its first test (INV-10).
Do not add placeholder files.

## Intended module map

A plan, not a contract; revise it in
[docs/DECISIONS.md](../../docs/DECISIONS.md) when the design phase says
otherwise.

| Module | Responsibility | Phase |
| --- | --- | --- |
| `monitor` | run records, metric log, change verdicts ([contract](../../docs/MONITORING.md)) | 1; step M1 and publishing built |
| [`rules`](rules/README.md) | board, move generation, game end, repetition ruleset, perft; a C core | 1, built |
| `uci` | drive an external engine as a separate program: data labelling now, anchor opponents later | 1, built |
| `arena` | the player interface; matches in colour-swapped pairs; fouls; game records (D-025) | 1, built; one process, caps on reported cost only |
| `model_store` | model versions and registered weights: manifests, immutable files, checking weights and their version's code on load ([contract](../../models/README.md)) | 1, built |
| `hashing` | file hashes for manifests | 1, built |
| `rating` | Elo and its interval for a two-player match, sample-size calculation (D-027); round-robin fit not built | 1, built for two players |
| `train` | one training step: legal-move loss, optimizer, schedule; what is computed (`Config`) apart from how (`Execution`, [rules](../../docs/OPTIMIZATION.md)); checkpoints, validation and loss history not built | 1, step built |
| `metal_attention` | attention and linear layers for training on a Mac's GPU that move less memory, put into a network while it trains; PyTorch's are the default and the reference (D-044) | 1, built |
| `compute` | parameters and FLOPs of a network, per block; benchmarking not built | 1, counter built |
| `policy_player` | a network as an arena player: best legal move, one evaluation, no search | 2, built |
| `dashboard` | the owner's view: a web server over the checkout that writes nothing; play against any arena player (D-038) | 1, built in part |
| [`data`](data/README.md) | lot generation, lot and recipe manifests, hash-verified loading, augmentation while reading, per-model encoding | 2; lots, recipes and augmentation built |
| `models` | the one interface every model version is written against, and the loader that imports a version from [`models/`](../../models/README.md) by name (D-037). The definitions themselves are not here | 2, built |

## Dependency direction

```
rules  <-  data   <-  train  ->  models
rules, data, uci, model_store, rating  <-  arena  <-  (players built from models)
monitor  <-  model_store
rules, data.augment, model_store  <-  models  <-  compute
arena, models, compute  <-  policy_player
arena, models, compute, policy_player, monitor, model_store, data, rules  <-  dashboard
hashing  <-  monitor
rating, hashing: depend on nothing else in the package
```

- Everything that produces numbers (`train`, `arena`, benchmarks) writes them
  through `monitor`. There is one run-record format and one code path that
  writes it (INV-12).

- `rules` imports nothing from the rest of the package and no ML framework.
  It is the ground truth; it must stay small and exhaustively tested.
- `rating` and `compute` are instruments: pure, deterministic given a seed,
  and validated by known-answer tests (INV-5).
- `models` never imports `arena` or `train`. A model is turned into a player
  by a thin adapter, so every design meets the arena through one interface:
  one entry per family in `arena.ADAPTERS`, taking a model loaded from the
  store. The adapter is where network evaluations are counted.
- `arena` uses `data` only for the game writer: a match's games are stored
  in the lot format and never become training data.

## Rules for code here

- **One implementation per concept.** A second training loop, a second move
  generator or a second Elo function is a bug in the project structure.
  Variation goes into config. A network's definition is the exception: it
  lives in its own version folder under `models/`, outside this package,
  and a later version copies and changes it (INV-10, D-037).
- **Correct before fast.** Optimize only what a benchmark shows to matter,
  keep the slow reference version as the test oracle, and assert the fast
  path agrees with it. The rules engine differs on two points: its oracle
  is an external engine (D-019), and it is optimized without a stopping
  rule (D-021; paused, D-042).
- **Determinism.** Every function that uses randomness takes a seed or a
  generator; nothing reads global random state.
- **Configs are data.** Plain typed dataclasses loaded from YAML; the fully
  resolved config is saved with every run (INV-6).
- **No silent fallbacks.** A missing file, an illegal move or a budget
  overrun raises; it does not get papered over.
- Type hints on public functions. Comments explain why, not what.
