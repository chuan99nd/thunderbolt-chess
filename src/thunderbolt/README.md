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
| `monitor` | run records, metric log, change verdicts, dashboard ([contract](../../docs/MONITORING.md)) | 1; step M1 built |
| [`rules`](rules/README.md) | board, move generation, game end, repetition ruleset, perft; a C core | 1, built |
| `uci` | drive an external engine as a separate program: data labelling now, anchor opponents later | 1, built |
| `arena` | play matches between players under an enforced budget tier | 1 |
| `rating` | Elo, intervals, round-robin fit, sample-size calculation | 1 |
| `compute` | FLOP counting, benchmarking | 1 |
| [`data`](data/README.md) | lot generation, lot and recipe manifests, hash-verified loading, per-model encoding | 2; lot file formats built |
| `models` | model definitions, one file per family | 2 |
| `train` | the single training loop | 2 |

## Dependency direction

```
rules  <-  arena  <-  (players built from models)
rules  <-  data   <-  train  ->  models
rating, compute, monitor: depend on nothing else in the package
```

- Everything that produces numbers (`train`, `arena`, benchmarks) writes them
  through `monitor`. There is one run-record format and one code path that
  writes it (INV-12).

- `rules` imports nothing from the rest of the package and no ML framework.
  It is the ground truth; it must stay small and exhaustively tested.
- `rating` and `compute` are instruments: pure, deterministic given a seed,
  and validated by known-answer tests (INV-5).
- `models` never imports `arena` or `train`. A model is turned into a player
  by a thin adapter, so every design meets the arena through one interface.

## Rules for code here

- **One implementation per concept.** A second training loop, a second move
  generator or a second Elo function is a bug in the project structure.
  Variation goes into config.
- **Correct before fast.** Optimize only what a benchmark shows to matter,
  keep the slow reference version as the test oracle, and assert the fast
  path agrees with it. The rules engine differs on two points: its oracle
  is an external engine (D-019), and it is optimized without a stopping
  rule (D-021).
- **Determinism.** Every function that uses randomness takes a seed or a
  generator; nothing reads global random state.
- **Configs are data.** Plain typed dataclasses loaded from YAML; the fully
  resolved config is saved with every run (INV-6).
- **No silent fallbacks.** A missing file, an illegal move or a budget
  overrun raises; it does not get papered over.
- Type hints on public functions. Comments explain why, not what.
