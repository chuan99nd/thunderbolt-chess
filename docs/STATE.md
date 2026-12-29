# State

The single source of truth for where the project stands. Read it first, update
it last. Keep it to one screen: history belongs in git, detail in the linked
files.

**Last updated:** 2026-12-29
**Phase:** 1 — Instruments, started at the owner's instruction; the Phase 0
exit gate (the owner's review of vision and invariants) is still open

## Now

- Scaffold written: guide, vision, 14 invariants, methodology, plans, tests.
- Rules engine built ([README](../src/thunderbolt/rules/README.md), D-019): a C core, tested
  against Fairy-Stockfish. **Perpetual chase is not implemented** (D-020).
- Model families chosen (D-022); two Pikafish lots (D-023). Monitor step M1 built. No money spent.
- Arena built (D-025): one player interface, colour-swapped pairs, fouls,
  stored games. Rating built for two players (D-027): pair-level Elo with
  intervals. Models are versioned folders, weights in a store, empty (D-024, D-037). Tests by change (D-026).
  Recipes and augmentation while reading (D-029); no recipe is registered yet.
- The control `board-transformer/1.0.0` is built, **not trained**; so are the interface, FLOP counter,
  policy player, run publishing and dashboard with play (`scripts/dashboard.py`, D-038).

## Next

1. Owner reviews [VISION.md](VISION.md) and [INVARIANTS.md](INVARIANTS.md)
   (INV-12 and INV-13 came from D-005; INV-2 was reworded in D-016), and
   answers Q-003 in [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md).
2. Rules engine: implement perpetual chase and test it against the
   reference (D-020, L-009).
3. Register REC-001 and REC-002 (configs are written; LOT-002 is in). The
   baseline pair is EXP-001: plan drafted, owner to confirm. Next to build for it: the training loop.
4. The frozen opening suite; the round-robin fit; a measured `sigma_game`.
5. Rules engine: the D-021 series, from a benchmark that writes run records.
6. `monitor` steps M2–M8 ([MONITORING_PLAN.md](MONITORING_PLAN.md)); M7 is built in part.

## Blocked

- Phase 1: nothing. Before an arena result: perpetual chase. Before screening: Q-002, Q-003, Q-010; before ablations: Q-013.
- A C compiler on Colab is `UNVERIFIED` (D-019); check in the first session.

## Current baselines

The run each new change is compared with (INV-12), one per budget tier.

| Tier | Baseline run | Elo (95% interval) | Since |
| --- | --- | --- | --- |
| — | none yet | — | — |

## Recently done

Decisions are listed in the [DECISIONS.md](DECISIONS.md) index and are not
repeated here.

| Date | What | Evidence |
| --- | --- | --- |
| 2026-12-29 | Rules engine agrees with the reference on moves and game end, chase excepted | `uv run pytest` and `uv run pytest -m slow`, 2026-12-29 |
| 2026-12-29 | Rules engine speed, exploratory: 84.5 M perft leaf nodes/s (median of 5, range 84.0–85.5), laptop | perft 5 from the start position, release build, 2026-12-29; no run record |
| 2026-12-29 | LOT-001: 10,000 Pikafish games, 1.72 M positions, 6.9 MB, 2.9 CPU-hours on the laptop | `data/manifests/lots/LOT-001-pikafish-pilot.yaml`, commit `762380f` |
| 2026-12-29 | LOT-002: 30,000 Pikafish games, 5.82 M positions, 102 MB, 18.4 CPU-hours on the laptop | `data/manifests/lots/LOT-002-pikafish-main.yaml`, commit `e67ad84` |
| 2026-12-29 | Lot decoding, exploratory: 10.3 M positions/s in random order on one core (median of 7, range 10.2–10.5) | D-023; run `20261229T040512189536-benchmark-3386019` |
| 2026-12-29 | Arena and rating smoke, exploratory: Pikafish at 1,000 nodes against 2,000 scored 0.244, −197 Elo (95% interval −270 to −124, 40 pairs) | `scripts/play_match.py`, random openings (6 plies, seed 11), laptop, 2026-12-29; uncommitted code, no registered run |

## Known unverified statements

Everything tagged `UNVERIFIED` in the docs, to be cleared in Phase 1–2:

- `sigma_game ≈ 0.4` and the game-count table ([METHODOLOGY.md](METHODOLOGY.md)).
- Colab burn rates per GPU, and tax/card markup at checkout
  ([COMPUTE.md](COMPUTE.md), Q-007). Prices themselves are verified.
- Whether `ncu` and CPU hardware counters work on Colab
  ([MONITORING_PLAN.md](MONITORING_PLAN.md), step M9).
- Plies per game and effective FLOP/s used in the worked budget estimate
  ([COMPUTE.md](COMPUTE.md) section 7).
- Perft depth 5 from the start position ([GLOSSARY.md](GLOSSARY.md)).
- Engine labelling as the cheapest data route
  ([OPEN_QUESTIONS.md](OPEN_QUESTIONS.md), Q-003).
- Which federation's chase rules the reference follows; a C compiler on
  Colab; and that rules-engine speed matters to strength per compute
  (D-019, D-020, D-021).
