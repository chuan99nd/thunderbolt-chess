# State

The single source of truth for where the project stands. Read it first, update
it last. Keep it to one screen: history belongs in git, detail in the linked
files.

**Last updated:** 2026-12-29
**Phase:** 1 — Instruments, started at the owner's instruction; the Phase 0
exit gate (the owner's review of vision and invariants) is still open

## Now

- Scaffold written: guide, vision, 13 invariants, methodology, budget,
  monitoring contract and plan, decision process, roadmap, templates, tests.
- Rules engine built ([README](../src/thunderbolt/rules/README.md), D-019):
  a C core, tested against Fairy-Stockfish, with a debug build.
  **Perpetual chase is not implemented** (D-020).
- Model families chosen (D-022); lot formats built (D-023); first lot,
  LOT-001, a Pikafish pilot. Monitor step M1 built. No model, no money spent.

## Next

1. Owner reviews [VISION.md](VISION.md) and [INVARIANTS.md](INVARIANTS.md)
   (INV-12 and INV-13 came from D-005; INV-2 was reworded in D-016), and
   answers Q-003 in [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md).
2. Rules engine: implement perpetual chase and test it against the
   reference (D-020, L-009).
3. Rules engine: the optimization series of D-021, starting with a
   benchmark script that writes run records. Untried: occupancy-table
   sliders, piece lists, legality without make and unmake, compiler flags,
   a batch interface across the Python boundary.
4. The `monitor` module, steps M2–M8 of
   [MONITORING_PLAN.md](MONITORING_PLAN.md); PyTorch is added at M4
   (D-015).

## Blocked

- Nothing blocks Phase 1. Perpetual chase is needed before any arena
  result is registered; Q-002, Q-003, Q-010 before the screening plan.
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
| 2026-12-29 | Colab pricing verified; cap ≈ 600–700 compute units | [COMPUTE.md](COMPUTE.md) section 4 |
| 2026-12-29 | Independent review: 13 contradictions fixed, framework chosen | D-015, D-016, D-017, [L-008](../lessons/L-008-green-tests-are-not-consistent-docs.md) |
| 2026-12-29 | Rules engine agrees with the reference on moves and game end, chase excepted | `uv run pytest` and `uv run pytest -m slow`, 2026-12-29 |
| 2026-12-29 | Rules engine speed, exploratory: 84.5 M perft leaf nodes/s (median of 5, range 84.0–85.5), laptop | perft 5 from the start position, release build, 2026-12-29; no run record |
| 2026-12-29 | LOT-001: 10,000 Pikafish games, 1.72 M positions, 6.9 MB, 2.9 CPU-hours on the laptop | `data/manifests/lots/LOT-001-pikafish-pilot.yaml`, commit `762380f` |
| 2026-12-29 | Lot decoding, exploratory: 10.3 M positions/s in random order on one core (median of 7, range 10.2–10.5) | D-023; run `20261229T040512189536-benchmark-3386019` |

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
