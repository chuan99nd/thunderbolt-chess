# State

The single source of truth for where the project stands. Read it first, update
it last. Keep it to one screen: history belongs in git, detail in the linked
files.

**Last updated:** 2026-12-29
**Phase:** 0 — Scaffold (exit gate pending the owner's review)

## Now

- Scaffold written: agent guide, vision, 13 invariants, methodology, compute
  budget, monitoring contract and build plan, decision process, roadmap,
  templates, integrity tests.
- No model, no data, no rules engine, no monitor code yet. No money spent.

## Next

1. Owner reviews [VISION.md](VISION.md) and [INVARIANTS.md](INVARIANTS.md)
   (INV-12 and INV-13 came from D-005; INV-2 was reworded in D-016), and
   answers Q-001 and Q-004 in [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md).
2. Start Phase 1 ([ROADMAP.md](ROADMAP.md)) with the `monitor` module,
   steps M1–M8 of [MONITORING_PLAN.md](MONITORING_PLAN.md); PyTorch is added
   at M4 (D-015). Then the rules engine, validated by perft against an
   independent reference (INV-5).

## Blocked

- Nothing blocks the start of Phase 1. Q-004 (repetition ruleset) is needed
  before the arena's game-end logic; Q-001 before Phase 2.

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
| 2026-12-29 | Phase 0 scaffold created | `uv run pytest`, 2026-12-29 |
| 2026-12-29 | Colab pricing verified; cap ≈ 600–700 compute units | [COMPUTE.md](COMPUTE.md) section 4 |
| 2026-12-29 | Independent review: 13 contradictions fixed, framework chosen | D-015, D-016, D-017, [L-008](../lessons/L-008-green-tests-are-not-consistent-docs.md) |

## Known unverified statements

Everything tagged `UNVERIFIED` in the docs, to be cleared in Phase 1–2:

- `sigma_game ≈ 0.4` and the game-count table ([METHODOLOGY.md](METHODOLOGY.md)).
- Colab burn rates per GPU, and tax/card markup at checkout
  ([COMPUTE.md](COMPUTE.md), Q-007). Prices themselves are verified.
- Whether `ncu` and CPU hardware counters work on Colab
  ([MONITORING_PLAN.md](MONITORING_PLAN.md), step M9).
- Plies per game and effective FLOP/s used in the worked budget estimate
  ([COMPUTE.md](COMPUTE.md) section 7).
- Reference perft counts ([GLOSSARY.md](GLOSSARY.md)).
- Engine labelling as the cheapest data route, and Pikafish's licence
  ([OPEN_QUESTIONS.md](OPEN_QUESTIONS.md), Q-003, Q-006).
