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

1. Owner reviews [VISION.md](VISION.md), [INVARIANTS.md](INVARIANTS.md)
   (INV-12 and INV-13 are new wording, see D-005), and answers the
   owner-decides items in [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md) (Q-001 and
   Q-004 unblock the most).
2. Start Phase 1 ([ROADMAP.md](ROADMAP.md)) with the `monitor` module,
   following steps M1–M9 of [MONITORING_PLAN.md](MONITORING_PLAN.md), then
   the rules engine validated by perft against an independent reference
   (INV-5).

## Blocked

- Nothing blocks Phase 1 except Q-004 (repetition ruleset), which is needed
  before the arena's game-end logic, not before the monitor or move
  generation.

## Current baselines

The run each new change is compared with (INV-12), one per budget tier.

| Tier | Baseline run | Elo (95% interval) | Since |
| --- | --- | --- | --- |
| — | none yet | — | — |

## Recently done

| Date | What | Evidence |
| --- | --- | --- |
| 2026-12-29 | Phase 0 scaffold created | `tests/test_repo_integrity.py` passing |
| 2026-12-29 | Colab pricing verified; cap ≈ 600–700 compute units | [COMPUTE.md](COMPUTE.md) section 4, D-004 |
| 2026-12-29 | Monitoring contract and decision-coherence process added | [MONITORING.md](MONITORING.md), D-005 |
| 2026-12-29 | Monitoring stack chosen, pre-flight gate and build order planned | [MONITORING_PLAN.md](MONITORING_PLAN.md), D-006, D-007 |
| 2026-12-29 | `data/` moved to Git LFS | `.gitattributes`, D-008 |
| 2026-12-29 | Budget made a multi-axis profile with estimation rules and dataset-quality metrics | [COMPUTE.md](COMPUTE.md) sections 2, 7, 8, D-009 |
| 2026-12-29 | `macmon` declined; Mac metrics from built-ins only | D-010 |
| 2026-12-29 | `lessons/` created and seeded from this session | [lessons/](../lessons/README.md), D-011 |
| 2026-12-29 | Data organised as lots and recipes; lineage and factor diff required | [data/README.md](../data/README.md), D-012 |
| 2026-12-29 | Lessons split into one short file each; agents now commit to `main` unprompted | D-013, D-014 |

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
