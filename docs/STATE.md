# State

The single source of truth for where the project stands. Read it first, update
it last. Keep it to one screen: history belongs in git, detail in the linked
files.

**Last updated:** 2026-12-29
**Phase:** 0 — Scaffold (exit gate pending the owner's review)

## Now

- Scaffold written: agent guide, vision, invariants, methodology, compute
  budget framework, roadmap, experiment and report templates, integrity tests.
- No model, no data, no rules engine yet. No money spent.

## Next

1. Owner reviews [VISION.md](VISION.md), [INVARIANTS.md](INVARIANTS.md) and
   answers the owner-decides items in [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md)
   (Q-001 and Q-004 unblock the most).
2. Start Phase 1 ([ROADMAP.md](ROADMAP.md)): rules engine first, validated by
   perft against an independent reference (INV-5).

## Blocked

- Nothing blocks Phase 1 except Q-004 (repetition ruleset), which is needed
  before the arena's game-end logic, not before move generation.

## Recently done

| Date | What | Evidence |
| --- | --- | --- |
| 2026-12-29 | Phase 0 scaffold created | `tests/test_repo_integrity.py` passing |

## Known unverified statements

Everything tagged `UNVERIFIED` in the docs, to be cleared in Phase 1–2:

- `sigma_game ≈ 0.4` and the game-count table ([METHODOLOGY.md](METHODOLOGY.md)).
- Colab GPU menu and pricing ([COMPUTE.md](COMPUTE.md), Q-007).
- Reference perft counts ([GLOSSARY.md](GLOSSARY.md)).
