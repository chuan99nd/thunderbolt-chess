# State

The single source of truth for where the project stands. Read it first, update
it last. Keep it to one screen: history belongs in git, detail in the linked
files.

**Last updated:** 2026-12-30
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
  Recipes and augmentation while reading (D-029); REC-001 and REC-002 are registered on LOT-002.
- The control `board-transformer/1.0.0` is built, **not trained**; so are the training loop (D-043), interface, FLOP counter,
  policy player, run publishing and dashboard with play, datasets and machine use over time (`scripts/dashboard.py`, D-038, D-047).

## Next

1. Owner reviews [VISION.md](VISION.md) and [INVARIANTS.md](INVARIANTS.md)
   (INV-12 and INV-13 came from D-005; INV-2 was reworded in D-016), and
   answers Q-003 in [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md).
2. Rules engine: implement perpetual chase and test it against the
   reference (D-020, L-009).
3. The baseline pair is EXP-001 on REC-001 and REC-002: 3 seeds per arm, so 6 models (D-043), about
   10 laptop hours. The owner said to train by the plan (2026-12-30). Tuned: 3e-3 for both arms. **The six trainings are stopped, by the owner's word, 2026-12-30 18:15.** `plain-s1` is saved at step 11,000 of 24,000 (`runs/20261230T102902976432-train-8356aad/last.pt`); the other five have not begun. They ran at `8356aad` from the worktree `runs/worktree-exp-001`, which must stay as it is; about 8.5 hours are left. Do not start them again without the owner's word.
   To go on, in that worktree: `caffeinate -is .venv/bin/python scripts/train.py experiments/EXP-001-baseline-pair/config.yaml --all --runs ../../runs`.
   Not started, its queue stopped too: the cheap look of Q-016, twelve short sweeps, about 45 minutes; `runs/queue-h018.sh`, log `runs/queue-h018.log`. It runs only once all six are done.
   Then publish the records and register `final.pt` of each. Matches wait for items 2 and 4.
4. The frozen opening suite; the round-robin fit; a measured `sigma_game`.
4a. EXP-002, four arms on the control ([plan](../experiments/EXP-002-input-and-attention-arms/plan.md), H-014 to H-017): **built, not trained.** Versions `1.1.0`, `1.2.0`, `1.3.0`, `2.0.0` give the plan's parameters and FLOPs to the digit and equal their base at step 0. Waiting for the owner: the two *owner* boxes of the plan's section 8; the failing slow test `test_it_can_fit_256_positions_and_their_replies` (the test draws new replies on each pass; INV-14); whether attention tables should be decayed (they are not, the shared templates are). Until that test is settled the reply arm is **not committed**: `models/board-transformer/1.3.0/`, its test, and the changes to `train.py`, `data/recipes.py`, `compute.py`, `scripts/train.py`, `tests/test_train.py`, `tests/test_recipes.py` are in the working tree of `main`. Then: repeatable overfit checks for 1.2.0 and 2.0.0, 200-step runs, tuning. Trains only after EXP-001's six.
5. Rules engine speed: paused until a search exists (D-042).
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
| 2026-12-30 | EXP-002 planned and its four model versions built to the plan's counts; the training loop can add a loss on the opponent's reply and computes the same as before without it; `rules.legal_moves` can take a board with the turn changed (`allow_waiting_check`). Nothing trained | [plan](../experiments/EXP-002-input-and-attention-arms/plan.md) sections 3 and 8; `tests/test_board_transformer_*.py` |
| 2026-12-30 | Four hypotheses on attention heads and activations, none expected to gain much; cheap checks come first (H-019 to H-022, A-046 to A-052, Q-017). No plan yet | [MODEL_DESIGN.md](MODEL_DESIGN.md) section 3 |
| 2026-12-30 | Four hypotheses from a read of the literature, each an arm on the control at little or no cost per move: rule-derived inputs, a table of attention biases, a reply output, a bias generated from the position (H-014 to H-017; A-039 to A-043). No plan yet | [MODEL_DESIGN.md](MODEL_DESIGN.md) section 3 |
| 2026-12-30 | Training step 55% faster than the plain one with the same gradient: about 4,750 samples/s, 45% of the GPU's ceiling (D-043, D-044, [OPTIMIZATION.md](OPTIMIZATION.md)) | run `20261230T075248451276-benchmark-6892935` |
| 2026-12-30 | EXP-001 tuning, eight runs and one failed: 3e-3 gives the lowest validation policy loss in both arms (2.33 and 2.31 after 3,000 steps). A defect of our attention kernels found and corrected on the way ([OPTIMIZATION.md](OPTIMIZATION.md) section 9, L-021) | `experiments/EXP-001-baseline-pair/results/` |
| 2026-12-30 | Training loop with checkpoints, scores on fixed positions and history (`scripts/train.py`); the whole chain, run to Elo, passed at toy scale in a temporary store | `tests/test_train.py`; a 200-step trial, not kept |
| 2026-12-30 | Hypotheses and assumptions indexed ([HYPOTHESES.md](HYPOTHESES.md)), every assumption with a check and a criterion ([ASSUMPTIONS.md](ASSUMPTIONS.md)) (D-040, D-041) | `tests/test_repo_integrity.py` |
| 2026-12-29 | Rules engine agrees with the reference on moves and game end, chase excepted | `uv run pytest` and `uv run pytest -m slow`, 2026-12-29 |
| 2026-12-29 | Rules engine speed, exploratory: 84.5 M perft leaf nodes/s (median of 5, range 84.0–85.5), laptop | perft 5 from the start position, release build, 2026-12-29; no run record |
| 2026-12-29 | LOT-001: 10,000 Pikafish games, 1.72 M positions, 6.9 MB, 2.9 CPU-hours on the laptop | `data/manifests/lots/LOT-001-pikafish-pilot.yaml`, commit `762380f` |
| 2026-12-29 | LOT-002: 30,000 Pikafish games, 5.82 M positions, 102 MB, 18.4 CPU-hours on the laptop | `data/manifests/lots/LOT-002-pikafish-main.yaml`, commit `e67ad84` |
| 2026-12-29 | Lot decoding, exploratory: 10.3 M positions/s in random order on one core (median of 7, range 10.2–10.5) | D-023; run `20261229T040512189536-benchmark-3386019` |
| 2026-12-29 | Arena and rating smoke, exploratory: Pikafish at 1,000 nodes against 2,000 scored 0.244, −197 Elo (95% interval −270 to −124, 40 pairs) | `scripts/play_match.py`, random openings (6 plies, seed 11), laptop, 2026-12-29; uncommitted code, no registered run |

## Known unverified statements

Hypotheses, the assumptions each rests on and what tests them:
[HYPOTHESES.md](HYPOTHESES.md). Whether an assumption holds:
[ASSUMPTIONS.md](ASSUMPTIONS.md). A hypothesis gets no verdict before those
it rests on hold (D-041).
