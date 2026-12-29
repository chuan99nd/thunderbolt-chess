# Open questions

Things not yet known or decided. When one is resolved, move the answer to
[DECISIONS.md](DECISIONS.md) and mark it here as `resolved → D-nnn` (do not
delete it; the ID stays reserved).

"Owner decides" means an agent may research and recommend but must not settle
it alone.

| ID | Question | Who decides | Needed by |
| --- | --- | --- | --- |
| Q-001 | What does "LLM" mean for this project? | owner | Phase 2 |
| Q-002 | Numeric budget tiers (FLOPs per move, training FLOPs) | owner, on agent's proposal | Phase 2 |
| Q-003 | Source of training data | owner, on agent's proposal | Phase 2 |
| Q-004 | Xiangqi ruleset for repetition and adjudication | owner, on agent's proposal | Phase 1 (arena) |
| Q-005 | ML framework | agent proposes, owner confirms | Phase 2 |
| Q-006 | Anchor opponents beyond the random mover | agent proposes, owner confirms | Phase 1 |
| Q-007 | Colab GPU menu, pricing, and which runtime to use | agent verifies | before first paid run |
| Q-008 | How many training seeds per configuration the budget allows | agent proposes | Phase 2 |

## Notes

### Q-001 — What "LLM" means here

The owner's brief says "an LLM that plays xiangqi". Readings, from narrow to
broad:

1. A **language-model-style** network: a decoder-only transformer trained on
   move sequences as tokens, predicting the next move.
2. Any **transformer** over a board or move representation, with policy and/or
   value outputs.
3. Any **neural** player (CNN, transformer, hybrid), with or without search.

A general-purpose pretrained text LLM prompted to play is assumed out of
scope: it cannot be trained within the budget and would not teach the
hardware lessons. Working assumption until the owner answers: reading 3 is
the candidate space, with reading 1 as one candidate family in the screening.

### Q-002 — Budget tiers

Needs Phase 1 measurements first (what the laptop does per second, how long a
game takes). Proposal to be written with numbers, not guessed now.

### Q-003 — Training data

Options: self-play from scratch; positions labelled by a strong engine
(distillation); human game records. They differ greatly in cost, in licence
terms and in what the experiment then measures. Engine labelling on the
laptop is probably the cheapest route to a usable signal (`UNVERIFIED`).

### Q-004 — Ruleset

Xiangqi repetition rules (perpetual check, perpetual chase) differ between
rule bodies and are intricate to implement in full. The arena needs one
written, testable rule: for example a simplified repetition rule plus a
move-limit draw. Whatever is chosen applies identically to all players and is
recorded as a known limitation.

### Q-006 — Anchors

A strong open-source engine run at a fixed, limited node count would give a
stable strength ladder. Pikafish is the obvious candidate; it is GPL-3
licensed (`UNVERIFIED`), so it would be used only as an external binary over
its protocol, never linked or copied into this code.

### Q-007 — Colab

Verify on the official pricing page: compute-unit price, units per hour per
GPU type, session limits. Convert the 2,000,000 VND cap into GPU-hours per
type and record it in [COMPUTE.md](COMPUTE.md).
