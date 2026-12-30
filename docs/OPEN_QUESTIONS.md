# Open questions

Things not yet known or decided. When one is resolved, move the answer to
[DECISIONS.md](DECISIONS.md) and mark it here as `resolved → D-nnn` (do not
delete it; the ID stays reserved).

"Owner decides" means an agent may research and recommend but must not settle
it alone.

| ID | Question | Who decides | Needed by |
| --- | --- | --- | --- |
| Q-001 | What does "LLM" mean for this project? | resolved → D-022 (three families) | — |
| Q-002 | Numeric budget tiers (FLOPs per move, training FLOPs) | owner, on agent's proposal | Phase 2 |
| Q-003 | Source of training data | owner, on agent's proposal | Phase 2 |
| Q-004 | Xiangqi ruleset for repetition and adjudication | resolved → D-020 (as Fairy-Stockfish rules it) | — |
| Q-005 | ML framework | resolved → D-015 (PyTorch) | — |
| Q-006 | Anchor opponents beyond the random mover | agent proposes, owner confirms | Phase 3; Phase 1 needs only the random mover |
| Q-007 | Which Colab runtime to use (pricing and menu: answered, see notes) | agent measures, owner confirms | before first paid run |
| Q-008 | How many training seeds per configuration the budget allows | agent proposes | Phase 2 |
| Q-009 | Install full Xcode (Instruments) on the laptop? (`macmon`: resolved → D-010, not installed) | owner | Phase 4, only if needed |
| Q-010 | How a budget tier is stated so that NNUE with alpha-beta and the two transformers can be compared | agent proposes, owner confirms | Phase 2, before the screening plan |
| Q-011 | Where the model store is backed up, if anywhere | owner | before the first model that cost money to train |
| Q-012 | Architecture of the board-transformer baseline: input encoding, block, output heads, loss, size | resolved → D-030, D-031, D-032, D-034, D-035, D-036 | — |
| Q-013 | Protocol for ablations: primary metric while Elo cannot be registered, arms and seeds the budget allows | agent proposes, owner confirms | before the first ablation plan |
| Q-014 | Does training on the teacher's own positions leave the model weak in the positions its own play reaches? | agent proposes | before the first lot after LOT-002 |
| Q-015 | Do gains measured without search hold once a search uses the network? | agent proposes | before a design is chosen for Phase 4 |
| Q-016 | Does the learning rate that wins a short sweep also win a full training? | agent proposes | before the first arm after EXP-001 is tuned |
| Q-017 | How many attention heads, of what design, and which activation? | owner, on agent's proposal | before the arms after EXP-002 are planned |

## Notes

### Q-001 — What "LLM" means here

The owner's brief says "an LLM that plays xiangqi". Readings, from narrow to
broad:

1. A **language-model-style** network: a decoder-only transformer trained on
   move sequences as tokens, predicting the next move.
2. Any **transformer** over a board or move representation, with policy and/or
   value outputs.
3. Any **neural** player (CNN, transformer, hybrid), with or without search.

A general-purpose pretrained text LLM prompted to play is out of scope: it
cannot be trained within the budget and would not teach the hardware
lessons.

Resolved → D-022: reading 3, narrowed to three families, of which reading 1
is one.

### Q-002 — Budget tiers

A tier is a set of caps, not one number (D-009): network FLOPs per move
(mean and maximum), training FLOPs, and the dataset or data budget. Needs
Phase 1 measurements first — device ceilings, plies per game — because the
cost of *evaluation* (a 1,500-game match at the tier) is what limits how
heavy a tier can be. Paper estimates in [COMPUTE.md](COMPUTE.md) section 7
narrow the range before then.

### Q-003 — Training data

Options: self-play from scratch; positions labelled by a strong engine
(distillation); human game records. They differ greatly in cost, in licence
terms and in what the experiment then measures. Engine labelling on the
laptop is probably the cheapest route to a usable signal (`UNVERIFIED`).

Pikafish, checked 2026-12-29 in release `Pikafish-2026-09-06`
(<https://github.com/official-pikafish/Pikafish/releases>): the program is
GPL-3.0 (`Copying.txt`); its network file has its own terms
(`NNUE-License.md`): legal use only, no commercial use without permission,
and the same for weights derived from it. Whether a model trained on its
labels counts as derived is not stated. The owner approved a pilot lot; the
question itself stays open until the pilot is read.

The pilot, LOT-001 (its manifest has the detail): 10,000 games at 10,000
nodes per move gave 1.63 M labelled positions for 2.9 CPU-hours on the
laptop, 22 minutes on 8 processes: 6.4 ms per label, so 10 M labels would
cost about 18 CPU-hours. Games averaged 172 plies, well above the 100
assumed in COMPUTE.md section 7; 4.2% of positions are duplicates; 47% of
labels lie within 100 centipawns of level. What the pilot does not show is
its yield: no model has been trained on it.

Candidate lines (MultiPV), measured on 400 positions of LOT-001 against the
engine's own move at 200,000 nodes (exploratory, 2026-12-29, laptop): time
per search follows the node count and not the number of lines (about 5 ms
at 10,000 nodes, 10 at 20,000, 21 at 40,000). The lines share the nodes,
so the top move is worse: it matches the reference in 59% of positions
with 1 line, 47% with 4 and 40% with 8, at 10,000 nodes. Matching the
1-line quality takes about as many times the nodes as there are lines.
The reference move is among the candidates in 80% (4 lines) and 92%
(8 lines).

### Q-004 — Ruleset

Resolved → D-020: the game ends as Fairy-Stockfish rules it. Perpetual
chase is decided but not yet implemented.

### Q-005 — Framework

Resolved → D-015: PyTorch.

### Q-006 — Anchors

A strong open-source engine run at a fixed, limited node count would give a
stable strength ladder. Pikafish is the obvious candidate; it is GPL-3
licensed (see Q-003), so it would be used only as an external binary over
its protocol, never linked or copied into this code.

### Q-007 — Colab

Answered on 2026-12-29 and recorded in [COMPUTE.md](COMPUTE.md) section 4:
official prices, the 90-day expiry, and the cap converted to compute units
and GPU-hours; purchasing approach in D-004.

Still open:

- **Which runtime.** Measure samples per compute unit for our own training
  workload on T4, L4 and A100 (a few minutes each) once a candidate model
  exists.
- **Real burn rates.** Published rates are unofficial and were reported
  rising in late 2026; read them in the Colab interface.
- **Checkout total.** Tax and card markup for a Vietnamese account are
  unknown until the first purchase; record the actual charge in the ledger.
- **Pay As You Go or one month of Pro+.** D-004 sets Pay As You Go as the
  provisional default; the owner may switch.

### Q-009 — Tools on the laptop

`macmon`: not installed; what the Mac does and does not measure is stated
in D-010, narrowed by D-045.

Xcode is **not required** by anything planned. Apple's profiler,
Instruments, ships only inside full Xcode, and is the one way to see
per-operation timing on the Apple GPU and CPU cache-miss counters. Deep
kernel-level work can be done on CUDA instead. Recommendation: do not
install it unless Phase 4 hits a question on the Mac that only Instruments
can answer. Installing software on the owner's machine is the owner's call.

### Q-010 — One tier for three families

The two transformers cost floating-point FLOPs on a GPU; NNUE with
alpha-beta costs integer, sparse, incrementally updated work on the CPU,
and visits far more positions per move. FLOPs per move do not put them on
one scale. Options to weigh: compare across families only at equal ms per
move on the laptop (the realized leaderboard), with FLOPs used only inside
a family; or count NNUE's arithmetic as FLOPs by a stated convention.
Whether "the laptop" means its CPU for one family and its GPU for the
others must be said either way.

### Q-011 — A second copy of the model store

Registered weights sit in `models/weights/` on the laptop, outside git
(D-024). The manifest in git proves what a file was and cannot restore it.
Options: nothing (retrain from the recorded run, at its recorded cost); a
periodic copy to an external disk or cloud storage; Git LFS after all for
the few models results depend on. Free while models are trained on the
laptop; a decision is needed before the first paid training run.

### Q-012 — The baseline's architecture

The research and the agent's proposal are in
[MODEL_DESIGN.md](MODEL_DESIGN.md) sections 3 and 5. To settle, with the
owner: whether the control is a plain pre-LN encoder or the Lc0 recipe
scaled down; whether past positions are an input; the policy target (the
move played, or a distribution over the teacher's candidates in LOT-002)
and the value target (the game's result, the teacher's score, or both)
with their weights; and the size. Settled: the board is read from the
side to move's view (D-030); the value learns the game's result, with
the teacher's score as an arm (D-031); 6 layers of width 128 (D-032).
The block is a plain pre-LN encoder (D-034); the policy learns the
move played (D-035); outputs, loss weights and an input of pieces alone
(D-036). Resolved; the specification is the model version
`board-transformer/1.0.0` under `models/` (D-037).

### Q-013 — How ablations are read

Elo cannot be registered until perpetual chase and the frozen opening
suite exist, and a proxy may choose only with its measured correlation
with Elo ([METHODOLOGY.md](METHODOLOGY.md) section 6). Options: run
ablations on proxies now, labelled exploratory, and confirm the
survivors by Elo later; or wait for the arena. Also open: how many arms
and seeds, given that each arm's learning rate is retuned and that
tuning counts against the budget (Q-008 asks the same for seeds alone).

### Q-014 — Positions the model reaches by itself

LOT-002 holds positions from a strong engine playing itself. A weak model
soon leaves them, through mistakes that engine does not make, and nothing
in the lot shows it what to do there. That this costs strength here is
`UNVERIFIED`. Possible check: label positions from the model's own games
with the same teacher and compare policy and value loss on them with the
loss on the validation split, at matched game phase.

### Q-015 — From policy play to search

EXP-001 and the planned arms play the policy's first choice, one evaluation
per move. A search leans on the value output as well, so an arm that wins
without search may gain nothing with it, or the reverse (`UNVERIFIED`).
Possible check: replay the match of a winning arm against its baseline with
the same search and the same number of evaluations per move on both sides.

### Q-016 — A short sweep for a long training

Every arm's peak learning rate is chosen on runs of 3,000 steps, an eighth
of a training, with the schedule compressed to that length. Nothing
guarantees that the winner is also best at 24,000 steps (asked by the owner,
2026-12-30).

**H-018.** The rate that wins the 3,000-step sweep gives, after 24,000
steps, a policy loss on validation at most 0.02 nats above that of either
neighbour on the grid. The claim is about loss, not Elo (A-010). 0.02 is what
separated the plain and the mirrored arm in the sweep: a larger error than
that could hide or invent the effects we look for.

- **Prediction (INV-12), by the agent, `UNVERIFIED`:** it holds, with a
  chance of about 85%. 3e-3 stays ahead of 1e-3, but its lead falls from 0.10
  nats to under 0.05.
- **Cheap look first,** about 45 minutes, exploratory: the same four rates at
  375, 750 and 1,500 steps, plain arm, seed 0. Would a sweep an eighth as
  long have picked what 3,000 steps picked, and does the best rate fall as
  runs grow longer?
  *Agreed by the owner 2026-12-30, queued behind the six trainings of
  EXP-001.* Predicted before it ran, `UNVERIFIED`: 3e-3 wins at 750 and 1,500
  steps; at 375 it wins with a chance of about 65%, else 1e-2 does. If a
  length picks 1e-3 or 3e-4, or the best rate falls as runs grow, H-018 loses
  force and the long test is worth its hours. One seed: a lead smaller than
  the spread between seeds (A-044) is not read as a win.
- **The test,** about 3 hours per seed: the plain arm at 1e-3 and at 1e-2 for
  24,000 steps, each paired with the EXP-001 run of the same seed at 3e-3.
  How many seeds it needs follows from A-044 and is set in its plan.
- **Verdict:** with `d` the loss at 3e-3 minus the loss at a neighbour, and
  its 95% interval over seeds: supported if the upper end is below 0.02 for
  both neighbours, refuted if the lower end is above 0.02 for one, otherwise
  undecided.
- **What follows:** supported → arms go on being tuned at 3,000 steps.
  Refuted → sweeps get longer or finer, and the rate of the control is
  chosen again. EXP-001 compares its arms at one rate either way.

### Q-017 — Heads and activation

Asked by the owner, 2026-12-30. Evidence: [MODEL_DESIGN.md](MODEL_DESIGN.md)
section 3. Arguments: [HYPOTHESES.md](HYPOTHESES.md). Every claim is about
Elo at equal FLOPs per evaluation, policy play without search, and each arm
changes one thing. 20 Elo is the smallest effect that matters, as in EXP-002.

- **H-019.** 8 heads of depth 16 are at least 20 Elo stronger than the
  control's 4 of depth 32.
- **H-020.** 8 heads whose attention tables are mixed by a learned 8 × 8
  matrix before the softmax and another after it, feed-forward 211 to pay
  for it, are at least 20 Elo stronger than 8 heads without mixing.
- **H-021.** GEGLU with 170 units is at least 20 Elo stronger than the
  control's 256 units with GELU. GEGLU and not SwiGLU: the two do equally
  well in the sources, and GEGLU changes only the gate.
- **H-022.** ReLU in place of GELU is within 20 Elo of the control, either
  way.

**Predictions (INV-12), by the agent, before any code, `UNVERIFIED`:**

| | Elo expected | Chance that it is true |
| --- | --- | --- |
| H-019 | +5, anywhere in −15 to +25 | 10% |
| H-020 | +5, anywhere in −15 to +30 | 10% |
| H-021 | 0, anywhere in −20 to +25 | 7% |
| H-022 | −2, anywhere in −15 to +10 | 95%, but A-052 more likely fails than holds |

So none is expected to be a large gain, and three seeds see a true gain of
20 Elo in at most 40% of cases (EXP-002 plan, section 4). Proposed order,
cheapest first, each step able to end the matter:

1. **Checks without a training:** A-048 on the CPU; A-046 and A-052 on the
   GPU, minutes each, once it is free.
2. **Checks on the trained control:** A-047 and A-051, after EXP-001.
3. **A look at the curve,** about 50 minutes, exploratory: 2, 4, 8 and 16
   heads, 3,000 steps, seed 0. One seed; it can show a cliff, not a small gain.
4. **Trainings,** only for what is left and after EXP-002: about 5 laptop
   hours per arm with its sweep, about 10 for H-020.

The number of heads may depend on the attention bias: the chess report of
gains from thin heads had one. If a bias arm of EXP-002 enters the baseline,
H-019 is asked again on that baseline.
