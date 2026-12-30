# EXP-001 — The baseline pair: the control board transformer, plain and mirrored

- **Kind:** confirmatory
- **Author / date:** agent, at the owner's request · 2026-12-29
- **Plan committed at:** (commit hash, filled in right after committing this file)
- **Status of this plan:** a draft for the owner. Sections 3, 4 and 7 hold
  choices the owner has not confirmed (marked **proposed**); nothing is
  run before they are.

Every number below that is not a count is an estimate on paper, right
within a factor of 2 at best ([COMPUTE.md](../../docs/COMPUTE.md)
section 7), and `UNVERIFIED` until measured.

## 1. Question and decision

Two questions, one set of runs.

1. **Does mirroring half the training samples left to right make the
   control stronger at equal cost?** (D-029, D-030.) Decides whether
   later recipes mirror by default.
2. **How far apart are two trainings of the same control that differ
   only in their seed?** Decides how large a difference a later arm must
   show before it is a finding
   ([MODEL_DESIGN.md](../../docs/MODEL_DESIGN.md) section 2).

It also produces the first baseline of [STATE.md](../../docs/STATE.md):
the runs every later design change is read against (INV-12), and the
first test that the whole chain — lot, recipe, model, training, store,
arena, rating — works end to end (D-022 names the risk: no known-good
neural baseline exists). For INV-1, augmentation costs no training FLOPs
and no inference FLOPs, so any strength it adds is free.

## 2. Hypothesis

**H1.** At equal training FLOPs, the mirrored arm is stronger than the
plain arm by at least 20 Elo, playing its policy without search.

**H2.** Two plain trainings with different seeds differ by less than 20
Elo.

The agent predicts H1 false and H2 true (section 5).

## 3. Design

- **Factors changed:** the data recipe, in its augmentation only:
  `REC-001-pikafish-main-plain` against
  `REC-002-pikafish-main-mirror-half` (`mirror-lr` at share 0.5).
- **Factors held equal:** code commit; the model version,
  [`board-transformer/1.0.0`](../../models/board-transformer/1.0.0/README.md)
  (D-037), with the targets and loss weights of D-031, D-035 and D-036;
  training config (below); the lot,
  LOT-002, its split and the order positions are read in (D-029, item
  3); seeds; inference settings; evaluation assets; device and
  precision. Hashes of the recipes, the lot and the config are written
  to `config.yaml`, committed before the first run: neither recipe is
  registered today.
- **Budget tier:** no numeric tier exists (Q-002). Both arms have the
  same model and the same number of training steps, so inference FLOPs
  and training FLOPs are equal by construction. This is the "better
  training recipe" row of [COMPUTE.md](../../docs/COMPUTE.md) section 2.
- **Training config (proposed):**

  | Setting | Value |
  | --- | --- |
  | optimizer | AdamW, betas 0.9 and 0.999, weight decay 0.01 on weight matrices only |
  | learning rate | linear warmup over 1,000 steps, then cosine to zero; the peak is tuned (below) |
  | batch size, steps | 1,024 × 24,000 = 24.6 M samples, about 4 passes over the training split |
  | gradient clipping | global norm 1.0 |
  | precision, dropout | float32; none |
  | initialization | the framework's defaults for each layer type |

- **Tuning (proposed):** the peak learning rate is chosen on the plain
  arm from 3e-4, 1e-3 and 3e-3, each trained for 3,000 steps with seed 0
  on a schedule compressed to that length, by policy loss on the
  validation split. Both arms use the winner. If the winner is at an
  edge of the range, the range is extended once before going on. These
  runs are tuning overhead and are not results.
- **Budget card per arm (estimated):**

  | Field | Estimated |
  | --- | --- |
  | parameters; bytes at float32 | 841,987; 3.4 MB (counted) |
  | FLOPs per evaluation | 0.1744 GFLOP (counted; per block in the version's metadata) |
  | evaluations per move; sequential steps per move | 1; 1 |
  | network FLOPs per move (mean, max) | 0.17 GFLOP, 0.17 GFLOP |
  | non-network CPU-ms per move | not estimated: legal moves and the mask, per move |
  | ms per move on the laptop; peak memory | not estimated before the first measurement |
  | samples seen; training FLOPs | 24.6 M; `3 × 0.17e9 × 24.6e6` ≈ 1.3e16 per run |
  | tuning overhead | 3 runs of 1/8 length ≈ 0.5e16, shared by both arms |
  | training hours, compute units, VND | about 17 h per run on the laptop at an assumed 0.2 TFLOP/s; 0; 0 |
  | dataset; generation CPU-hours; prior knowledge | LOT-002; in its manifest once registered; Pikafish at 20,000 nodes (move played and game result only) |

- **Controls:** the plain arm is the baseline. A uniform-random mover
  is the anchor (Q-006 has named no stronger one). The seed-against-seed
  matches of H2 are the A/A check at the level of a training.
- **Data:** LOT-002, 30,000 games; about 6 M positions by extrapolation
  from the 16,896 games written when this plan was drafted (3.36 M
  plies). Every 20th game is validation and is never augmented.
- **Evaluation assets:** the frozen opening suite, which does not exist
  yet; its version and hash go into `config.yaml`. Matches use 500 of
  its openings, the same for every match.
- **Seeds (proposed):** 3 per arm: 1, 2, 3. One seed fixes the initial
  weights and the order of the data, so run *s* of one arm and run *s*
  of the other start from the same weights and read the same positions.
  Seed 0 is used for tuning only.
- **Curves:** validation and a fixed training subset of 50,000 positions
  each are scored every 500 steps, per output head, against samples seen
  and training FLOPs, with the learning rate beside each point
  ([METHODOLOGY.md](../../docs/METHODOLOGY.md) section 9). Checkpoints
  are kept at 1/16, 1/8, 1/4, 1/2 and all of the run, with optimizer
  state. The rate decays, so these snapshots are mid-schedule and are
  not read as shorter trainings. No search sweep: the players have no
  search.

## 4. Primary metric and analysis

- **Primary metric:** the Elo difference, mirrored minus plain, between
  final checkpoints, each playing the legal move its policy rates
  highest, one evaluation per move, in colour-swapped pairs from the
  frozen suite.
- **Matches (proposed):**

  | Match | Pairings | Opening pairs each | Games |
  | --- | --- | --- | --- |
  | H1 | mirrored *s* against plain *s*, for *s* = 1, 2, 3 | 500 | 3,000 |
  | H2 | plain 1–2, 1–3, 2–3 | 500 | 3,000 |
  | anchor | each of the 6 models against the random mover | 100 | 1,200 |

- **Analysis:** per pairing, `rating.estimate` on the pair scores
  (D-027): score, Elo, delta-method and bootstrap intervals. For H1
  also the three pairings pooled, 1,500 pairs. For H2 the largest
  absolute Elo difference of the three pairings, called the seed spread.
- **Sample size:** 1,500 pooled pairs (3,000 games) detect about 14 Elo
  at 5% significance and 80% power if `sigma_game` is 0.4, which is
  `UNVERIFIED`; the planned 20 Elo leaves room for it to be larger. The
  count is fixed: no match is stopped or extended on its score.
- **What the pooled interval does not cover:** it treats games as the
  unit, and there are only three trainings per arm. That is why the
  decision rule also asks for agreement between seeds and compares with
  the seed spread.
- **Secondary metrics**, reported and not used for the decision: policy
  and value loss, policy top-1 accuracy and value error on validation;
  the gap between the training subset and validation; the probability
  the unmasked policy puts on legal moves (D-036); draw rate, game
  length and termination reasons; samples per second of each arm.

## 5. Baseline and predictions (INV-12)

- **Baseline run:** none exists. The plain arm becomes it.
- **Reasoning:** a 0.84 M model over about four passes of 6 M positions
  is short of capacity, not of data, so the gap between training and
  validation should be small, and mirroring, which mainly adds data,
  should change little. Xiangqi's start position is symmetric left to
  right but play is not, so the mirrored samples are plausible
  positions, not noise. Two seeds of one small model should land close.

| Metric | Role | Baseline | Predicted | Smallest effect that matters / margin |
| --- | --- | --- | --- | --- |
| Elo, mirrored − plain, pooled | primary | 0 by definition | +5, anywhere in −15 to +25 | 20 Elo; equivalence margin ±20 |
| seed spread of the plain arm | primary for H2 | — | under 20 Elo | 20 Elo |
| score of every model against the random mover | guardrail | — | above 0.95 | must be above 0.90 |
| fouls in all matches | guardrail | — | 0 | must be 0 |
| validation policy top-1 accuracy, plain | secondary | — | 30–45% | — |
| validation loss minus training-subset loss, policy, plain, at the end | secondary | — | under 0.05 nats | — |
| samples per second, mirrored ÷ plain | guardrail | 1 | 0.85–1.0 | must be above 0.75 |

## 6. Decision rule

Written before any data exists.

- **A guardrail fails** → the experiment is invalid: find the fault
  before anything is concluded. A model that does not beat the random
  mover means a bug or a size that cannot learn (D-032's revisit
  clause), not a result about augmentation.
- **H1, mirroring helps:** the pooled interval lies above 0, all three
  seeds agree in sign, and the pooled estimate exceeds the seed spread →
  later recipes mirror by default and the mirrored runs are the
  baseline.
- **H1, equivalent:** the pooled interval lies inside ±20 Elo → the
  plain runs are the baseline and mirroring stays off, being the simpler
  recipe.
- **H1, mirroring hurts:** the pooled interval lies below 0 and all
  three seeds agree → plain is the baseline; the surprise is explained
  before anything is built on it.
- **Otherwise** inconclusive: plain is the baseline, the interval is
  reported, and no claim is made about augmentation.
- **H2:** the seed spread is recorded as the smallest difference a
  later single-seed comparison can call a finding. If it is 20 Elo or
  more, H2 is false and later arms need seeds of their own: that goes to
  Q-013.

## 7. Cost

- **Contradicted on 2026-12-30:** the assumed rate below is 8 times too
  low (A-002 in [ASSUMPTIONS.md](../../docs/ASSUMPTIONS.md)). By the
  measured one a run takes about 2.2 hours and all of the training about 14.
  The estimate is kept until the owner has decided what to change.
- **Laptop time (proposed):** 6 runs and the tuning, about 6.4
  run-lengths ≈ 110 hours of training at the assumed rate, plus about
  7,200 games of roughly 200 plies ≈ 2.4e14 FLOPs of inference, under an
  hour of arithmetic and more in practice at batch size 1. The laptop is
  the owner's working machine: this is days of it.
- **Paid compute:** none planned. If the measured rate makes the total
  more than twice this estimate, the run stops and the owner chooses
  between fewer samples, fewer seeds and a paid runtime (an owner
  decision under AGENTS.md).
- **Deadline:** 10 days from the first training step to the last match.

## 8. Pre-flight

Nothing here runs until every box is ticked. Most of it is not built.

- [ ] the owner has confirmed the proposed choices of sections 3, 4, 7
- [ ] LOT-002 is complete and registered; REC-001 and REC-002 are
      registered; their hashes are in `config.yaml`
- [ ] PyTorch is installed (D-015); the shared interface, the version's
      `model.py`, the training loop and the policy player adapter exist,
      each with tests, including that a
      position and its colour-swapped image give the same input (D-030).
      *2026-12-29: built and tested but for the training loop*
- [ ] the model overfits a tiny batch; the whole chain has run at toy
      scale on the laptop (INV-9)
- [x] the FLOP counter agrees with a hand calculation on a tiny model
      (INV-5), and its count replaces the estimates above
      (`tests/test_compute.py`, 2026-12-29)
- [ ] perpetual chase is implemented (D-020) and the frozen opening
      suite exists, built to exclude LOT-002 (INV-8)
- [ ] every assumption H-001 and H-002 rest on holds, or the analysis no
      longer needs it ([HYPOTHESES.md](../../docs/HYPOTHESES.md), D-041);
      A-022 asks for a change to section 4
- [ ] each run is longer than an hour, so the efficiency gate has passed
      on the laptop and its output is in `results/`
      ([MONITORING_PLAN.md](../../docs/MONITORING_PLAN.md) section 4)
- [ ] a toy run has given a measured rate, and the cost of section 7 is
      redone from it

The training may run before chase and the suite exist; the matches may
not. Results on proxies alone conclude nothing here
([METHODOLOGY.md](../../docs/METHODOLOGY.md) section 6).

## 9. Known risks and systematics

- **Seed variance mistaken for an effect.** Controlled by three seeds
  per arm, the agreement condition and the seed spread; three is still
  few, and the report says so.
- **One learning rate for two arms.** It is tuned on the plain arm; if
  the mirrored arm wants another, the comparison favours plain. Measured
  by nothing in this plan; the report states it as a limit.
- **Deterministic players.** Each model always answers a position the
  same way, so all variety comes from the 500 openings; two near-equal
  models may repeat long stretches of games. Checked by counting
  distinct games.
- **Opening suite leaked into training, or too narrow.** The suite is
  built to exclude the lot; its breadth is reported.
- **Labels carry our rules.** Game results in LOT-002 score a perpetual
  chase as a draw and adjudicate at 300 plies (D-020), in both arms
  alike.
- **A bug common to both arms** — in the view transform, the mask or
  the move mapping — is invisible to the comparison. The anchor
  guardrail and the transform's own test are the only checks.
- **Thermal throttling and other load** on the laptop change timing,
  not results; timing is reported with the conditions it was taken in.
- **Runs in sequence on one machine.** Code must not change between the
  first run and the last; all six record the same commit.
