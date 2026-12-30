# EXP-001 — The baseline pair: the control board transformer, plain and mirrored

- **Kind:** confirmatory
- **Author / date:** agent, at the owner's request · 2026-12-29; revised
  2026-12-30, before any run: cost from a measured rate, 8 seeds, an
  analysis that carries the variance between seeds (D-042)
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
Elo in 95% of cases: the standard deviation between seeds, `tau`, is at
most 7.2 Elo (`1.96 × sqrt(2) × 7.2 = 20`).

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
  to `config.yaml`, committed before the first run.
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

- **Tuning (proposed):** the peak learning rate is chosen for each
  arm from 3e-4, 1e-3 and 3e-3, each trained for 3,000 steps with seed 0
  on a schedule compressed to that length, by policy loss on the
  validation split. Each arm uses its own winner, so neither is favoured
  and A-020 is not needed. If a winner is at an edge of the range, the
  range is extended once for both arms. These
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
  | tuning overhead | 3 runs of 1/8 length ≈ 0.5e16 |
  | training hours, compute units, VND | about 2.2 h per run on the laptop at the measured 1.59 TFLOP/s (A-002); 0; 0 |
  | dataset; generation CPU-hours; prior knowledge | LOT-002; 18.4; Pikafish at 20,000 nodes (move played and game result only) |

- **Controls:** the plain arm is the baseline. A uniform-random mover
  is the anchor (Q-006 has named no stronger one). The seed-against-seed
  matches of H2 are the A/A check at the level of a training.
- **Data:** LOT-002, 30,000 games; 5.82 M positions. Every 20th game is validation and is never augmented.
- **Evaluation assets:** the frozen opening suite, which does not exist
  yet; its version and hash go into `config.yaml`. Matches use 500 of
  its openings, the same for every match.
- **Seeds (proposed):** 8 per arm: 1 to 8. One seed fixes the initial
  weights and the order of the data, so run *s* of one arm and run *s*
  of the other start from the same weights and read the same positions.
  Seed 0 is used for tuning only. Why 8, from
  [power.py](power.py) at `sigma_game` 0.4 (simulated; `tau` is unknown):

  | Seeds per arm | Training hours | Chance to see a 20 Elo gain, `tau` = 5 / 10 | Half-width of the interval, Elo |
  | --- | --- | --- | --- |
  | 3 | 15 | 40% / 23% | 25 / 37 |
  | 5 | 24 | 84% / 53% | 13 / 19 |
  | 6 | 29 | 93% / 66% | 11 / 17 |
  | **8** | **38** | **99% / 83%** | **9 / 13** |
  | 10 | 46 | 100% / 92% | 8 / 12 |

  Of these, eight is the fewest that keeps 80% when seeds spread by 10 Elo.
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
  | H1 | mirrored *s* against plain *s*, for *s* = 1 to 8 | 500 | 8,000 |
  | H2 | every two plain seeds: 28 pairings | 500 | 28,000 |
  | anchor | each of the 16 models against the random mover | 100 | 3,200 |

- **Analysis of H1:** each of the 8 pairings gives one Elo difference
  (`rating.estimate`, D-027). The result is their mean with a 95% Student
  interval, 7 degrees of freedom. The training is the unit, not the game:
  the scatter of the 8 differences holds both the noise of the games and
  the variance between seeds, so A-022 is not needed.
- **Analysis of H2:** a seed's rating is the sum of its 7 Elo differences
  to the others, divided by 8. `tau²` is the variance of the 8 ratings
  minus what the games add, `mean(SE²) / 8`; its 95% interval comes from
  the chi-square distribution with 7 degrees of freedom. Elo differences
  are taken to add up; the residuals of the fit are reported.
- **Sample size:** fixed at 8 seeds and 500 pairs per pairing. No match and
  no training is added or dropped on a score. A run that crashes is
  repeated with the same seed.
- **What 8 seeds cannot do:** show H2 true unless `tau` is near 3 or less;
  at 5 they do so in about 1 case in 9. H2 will most likely end as an
  estimate with an interval, which is what later plans need.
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
| Elo, mirrored − plain, mean over seeds | primary | 0 by definition | +5, anywhere in −15 to +25 | 20 Elo; equivalence margin ±20 |
| `tau`, plain arm | primary for H2 | — | 5, anywhere in 2 to 10 | 7.2 Elo |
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

**Which recipe later work uses.** The first line that applies, with
`[lo, hi]` the interval of H1:

1. `lo > 0`: mirroring helps. It costs nothing, so any gain is taken: later
   recipes mirror by default and the mirrored runs are the baseline.
2. `hi < 0`: it hurts. Plain is the baseline, and the surprise is explained
   before anything is built on it.
3. Interval inside ±20 Elo: equivalent. Plain is the baseline, being the
   simpler recipe.
4. Otherwise inconclusive: plain is the baseline, and no claim is made.

**Verdict on H1** (at least 20 Elo), separate from the choice above:
supported if `lo ≥ 20`, refuted if `hi < 20`, otherwise undecided.

**Verdict on H2** (`tau ≤ 7.2`): supported if the upper bound of `tau` is at
most 7.2, refuted if its lower bound is above, otherwise undecided. In
every case the estimate and its interval go to Q-008 and Q-013: they set
how many seeds a later arm needs.

## 7. Cost

- **Laptop time (proposed):** 16 runs and two sweeps of 3/8 run each, 16.75
  run-lengths × 2.24 h ≈ **38 hours** of training at the measured 3,046
  samples per second (A-003); four or five nights. The first estimate, 110
  hours for 6 runs, rested on an assumed rate 8 times too low (A-002).
  About 39,000 games of roughly 200 plies at 1.8 ms per move (A-007's run)
  add about 4 hours on one core.
- **What the rate leaves out:** it is a 75-second run without the legal-move
  mask. A-037 checks it on the first full training.
- **Speed still on the table (proposed, exploratory):** the run uses 29% of
  the GPU's ceiling. Taking each batch of 1,024 as four parts of 256 and
  adding their gradients gives the same gradient up to rounding; steps of
  256 ran 28% faster ([COMPUTE.md](../../docs/COMPUTE.md) section 4), which
  would make it about 30 hours. The gate decides, and all runs use the same
  setting.
- **Paid compute:** none planned. If the measured rate makes the total
  more than twice this estimate, the run stops and the owner chooses
  between fewer samples, fewer seeds and a paid runtime (an owner
  decision under AGENTS.md).
- **Deadline:** 10 days from the first training step to the last match.

## 8. Pre-flight

Nothing here runs until every box is ticked. Most of it is not built.

- [ ] the owner has confirmed the proposed choices of sections 3, 4, 7
- [ ] LOT-002, REC-001 and REC-002 are registered (done 2026-12-29);
      their hashes are in `config.yaml`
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
- [ ] every assumption H-001 and H-002 rest on holds
      ([HYPOTHESES.md](../../docs/HYPOTHESES.md), D-041)
- [ ] each run is longer than an hour, so the efficiency gate has passed
      on the laptop and its output is in `results/`
      ([MONITORING_PLAN.md](../../docs/MONITORING_PLAN.md) section 4)
- [ ] a toy run has given a measured rate, and the cost of section 7 is
      redone from it

The training may run before chase and the suite exist; the matches may
not. Results on proxies alone conclude nothing here
([METHODOLOGY.md](../../docs/METHODOLOGY.md) section 6).

## 9. Known risks and systematics

- **Seed variance mistaken for an effect.** Carried by the interval of H1,
  whose unit is the training.
- **Learning rates may differ between the arms.** If the sweeps pick
  different ones, the comparison is of each recipe at its own best rate;
  the report says so.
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
  first run and the last; all record the same commit.
