# Assumptions and how each is checked

What hypotheses, estimates and instruments rest on, from the bottom up:
**base quantities** → **premises** → hypotheses. This file is the source
for each assumption's exact statement, its check, its criterion and its
verdict (D-041). [HYPOTHESES.md](HYPOTHESES.md) says which hypotheses rest
on it.

## Rules

1. **It can fail.** A statement carries a number or an exact equality.
   "Small enough" is not a statement.
2. **Criterion first.** Statement and criterion are committed before the
   check runs. A criterion written after seeing the data gives no verdict:
   the row stays `untested` and says so.
3. **The whole interval decides.** `holds` when the 95% interval lies
   entirely on the right side of the criterion, `fails` when entirely on the
   wrong side, otherwise `inconclusive`. Counts and equalities are exact.
4. **Independent evidence.** A tool does not vouch for itself: use a
   reference, a known answer or another method.
5. **A verdict has a scope** — the machine, model, data and version it was
   measured on — and lapses when they change.
6. **Changing a statement or criterion** after a verdict needs a new ID.
7. **A contradiction is raised, not absorbed.** When any result, of an
   experiment, a check or a run, disagrees with an assumption: set it to
   `fails`, add a row under [Conflicts](#conflicts) with everything that
   rests on it, and tell the owner in the same session. The number is not
   quietly replaced, and what rests on it is not used until the row is
   resolved.

| State | Meaning |
| --- | --- |
| `untested` | no valid check yet; whatever rests on it is blocked |
| `holds` / `fails` | verdict by rule 3, within the stated scope |
| `inconclusive` | checked, and the interval straddles the criterion |

Checks marked † are run by `scripts/check_assumptions.py <ID>`.

## Base quantities

What cannot be derived or broken down further here: hardware, prices, and
constants of the game and of our models. They are estimated or quoted until
measured. The value itself lives where the link points; this table says how
far to trust it. *Estimated* is our guess, *quoted* somebody else's figure,
*measured* our own.

**Hardware**

| ID | Statement | Check, and when it holds | State | Evidence and scope |
| --- | --- | --- | --- | --- |
| A-031 † | *Estimated.* The laptop's GPU (16 cores) reaches 4–7 TFLOP/s in float32 ([COMPUTE.md](COMPUTE.md) section 4) | matrix product of size 4,096, 30 repeats; interval of the median | `holds` | 5.47 (5.46–5.47, n = 30); run `20261230T042346840856-benchmark-65a3d79`, laptop on mains power |
| A-032 † | *Estimated.* The laptop's GPU moves 180–280 GB/s to and from memory ([COMPUTE.md](COMPUTE.md) section 4) | `c = a + b` on arrays of 1 GB, reads and writes counted, 30 repeats | `holds` | 226 (225–226, n = 30); same run as A-031 |
| A-033 † | *Estimated.* The laptop's CPU reaches 1–4 TFLOP/s in float32 ([COMPUTE.md](COMPUTE.md) section 4) | as A-031, on the CPU | `holds` | 2.97 (2.96–2.97, n = 30); same run as A-031 |
| A-002 † | *Estimated.* Training the control on the laptop runs at 0.1–0.4 TFLOP/s effective, the 0.2 of [COMPUTE.md](COMPUTE.md) section 7 within a factor of 2 | real data and step of EXP-001, batch 1,024, float32, GPU; interval over blocks of steps | `fails` | 1.59 (1.59–1.60, n = 20 blocks), 8 times the assumed rate and 29% of A-031; run `20261230T042358919724-benchmark-65a3d79`. A 75-second run: sustained load and the legal-move mask are not in it |
| A-036 | *Estimated.* A Colab T4 trains a model this small at 0.5–2 TFLOP/s effective ([COMPUTE.md](COMPUTE.md) section 7) | the measurement of A-002, on that runtime | `untested` | first Colab session |
| A-037 | *Measured, briefly.* A full training of the control on the laptop keeps at least 2,300 samples per second, legal-move mask included: three quarters of what the run of A-002 gave | the first full EXP-001 training; its slowest hour ≥ 2,300 | `untested` | the first of the six trainings will show it. One minute with the mask gives about 4,750 (2026-12-30, [OPTIMIZATION.md](OPTIMIZATION.md)) |

**Prices**

| ID | Statement | Check, and when it holds | State | Evidence and scope |
| --- | --- | --- | --- | --- |
| A-034 | *Quoted, official.* Colab's prices, units and 90-day expiry are as in [COMPUTE.md](COMPUTE.md) section 4 | read the pricing page again on the day of a purchase; exact equality | `untested` | read once, 2026-12-29 |
| A-035 | *Quoted.* A US dollar costs at most 5% more than the rate in [COMPUTE.md](COMPUTE.md) section 4 | the rate on the card statement | `untested` | read once, 2026-12-28 |
| A-004 | *Quoted, unofficial.* Colab burns at most the high rate of [COMPUTE.md](COMPUTE.md) section 4, and checkout adds at most 13% ([Q-007](OPEN_QUESTIONS.md)) | rate read in the interface every session; the first card charge | `untested` | needs a purchase |

**The game and our models**

| ID | Statement | Check, and when it holds | State | Evidence and scope |
| --- | --- | --- | --- | --- |
| A-001 | *Estimated.* `sigma_game` is at most 0.4 between models of about equal strength ([METHODOLOGY.md](METHODOLOGY.md) section 2) | 500 opening pairs between two seeds of the control; upper bootstrap bound of `sqrt(2) × sd(pair score)` ≤ 0.4 | `untested` | needs trained models |
| A-022 | *Estimated.* Elo varies between seeds of one configuration with a standard deviation of at most 5, so that an interval over games alone is honest | upper 95% bound of the standard deviation over seeds ≤ 5 | `untested` | three seeds cannot show this: their upper bound is about 4.4 times the estimate. Unless it is shown, an analysis must carry the variance between seeds, as EXP-001 now does |
| A-014 | *Estimated.* Games between our models last 100–400 plies on average | first match; interval by pairs | `untested` | engine games average 172 (LOT-001) and 194 (LOT-002) |

The tables below hold **premises**: claims that can be checked, and may
follow from base quantities. One that does names them.

## Measuring strength

| ID | Statement | Check, and when it holds | State | Evidence and scope |
| --- | --- | --- | --- | --- |
| A-015 | The 95% interval of `rating` holds the true difference in 93–97% of matches, also when an opening favours one side in both games of a pair | 2,000 simulated matches of 200 pairs with known strengths | `holds` | `tests/test_rating.py`, every test run; simulated games only |
| A-016 | The rules engine ends every game as the reference does, perpetual chase included ([D-020](DECISIONS.md)) | verdicts equal on 400 repetition-heavy random games and on composed chase positions | `fails` | chase is not implemented; 1 of 400 games differed (D-020, 2026-12-29) |
| A-017 | Deterministic players give at least 95% distinct games on the opening suite, and no suite position is in a lot | count distinct move lists in the first match; overlap by position key = 0 | `untested` | the suite does not exist |

## Data and labels

| ID | Statement | Check, and when it holds | State | Evidence and scope |
| --- | --- | --- | --- | --- |
| A-009 | Engine labelling gives more Elo per CPU-hour of generation than self-play ([Q-003](OPEN_QUESTIONS.md)) | one reference model, equal training FLOPs, equal generation cost; Elo interval above 0 | `untested` | cost per label is known (Q-003), yield is not |
| A-011 | Label noise is not what limits the control: the teacher at 10 times the nodes agrees with its own move at least 10 points more often than the control does | 1,000 validation positions of LOT-002, paired by position | `untested` | needs a trained control |
| A-013 | On positions from its own games the model's policy loss is at most 1.1 times that on validation ([Q-014](OPEN_QUESTIONS.md)) | the same teacher labels 5,000 of them, matched by game phase | `untested` | needs a trained control |
| A-018 † | At most 5% of validation positions of REC-001 also occur in its training split, as the model sees them | exact keys in the mover's view; interval by resampling games | `holds` | 2.2% (2.1–2.3%, n = 1,500 games); run `20261230T042523107949-benchmark-65a3d79` |
| A-019 † | At most 5% of training positions of REC-001 already have their mirror image in the training split | as A-018, leaving out positions that are their own image | `holds` | 1.6% (1.6–1.7%, n = 28,500 games); same run as A-018. The verdict covers the left-right mirror only. Exploratory, 2026-12-30, one-off script not kept, no run record, same split: the mirror multiplies distinct positions by 1.996, and about 85% of its overlap is at plies 0–3. `color-swap` on the board as stored: 1.4% (1.4–1.4%) of images already present, distinct positions × 1.998; in the mover's view, which the control reads (D-030), the image is the same input, so it adds nothing |
| A-021 | Rules are symmetric left to right and between colours: the image of a legal game is legal and has the matching result | image games replayed under the rules engine | `holds` | `tests/test_augment.py`, every test run; perpetual chase not covered |
| A-023 † | In at least 25% of LOT-002 positions the two best candidates are within 20 centipawns | all positions with two scores that are not mates; interval by resampling games | `holds` | 75% (75–76%, n = 30,000 games), median gap 4 centipawns; run `20261230T042523107958-benchmark-65a3d79`. The teacher's scores at 20,000 nodes, themselves noisy |
| A-024 | The teacher's score predicts a position's worth better than the game's result does | 1,000 positions of LOT-002 searched with 50 times the nodes; paired difference in Brier score excludes 0 | `untested` | runnable now with Pikafish, about 1 CPU-hour (estimate) |
| A-026 | Repetition or the move limit decides at least 10% of games between our models | termination reasons of the first match; interval by pairs | `untested` | in LOT-002, 14% end by repetition and 23% at the move limit, but those are engine games and were seen before the criterion was written |

## Models and training

| ID | Statement | Check, and when it holds | State | Evidence and scope |
| --- | --- | --- | --- | --- |
| A-010 | Validation policy loss ranks models as Elo does ([METHODOLOGY.md](METHODOLOGY.md) section 6) | at least 8 models or checkpoints; lower bound of Spearman's correlation ≥ 0.8 | `untested` | needs trained models |
| A-020 | The learning rate that is best for the plain arm of EXP-001 is best for the mirrored arm | the same three-value sweep on both arms picks the same value | `holds` | both picked 3e-3, also with 1e-2 added; 3,000 steps, one seed; [EXP-001 plan](../experiments/EXP-001-baseline-pair/plan.md) section 3, 2026-12-30 |
| A-025 | A block change published for chess helps here in the same direction | the published change with the largest claim, first; Elo interval above 0 | `untested` | |
| A-027 | A decoder trained on moves knows the board: a linear probe reads at least 99% of points correctly at ply 100 | probe on held-out games | `untested` | if it holds, the argument of H-011 loses force |
| A-028 | An incremental NNUE evaluation costs at most 1/50 of the control's, in ms on the laptop | interleaved timing, one CPU thread each | `untested` | needs the NNUE family |
| A-029 | With search, a value output replaced by a constant costs at least 50 Elo | same network, same evaluations per move | `untested` | needs a search |
| A-039 | Working out, for both sides, which points each piece type can move to takes at most 5% of the time of a move of the control's policy player | as A-007: the planes against the whole move, laptop CPU; interval over positions | `untested` | needs the code for the planes. A-007 measured legal moves, push and game end together at 0.29% |
| A-040 | After its second block the control does not yet hold where pieces can move: a linear probe reads "a piece of the mover can move to this point" correctly on at most 95% of points | probe on 5,000 validation positions of REC-001, labels from the rules engine; interval by resampling positions | `untested` | needs a trained control. If it fails, the argument of H-014 loses force |
| A-041 | A bias added to the attention logits from a table costs at most 2% of the time of an evaluation and of a training step | the control with and without the table, interleaved, laptop GPU, by the procedure of [OPTIMIZATION.md](OPTIMIZATION.md) | `untested` | needs the arm. Whether the kernels of D-044 can take a bias is `UNVERIFIED` |
| A-042 | An output used only in training leaves play as it was and training nearly so: FLOPs per evaluation equal to the control's, and at most 3% fewer samples per second in training | the FLOP counter on both versions, exact equality; training steps interleaved, laptop GPU | `untested` | needs the arm |
| A-043 | A bias generated from the position, at the smallest sizes Chessformer reports (8 numbers per token, vectors of 32), adds at most 10% to the control's FLOPs per evaluation and at most 15% to its time | the FLOP counter on both versions; evaluations interleaved, laptop GPU | `untested` | needs the arm. On paper, by the rules of [COMPUTE.md](COMPUTE.md) section 7: about 14 M FLOPs over 6 layers, 8% of the control's 174 M, and 0.26 M parameters for the shared projection to 90 × 90, 31% more than the control has |
| A-044 | The control's final policy loss on validation varies between seeds with a standard deviation of at most 0.01 nats | the six trainings of EXP-001, variance pooled over the two arms (4 degrees of freedom); upper 95% bound ≤ 0.01, so the estimate must be 0.0042 or less | `untested` | written before the first of the six was finished |
| A-045 | The learning-rate sweep repeats: with another seed it picks the same rate | plain arm at 1e-3, 3e-3 and 1e-2, 3,000 steps, seed 9; 3e-3 has the lowest policy loss on validation again | `untested` | about 36 minutes of the laptop. One seed so far; the two arms, which share it, agree on the order of all four rates |
| A-046 | Eight heads of depth 16 in place of four of depth 32 leave FLOPs per evaluation equal and take at most 10% fewer samples per second in training | the FLOP counter, exact equality; training steps interleaved, laptop GPU with the kernels of D-044, by the procedure of [OPTIMIZATION.md](OPTIMIZATION.md); lower bound of the ratio ≥ 0.90 | `untested` | runnable now, once the GPU is free. The softmax tables double and are not counted as FLOPs |
| A-047 | The control has no heads to spare: of its 24, at most 4 can be silenced, one at a time, for less than 0.01 nats of policy loss | the output of one head set to zero, 5,000 validation positions of REC-001, paired; a head is spare if the upper bound of the rise, resampling games, is below 0.01 | `untested` | needs a trained control. Redundant heads hide each other, so a head that looks spare may not be. If it fails, the argument of H-019 loses force |
| A-048 | Depth 16 is enough for the geometry: a softmax over a 90 × 90 table of rank 16 reproduces the points a piece reaches on an empty board, for each of the six ways of moving (chariot and cannon alike), to a mean divergence of at most 0.1 nats | the table fitted by gradient descent to the uniform distribution over the points reached, from the rules engine; mean over points with at least one; best of 5 starts, all six ≤ 0.1 | `untested` | runnable now on the CPU. It shows what a head can hold, not what training finds |
| A-049 | Mixing eight heads before and after the softmax, paid for with a feed-forward layer of 211, leaves FLOPs per evaluation equal and takes at most 25% fewer samples per second than eight heads without mixing, both with PyTorch's attention | the FLOP counter, exact equality; training steps interleaved, laptop GPU; lower bound of the ratio ≥ 0.75 | `untested` | needs the arm. On paper equal: 2,073,600 FLOPs per layer for the mixing, as much as 45 feed-forward units. The comparison leaves out what losing our kernels costs |
| A-050 | GEGLU with 170 gated units costs what the control's 256 plain ones do: FLOPs per evaluation within 0.5%, at most 5% fewer samples per second | the FLOP counter; training steps interleaved, laptop GPU; lower bound of the ratio ≥ 0.95 | `untested` | needs the arm. On paper 174,137,088 FLOPs, 0.16% below the control |
| A-051 | The feed-forward layers do work: silencing any one of the control's six raises its policy loss by at least 0.02 nats | its output set to zero, 5,000 validation positions of REC-001, paired; lower bound of the rise, resampling games, ≥ 0.02 for all six | `untested` | needs a trained control. If it fails, the argument of H-021 loses force |
| A-052 | ReLU in place of GELU trains at least 3% more samples per second, the threshold of D-043 | training steps interleaved, laptop GPU with the kernels of D-044; lower bound of the ratio ≥ 1.03 | `untested` | runnable now, once the GPU is free. GELU takes 13 of 235 ms ([OPTIMIZATION.md](OPTIMIZATION.md) section 7), so 5.9% is the most it could give. If it fails, H-022 is not worth its hours |
| A-030 | The training code can fit: loss on 256 fixed positions falls below 0.05 nats for the policy | the overfit test of INV-9 | `holds` | `tests/test_train.py`, slow test, plain and fast layers, 2026-12-30; one batch of 256, seed 0 |

## Compute

| ID | Statement | Check, and when it holds | State | Evidence and scope |
| --- | --- | --- | --- | --- |
| A-003 † | From A-002: one EXP-001 training takes at most 35 hours, twice its plan's estimate | the same measurement: at least 195 samples per second | `holds` | 3,046 samples per second (3,036–3,058), so about 2.2 hours; same run and limits as A-002 |
| A-005 | `ncu` returns hardware counters on a Colab GPU ([MONITORING_PLAN.md](MONITORING_PLAN.md) step M9) | a non-empty report for one kernel | `untested` | first Colab session |
| A-006 | The rules engine builds on Colab ([D-019](DECISIONS.md)) | `tests/test_rules.py` passes there | `untested` | first Colab session |
| A-007 † | The rules engine takes at least 10% of the time of a move ([D-021](DECISIONS.md)) | legal moves, push and game end against the whole move of the control's policy player, laptop CPU; interval over positions | `fails` | 0.29% (0.29–0.29%, n = 1,948 moves) of 1.77 ms; run `20261230T042351725757-benchmark-65a3d79`. Policy play without search only: a search, or NNUE, needs its own check |
| A-038 | With a search, the rules engine takes at least 10% of the time of a move | the measurement of A-007, once per search and family | `untested` | needs a search; decides whether D-021 resumes |

## Rules engine

| ID | Statement | Check, and when it holds | State | Evidence and scope |
| --- | --- | --- | --- | --- |
| A-008 | The reference's chase rules are those of one published federation text ([D-020](DECISIONS.md)) | composed cases of that text, all ruled alike | `untested` | blocks nothing: our rule is defined as the reference's |
| A-012 † | Perft 5 from the start position is 133,312,995 ([GLOSSARY.md](GLOSSARY.md)) | counted with the reference's move generator alone; exact equality | `holds` | equal, by the generator of `pyffish` at every node, repeated positions counted by multiplicity; run `20261230T042523108017-benchmark-65a3d79`, 13 minutes on 8 processes |

## Conflicts

Every assumption that `fails` has a row here. Rows are never deleted.

| Date | Assumption | Contradicted by | What rests on it | Resolution |
| --- | --- | --- | --- | --- |
| 2026-12-29 | A-016 | 1 of 400 repetition-heavy games ruled differently (D-020) | every comparison by games: H-001 to H-003 and H-005 to H-013 | open: implement perpetual chase |
| 2026-12-30 | A-002 | 1.59 TFLOP/s measured against 0.2 assumed | the laptop times in [COMPUTE.md](COMPUTE.md) section 7; the cost of EXP-001: about 14 hours of training by the measured rate, not 110; the number of runs weighed in D-032 | resolved 2026-12-30, owner: EXP-001 uses the measured rate, with 3 seeds (D-043); the rate is checked again as A-037 |
| 2026-12-30 | A-007 | 0.29% of a move measured against 10% assumed | the consistency argument of [D-021](DECISIONS.md), whose revisit clause this meets for play without search | resolved 2026-12-30, owner: optimisation paused (D-042); with a search it is checked again as A-038 |
