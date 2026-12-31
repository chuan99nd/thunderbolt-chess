# EXP-002 — Four arms on the control: rule-derived inputs, attention biases, a reply output

- **Kind:** confirmatory
- **Author / date:** agent, at the owner's request · 2026-12-30
- **Plan committed at:** `879ce2e`
- **Status of this plan:** **proposed.** The owner asked for the plan and
  for the arms to be built and checked against it. Nothing is trained until
  the owner has confirmed the choices marked *owner* in section 8.

Every number that is not a count is an estimate on paper, right within a
factor of 2 at best ([COMPUTE.md](../../docs/COMPUTE.md) section 7), and
`UNVERIFIED` until measured. The parameter and FLOP counts of section 3 are
counts: they were worked out by hand before any code of the arms existed,
and the code is accepted only if the counter returns exactly these numbers.

## 1. Question and decision

Does each of four changes to the control make it stronger at equal compute?
Each is argued from results on other games, mostly chess
([MODEL_DESIGN.md](../../docs/MODEL_DESIGN.md) section 3). Whether a chess
result carries over to xiangqi, at a model 4 to 200 times smaller, is what
this experiment measures (A-025): no arm is taken on the strength of its
source.

The decision: which of the four enters the next baseline. For INV-1, three
of the arms add nothing or almost nothing to the FLOPs of a move, and the
fourth is built to cost the same, so any strength gained is Elo per unit of
compute.

## 2. Hypotheses

Each at equal budget (section 3), policy play without search, against the
control trained on the same data with the same seed.

- **H-014.** The control with input planes worked out by the rules is at
  least 20 Elo stronger than the control.
- **H-015.** The control with a learned table of attention biases is at
  least 20 Elo stronger than the control.
- **H-016.** The control with a second policy output, trained on the
  opponent's reply and not computed in play, is at least 20 Elo stronger
  than the control.
- **H-017.** A bias generated from the position, on top of the table, is at
  least 20 Elo stronger than the table alone at equal FLOPs.

20 Elo is the smallest effect that matters, as in EXP-001. The agent's
predictions are in section 5.

## 3. Design

### The arms

One factor each. An arm that changes the network is a model version with
its own frozen code (D-037).

| Arm | Version | Base | The one change |
| --- | --- | --- | --- |
| control | `board-transformer/1.0.0` | — | none: the three `plain` trainings of EXP-001 |
| `planes` | `board-transformer/2.0.0` | 1.0.0 | 14 input planes per point |
| `bias-table` | `board-transformer/1.1.0` | 1.0.0 | a learned bias per layer, head and pair of points |
| `bias-generated` | `board-transformer/1.2.0` | 1.1.0 | a generated bias added to the table; feed-forward 206 to pay for it |
| `reply` | `board-transformer/1.3.0` | 1.0.0 | a second policy output, in training only |

### Specification of each version

Written before the code. Everything not named is the control's
([its README](../../models/board-transformer/1.0.0/README.md)): 90 tokens,
6 pre-LN layers of width 128, 4 heads, feed-forward 256, GELU, a final
layer norm, the from–to policy and the pooled value.

**Two rules for all four.** (1) *The new part starts at zero.* The weights
that carry the new signal into the network are initialized to zero, so at
step 0 the version computes exactly what its base computes. (2) *The seed
gives the base's weights.* Built with seed *s*, every weight the version
shares with its base equals the base's weight at seed *s*. Together they
make run *s* of an arm and run *s* of the control start from the same
function and read the same positions, so a pair differs by the change
alone. Rule 2 cannot hold where a shape changes (the feed-forward layers
of 1.2.0); it holds for every other shared weight.

**`board-transformer/2.0.0` — planes (H-014).**

- `encode` returns `n × 90 × 15`, `uint8`: channel 0 is the control's piece
  code, channels 1 to 14 are planes of 0 and 1, all in the mover's view.
- Plane `1 + (t − 1)`, for piece type `t` = 1 to 7 in the control's
  numbering: the point is one that a piece of the mover of type `t` can
  move to by a legal move of the position. Plane `8 + (t − 1)`: the same
  for the opponent, with the legal moves the opponent would have if it were
  its turn on the same board.
- Both come from `thunderbolt.rules.legal_moves`, the one move generator;
  no second one is written. If it does not accept a board with the turn
  changed, the arm stops there and the owner is asked.

  *Revised 2026-12-30, before any code of this version.* It does not: the
  generator refuses a board on which the side that is not to move stands in
  check, which is every position with the mover in check once the turn is
  changed (663 of 8,192 validation positions, 8.1%). The owner chose to
  give the generator an option that accepts such a board; without the
  option it refuses as before. The option gets its own known-answer tests
  (INV-5). The counts of this version do not change.

  *Corrected the same day, still before any code.* The first wording said
  the general's point is always 1 in the plane of the piece that gives
  check. That is wrong where the checking piece is pinned: taking the
  general would uncover its own, so the move is not legal, and the
  generator and the reference engine both leave it out (9 of 3,253
  positions with a check, 0.28%). The planes stay what the first line says:
  legal moves, nothing else. The general's point is 1 in the plane of each
  checking piece that may legally take it. The agent's sentence was the
  error, not the rules.
- The network adds one term to the token embedding: a linear layer from the
  14 planes to width 128, without a bias, initialized to zero.
- A position and its colour-swapped image still give the same input
  (D-030).

**`board-transformer/1.1.0` — bias table (H-015).**

- Each attention layer has a parameter of shape `4 × 90 × 90` (head, query
  point, key point), initialized to zero and added to the attention logits
  before the softmax. Six layers, six tables, nothing shared.
- The table is by pair of points, not by offset between them. The palace
  and the river make a move depend on where a piece stands, not only on how
  far it goes, and a table by offset cannot say that. This is the form the
  Lc0 blog reports; Chessformer's "relative bias" is the form by offset,
  which this experiment does not test.
- The position embedding of the control stays.

**`board-transformer/1.2.0` — generated bias (H-017).** All of 1.1.0, and
in each attention layer a generator that reads the layer's normalized
input `x` (`n × 90 × 128`):

1. `compress`: linear 128 → 8 on each token;
2. flatten to 720; `mix`: linear 720 → 32, GELU, layer norm of 32;
3. `heads`: linear 32 → 128, GELU, layer norm of 128, reshaped to 4 × 32;
4. `templates`: linear 32 → 8,100, applied to each head's vector and
   reshaped to `4 × 90 × 90`. **One `templates` layer is shared by all six
   layers**; its weight and bias are initialized to zero.

The attention logits get the table plus the generated bias. Steps 1 to 3
are per layer. The sizes are those of Chessformer's smallest models
(`d1` = 8, `d2` = `d3` = 32). The feed-forward width is 206 in place of
256: the generator costs 2,312,192 FLOPs per layer and 50 feed-forward
units cost 2,304,000, so the version costs what its base does (INV-4).

**`board-transformer/1.3.0` — reply output (H-016).**

- A second head of the policy's form but narrower: `origin` and `target`
  are linear 128 → 32, the logits their dot products divided by `sqrt(32)`,
  a table of 90 × 90 in the mover's view of the position.
- `forward(tokens)` returns `(policy, value)` as the interface says and
  does not compute the reply head. With `auxiliary=True` it also returns
  the reply logits. Play never asks for them.
- **Training target:** the move played next in the game, by the opponent,
  written in the same view as the move played. Cross-entropy over all 8,100
  entries, without a legal-move mask; a position whose move ended the game
  has no reply and adds nothing. The loss is `policy + value + 0.15 ×
  reply`, each a mean over the batch; 0.15 is KataGo's weight.
- The weight is a training setting (`reply_weight`, 0 for every other
  arm), not part of the version.

### What each must count to

Worked out by hand from the control's measured card (841,987 parameters,
174,413,568 FLOPs) and the counter's convention: 2 FLOPs per multiply-add,
matrix products only.

| Version | Parameters | FLOPs per evaluation | Against the control |
| --- | --- | --- | --- |
| 1.0.0 | 841,987 | 174,413,568 | — |
| 2.0.0 | 843,779 | 174,736,128 | +1,792; +0.18% |
| 1.1.0 | 1,036,387 | 174,413,568 | +194,400; equal |
| 1.2.0 | 1,398,475 | 174,462,720 | +556,488; +0.03% |
| 1.3.0 | 850,243 | 174,413,568 in play; 176,406,528 with the reply head | +8,256; equal in play, +1.14% in training |

Where the numbers come from:

- 2.0.0: `14 × 128` = 1,792 weights; `2 × 14 × 128 × 90` = 322,560 FLOPs.
- 1.1.0: `6 × 4 × 90 × 90` = 194,400 numbers; an addition is not counted.
- 1.2.0: per layer, `compress` 1,032, `mix` 23,072 and its norm 64, `heads`
  4,224 and its norm 256: 28,648, times 6 = 171,888; `templates`
  `32 × 8,100 + 8,100` = 267,300, once; feed-forward at 206 is 53,070 per
  layer against 65,920, so −77,100. FLOPs per layer: 184,320 + 46,080 +
  8,192 + 2,073,600 = 2,312,192, less `2 × 2 × 128 × 50 × 90` = 2,304,000.
- 1.3.0: `2 × (128 × 32 + 32)` = 8,256; `2 × 2 × 128 × 32 × 90` + `2 × 90 ×
  90 × 32` = 1,992,960 FLOPs.

### Budget

- **Row of [COMPUTE.md](../../docs/COMPUTE.md) section 2:** "a better
  model design" for `planes`, `bias-table` and `bias-generated`; "a better
  training recipe" for `reply`, whose network in play is the control's.
- **Equal means within 0.5%** of FLOPs per evaluation and of training
  FLOPs (*owner*). All four are inside it for inference. `reply` trains
  1.14% more FLOPs per sample, so it trains **23,729 steps** in place of
  24,000: `176,406,528 × 23,729` against `174,413,568 × 24,000`, equal to 6
  parts in a million.
- **What is not equal, declared:** parameters (up to +66%, 1.2.0), which
  cost memory and not FLOPs; for `planes`, prior knowledge (features made
  by the rules) and CPU time per move outside the network (A-039).
- **Training config:** that of EXP-001 section 3, unchanged, for every
  arm: AdamW, warmup of 1,000 steps then cosine, batch 1,024, clip 1.0,
  float32. Only `reply` differs, in its steps and its `reply_weight`.
- **Execution:** `planes` and `reply` keep the control's attention layer
  and train with our kernels (D-044). The kernels do not take a bias, so
  `bias-table` and `bias-generated` train with PyTorch's attention. That
  changes speed, not the result
  ([OPTIMIZATION.md](../../docs/OPTIMIZATION.md)).
- **Tuning:** the peak learning rate of each arm is chosen as in EXP-001:
  1e-3, 3e-3 and 1e-2, 3,000 steps, seed 0, by policy loss on validation;
  the range is extended once if the winner is at an edge. Q-016 asks
  whether such a sweep can be trusted; if H-018 fails, the sweep is
  redone as its plan says before any training here.
- **Data:** `REC-001@764ebd6b8e5a` (LOT-002, plain), the control's. If
  EXP-001 ends with mirroring as the baseline, this plan is revised before
  its first training, not after.
- **Seeds:** 1 to 3 per arm (*owner*), as the control. Seed 0 tunes.
- **Curves and checkpoints:** as EXP-001: scored every 500 steps on 50,000
  positions of validation and of training, snapshots at 1/16 to 1 of the
  run. `reply` also logs its reply loss.
- **Twelve models:** four versions by three seeds, slugs `plain-s1` to
  `plain-s3` under each version ([models/README.md](../../models/README.md)).

| Budget card, per run (estimated) | `planes` | `bias-table` | `bias-generated` | `reply` |
| --- | --- | --- | --- | --- |
| samples seen | 24.6 M | 24.6 M | 24.6 M | 24.3 M |
| training FLOPs | 1.29e16 | 1.29e16 | 1.29e16 | 1.29e16 |
| samples per second, laptop | 4,500 | 3,000 | 2,700 | 4,600 |
| hours per run | 1.5 | 2.3 | 2.5 | 1.5 |

The rates are guesses from two measurements of the control: 4,750 samples
per second with the kernels, 3,046 without (A-003).

## 4. Primary metric and analysis

- **Primary metric:** the Elo difference between final checkpoints, each
  playing the legal move its policy rates highest, in colour-swapped pairs
  from the frozen opening suite, 500 pairs per pairing.
- **Pairings:** arm *s* against control *s* for the four arms (12
  pairings); `bias-generated` *s* against `bias-table` *s* (3), which is
  the comparison of H-017. Each of the 12 new models against the random
  mover, 100 pairs. About 17,400 games.
- **Analysis:** as H1 of EXP-001. Each comparison has 3 Elo differences,
  one per seed; the result is their mean with a 95% Student interval on 2
  degrees of freedom. The training is the unit.
- **Five comparisons are read**, each at 95%. One false finding among them
  has a chance of up to 23% if none is real. A gain found here is measured
  again on fresh seeds before anything is built on it (winner's curse,
  [METHODOLOGY.md](../../docs/METHODOLOGY.md) section 5).
- **What 3 seeds can show:** by `power.py` of EXP-001, a true gain of 20
  Elo is seen in 40% of cases if seeds differ by 5 Elo and in 23% if by 10.
  Most comparisons will end undecided unless an effect is near 50 Elo or
  more. The estimate of `tau` from EXP-001 says how many seeds an
  extension needs.
- **Before Elo can be measured** (perpetual chase and the opening suite are
  missing): the trainings may run. Their curves are reported as
  **exploratory** and decide nothing (*owner*, as the answer proposed to
  Q-013): validation policy loss and top-1 accuracy, each with its interval
  over games, beside the control's spread between seeds (A-044). No arm is
  dropped, kept or extended on them.
- **Secondary:** value loss and error; the gap between training subset and
  validation, where the larger versions may show a lack of data; samples
  per second; for `planes`, CPU-ms per move of `encode`; for `reply`, its
  reply loss; for the bias arms, attention entropy per head on a fixed
  probe batch.

## 5. Baseline and predictions (INV-12)

- **Baseline:** the three `plain` trainings of EXP-001 (seeds 1 to 3),
  running since 2026-12-30 at commit `8356aad`.
- **Reasoning:** in [HYPOTHESES.md](../../docs/HYPOTHESES.md), H-014 to
  H-017, with what speaks against each.

By the agent, before any code of the arms: `UNVERIFIED`.

| Metric | Role | Predicted | Smallest effect that matters / margin |
| --- | --- | --- | --- |
| Elo, `planes` − control | primary, H-014 | +25, anywhere in 0 to +60 | 20; equivalence ±20 |
| Elo, `bias-table` − control | primary, H-015 | +20, anywhere in −5 to +50 | 20; ±20 |
| Elo, `reply` − control | primary, H-016 | +5, anywhere in −15 to +25 | 20; ±20 |
| Elo, `bias-generated` − `bias-table` | primary, H-017 | +10, anywhere in −20 to +40 | 20; ±20 |
| validation policy loss, arm − control, at the end | exploratory | `planes` −0.04, `bias-table` −0.03, `bias-generated` −0.04, `reply` 0.00 nats | — |
| validation minus training-subset policy loss, `bias-generated` | secondary | under 0.08 nats, more than the control's | — |
| score of every model against the random mover | guardrail | above 0.95 | must be above 0.90 |
| fouls in all matches | guardrail | 0 | must be 0 |
| parameters and FLOPs of each version | guardrail | the table of section 3 | must be equal, to the last digit |
| step 0: each version against its base, same seed | guardrail | equal outputs | equal to rounding (1.2.0: with its base's feed-forward width) |
| CPU-ms per move of `encode`, `planes` | guardrail, A-039 | under 0.05 ms | at most 5% of a move |
| samples per second against the guesses of section 3 | guardrail | within a factor of 1.5 | a run more than twice as slow stops |

The agent expects H-014 and H-015 undecided with a positive mean, H-016
refuted or undecided, H-017 undecided: three seeds are too few for effects
of this size.

## 6. Decision rule

Written before any data exists.

- **A guardrail fails** → that arm is invalid until the fault is found. A
  count that differs from section 3 means the code is not what was planned:
  it is corrected, or the plan is revised and committed, before training.
- **For each comparison,** with `[lo, hi]` its interval, the first line
  that applies:
  1. `lo > 0`: the change helps. It is confirmed on three fresh seeds; if
     it holds, it enters the next baseline.
  2. `hi < 0`: it hurts. It is dropped, and the surprise is explained.
  3. the interval lies inside ±20: equivalent. It is dropped: it is the
     more complicated network.
  4. otherwise inconclusive: no claim. The owner may add seeds 4 to 8 to
     that arm and the control, once, as section 4 of EXP-001 says.
- **Verdict on each hypothesis** (at least 20 Elo): supported if
  `lo ≥ 20`, refuted if `hi < 20`, otherwise undecided. None before the
  assumptions it rests on hold (D-041).
- **`bias-generated` is read only if `bias-table` is not dropped by line
  2:** it is built on it.
- The arms are not combined here. Two that help are combined in a later
  experiment: H-014 and H-017 may give the model the same knowledge twice.

## 7. Cost

- **Laptop time:** per arm 3 runs and a sweep of 3/8 run, 3.375
  run-lengths: 5.1 + 7.8 + 8.4 + 5.1 ≈ **26 hours** of training, about 28
  with scoring. Three to four nights. The matches add about 2 hours on one
  core.
- **Order:** after the six trainings of EXP-001 and the look queued for
  Q-016. (They were stopped by the owner on 2026-12-30 at 18:15, one of
  six at step 11,000; the order stands.)
- **Paid compute:** none. If measured rates make the total more than twice
  this estimate, the run stops and the owner chooses.
- **Deadline:** 14 days from the first training step to the last match.

## 8. Pre-flight

Nothing is trained until every box is ticked.

- [ ] *owner:* the choices of section 3 marked so (equal within 0.5%; 3
      seeds), the table by pair of points, feed-forward 206 in 1.2.0, a
      reply head of width 32 with weight 0.15, and the control taken from
      EXP-001
- [ ] *owner:* trainings run before Elo can be measured and are read as
      exploratory until then (section 4; settles this part of Q-013)
- [x] each version exists with `model.py`, `metadata.yaml`, `README.md`
      and its own test against the specification of section 3, written
      from this plan and not from the code (2026-12-30; the tests were
      read against this plan by the agent that wrote it)
- [x] the counter gives exactly the parameters and FLOPs of section 3
      (2026-12-30, `compute.version_card` on each version, and with
      `auxiliary=True` on 1.3.0: the five rows of the table, to the digit)
- [x] each version equals its base at step 0 with the same seed
      (2026-12-30, seeds 1 to 3, in each version's test; 1.2.0 with its
      base's feed-forward width, as section 5 says)
- [x] the training loop with `reply_weight` 0 computes what it computed
      before: the control's first steps on the CPU give the same losses and
      the same weights as at commit `af393f7` (2026-12-30: three steps,
      batch 64, REC-001 seed 1; the same ten digits of each loss and the
      same hash of the weights, `416fe5c5dd18`)
- [ ] every version overfits 256 positions (INV-9), and a 200-step run of
      each arm goes through training, scoring and a save on the laptop.
      *Part done, 2026-12-30:* 1.1.0 by a slow test. 1.2.0 and 2.0.0 by one
      run each outside the tests (under 0.05 nats after 600 steps; 617 s
      and 431 s on a loaded CPU, too long for a test as written). 1.3.0:
      its slow test fails by a fault of the test, which draws new replies
      each time the batch comes round; with the replies held fixed, outside
      the tests, policy 0.0001 and reply 0.0006 nats at step 600. The test
      waits for the owner's word (INV-14). No 200-step run yet
- [ ] `config.yaml` holds the hashes of the recipe and of each version's
      code, and the tuned rates
- [ ] the six trainings of EXP-001 are completed and the question of Q-016
      is settled or set aside by the owner
- [ ] each run is longer than an hour: the efficiency gate of
      [MONITORING_PLAN.md](../../docs/MONITORING_PLAN.md) section 4 has
      passed for one arm with the kernels and one without
- [ ] before any match: perpetual chase, the frozen opening suite, and the
      assumptions of H-014 to H-017

## 9. Known risks and systematics

- **The sources are not xiangqi.** Three of the four arms are argued from
  chess or Go, at 4 to 200 times our size and with far more data. The
  experiment is the test of that; a failure here says nothing about chess.
- **Seed variance mistaken for an effect.** Carried by the interval, whose
  unit is the training; but three seeds leave it wide.
- **The control was trained at another commit.** `8356aad`, before the
  training loop learned the reply loss. The pre-flight shows the loop
  computes the same for the control; the matches are played by one commit.
- **More parameters, less data per parameter.** 1.2.0 has 66% more
  parameters than the control on the same 5.8 M positions. A gap between
  training and validation larger than the control's is reported and may
  be the whole story of that arm.
- **A learning rate that suits the control may not suit an arm.** Each arm
  is tuned; the report says which rate each took.
- **`planes` reads the rules twice more per position.** A fault in the
  planes would be learned around, not seen. Its test checks them against
  moves played one at a time on positions with a check, a blocked horse
  and a cannon behind a screen.
- **The reply target is a teacher's move, not a search distribution** as
  in KataGo, and the softmax has no mask: the head also has to learn which
  moves exist.
- **Deterministic players, a narrow suite, leaked openings, rules labels,
  thermal load:** as EXP-001 section 9.
