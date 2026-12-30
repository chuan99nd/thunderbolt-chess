# Hypotheses: table of contents

Every hypothesis of the project, the assumptions it is argued from, and
what tests it. The assumptions, how each is checked and whether it holds
are in [ASSUMPTIONS.md](ASSUMPTIONS.md) (D-041).

This file is the source for two things only: the **argument** that leads
from assumptions to a hypothesis, and the links. Everything else has a home
elsewhere, and if a row disagrees with it, the row is wrong (D-040):

| What | Source of truth |
| --- | --- |
| what was expected when a choice was made, with its numbers | the `D-nnn` entry |
| the hypothesis under test, its sample size and decision rule | the experiment's `plan.md` |
| the measurements; the verdict | the experiment's raw results; its `report.md` |
| whether an assumption holds, and the evidence | [ASSUMPTIONS.md](ASSUMPTIONS.md) |

**The gate.** No verdict is given on a hypothesis while an assumption it
rests on is `untested`, `inconclusive` or `fails`. If one fails later, every
hypothesis resting on it is argued again before its result is used.

**Adding a row.** In the same commit as the prediction. Name the
assumptions first; one that is missing is added to ASSUMPTIONS.md with its
check. IDs are never reused and rows are never deleted.

## Contents

**ELO** stands for what every comparison by games rests on: A-001, A-015,
A-016, A-017 and A-022. `—` in the last column means no test is planned.

| ID | About | Source | Rests on | Tested by |
| --- | --- | --- | --- | --- |
| H-001 | Mirroring training samples left to right | [EXP-001 plan](../experiments/EXP-001-baseline-pair/plan.md), section 2 | A-001, A-015, A-016, A-017, A-018, A-019, A-021 | EXP-001 |
| H-002 | Spread between seeds of the control | [EXP-001 plan](../experiments/EXP-001-baseline-pair/plan.md), section 2 | A-001, A-015, A-016, A-017 | EXP-001 |
| H-003 | The control's size is enough to learn the game | [D-032](DECISIONS.md) | A-016, A-017, A-030 | EXP-001 |
| H-004 | The control is short of capacity, not of data | [EXP-001 plan](../experiments/EXP-001-baseline-pair/plan.md), section 5 | A-011, A-018, A-030 | EXP-001 |
| H-005 | Value trained on the teacher's score against the game's result | [D-031](DECISIONS.md) | ELO, A-024 | — |
| H-006 | Policy trained on the teacher's candidates against the move played | [D-035](DECISIONS.md) | ELO, A-010, A-023 | — |
| H-007 | Position encoding against other changes to the block | [D-034](DECISIONS.md) | ELO, A-025 | — |
| H-008 | The control against the Lc0 recipe | [D-034](DECISIONS.md) | ELO, A-025 | — |
| H-009 | What leaving out past positions and counters costs | [D-036](DECISIONS.md) | ELO, A-026 | — |
| H-010 | Colour symmetry built in against learned | [D-030](DECISIONS.md) | ELO, A-021 | — |
| H-011 | Move-sequence decoder against board transformer | [D-022](DECISIONS.md) | ELO, A-027 | — |
| H-012 | NNUE with alpha-beta against the transformers | [D-022](DECISIONS.md) | ELO, A-028 | — |
| H-013 | Gains measured without search carry over to play with search | [Q-015](OPEN_QUESTIONS.md) | ELO, A-029 | — |
| H-014 | Input planes worked out by the rules, where each piece type can move for both sides, against the pieces alone | [EXP-002 plan](../experiments/EXP-002-input-and-attention-arms/plan.md), section 2 | ELO, A-039, A-040 | EXP-002 |
| H-015 | A learned bias on attention for each pair of points against the absolute position embedding alone | [EXP-002 plan](../experiments/EXP-002-input-and-attention-arms/plan.md), section 2 | ELO, A-025, A-041 | EXP-002 |
| H-016 | A second policy output trained on the opponent's reply and dropped in play against none | [EXP-002 plan](../experiments/EXP-002-input-and-attention-arms/plan.md), section 2 | ELO, A-042 | EXP-002 |
| H-017 | An attention bias generated from the position against a learned table that is the same in every position | [EXP-002 plan](../experiments/EXP-002-input-and-attention-arms/plan.md), section 2 | ELO, A-025, A-043 | EXP-002 |
| H-018 | The learning rate picked by a short sweep, in a full training | [Q-016](OPEN_QUESTIONS.md) | A-018, A-044, A-045 | — |
| H-019 | Eight attention heads of depth 16 against four of depth 32, same width | [Q-017](OPEN_QUESTIONS.md) | ELO, A-046, A-047, A-048 | — |
| H-020 | Heads that exchange their attention patterns against heads that do not | [Q-017](OPEN_QUESTIONS.md) | ELO, A-049 | — |
| H-021 | A gated feed-forward layer (GEGLU) against the plain one with GELU | [Q-017](OPEN_QUESTIONS.md) | ELO, A-050, A-051 | — |
| H-022 | ReLU in place of GELU: as strong, and faster to train | [Q-017](OPEN_QUESTIONS.md) | ELO, A-052 | — |

## Arguments

From the assumptions to the hypothesis, and what is left if one is wrong.

- **H-001.** The rules are the same in the mirror (A-021), so a mirrored
  sample is correctly labelled; its image is rarely in the lot already
  (A-019), so it is new data at no training FLOPs. New data can only help.
  *Against it:* H-004. A model short of capacity gains little from more
  data, so H-001 and H-004 cannot both be strongly true. The plan carries
  the variance between seeds and tunes each arm, so A-022 and A-020 are not
  needed.
- **H-002.** Same data, same model, same schedule: only the start and the
  order differ, and a small model on many samples should end up close.
  A-022 is not assumed here; this hypothesis is how it is measured.
- **H-003.** If the code can fit at all (A-030), what remains between the
  model and the game is its size.
- **H-004.** The model passes over the data only a few times, so it cannot
  have memorized it. A gap between training and validation says so only if
  validation is independent (A-018), and a loss that stops falling means
  capacity only if the labels are not already the limit (A-011).
- **H-005.** One result labels every position of a game, however it was
  lost; the teacher's score judges each position. If the score is the less
  noisy label (A-024), equal compute learns more from it.
- **H-006.** Where several moves are about equally good (A-023), one target
  move calls the others wrong. If such positions are rare, there is nothing
  to gain. Policy loss counts only as far as it follows Elo (A-010).
- **H-007, H-008.** Read off published chess results; they stand only as far
  as those carry over to this board and size (A-025).
- **H-009.** The model cannot see repetition or the capture clock. That
  costs strength only if they decide a material share of games (A-026).
- **H-010.** Colours are interchangeable under the rules (A-021), so
  learning it is capacity spent on something known.
- **H-011.** The decoder has to rebuild the board from the moves before it
  can judge it; that work costs FLOPs the encoder does not spend (A-027).
- **H-012.** An incremental network is so much cheaper per position (A-028)
  that a deep search outweighs a better single judgement. Also needs Q-010.
- **H-013.** A search leans on the value output too (A-029), so an arm that
  improves only the policy may not carry over.
- **H-014.** To choose a move the model must first work out where pieces
  can go, and spends its first blocks on it (A-040). The rules engine
  gives that for almost no time (A-039), so those blocks are free for
  judging the position: more Elo at equal network FLOPs. *Against it:*
  if the control already holds this after a block or two, the planes
  save little, and the one xiangqi source shows faster learning, not a
  stronger final model. The control's input is the pieces alone (D-036);
  this is an arm, not a change to it.
- **H-015.** How a piece moves depends on where two points lie relative
  to each other, and the palace and the river make it depend on where
  they are as well. A table per head, by offset or by pair of points,
  states that directly; an embedding added once has to carry it through
  every block. It must cost next to nothing (A-041) and the chess result
  must carry over (A-025). *Against it:* the same source finds no gain
  when the target is human moves. H-007 ranks this arm among the block
  changes; this one is the arm against the control. The form of the
  table is a second factor, for the plan.
- **H-016.** The reply is in every stored game, so the target is free.
  To predict it the model must represent what the opponent threatens,
  which the value needs as well. The output is dropped in play (A-042),
  so any gain is Elo at no FLOPs per move. *Against it:* the evidence is
  Go, self-play with search; here the labels are a teacher's, and at
  0.84 M parameters a second target may take capacity from the first
  (H-004). Outputs for the points under attack and for the moves left
  are later arms, one factor each.
- **H-017.** A table (H-015) says which points a piece could reach on an
  empty board. In xiangqi what a piece reaches depends on other pieces
  more than in chess: the horse and the elephant are blocked by a
  neighbour, the cannon needs exactly one piece between. A bias made
  from the position can state that; a table cannot, and the blocks must
  work it out. Of the encodings read, it is the one with a measured gain
  beyond the table, if that carries over (A-025) and stays cheap at 90
  points (A-043). *Against it:* the gain is one table, one training run per arm;
  the shared projection alone adds a third to the control's parameters,
  which 5.8 M positions may not fill; and H-014 hands the model the same
  knowledge through the input, so the two may not add up. It is read
  against the arm of H-015, not against the control.
- **H-018.** The highest rate a network bears depends on how sharply its
  loss curves more than on how long it trains (a rule of thumb,
  `UNVERIFIED`), and both lengths use one shape of schedule. In the sweep 3e-3 led at every scoring from step 500 on, in both
  arms. So the ranking should carry over, if it is not luck of one seed
  (A-045), if seeds differ by less than the margin (A-044), and if
  validation shows learning and not memory (A-018). *Against it:* a short
  run rewards the rate that falls fastest, and in a full training a lower
  one has eight times as long to catch up.
- **H-019.** In chess models most heads follow how one kind of piece moves.
  Xiangqi has seven kinds and two sides; four heads per layer must share
  them. More heads at the same width cost no FLOPs, so if heads are what is
  short (A-047), if a head of depth 16 can still pick out the points it
  needs (A-048) and if the time stays close (A-046), strength is free.
  *Against it:* in language models quality is flat over the middle of the
  range and falls at both ends, and the control already has 24 heads over
  its six layers. The chess report of gains from thin heads was made with a
  generated bias, which tells a head where to look; the control has none,
  so its keys must carry that too.
- **H-020.** Thin heads match poorly because each pattern is made from few
  numbers. Mixing the heads' tables, before and after the softmax, lets one
  pattern draw on all of them, which is where published gains grow with the
  number of heads. It is read against the arm of H-019, not the control.
  *Against it:* language models only; no chess source tries it; and it
  needs the whole table in memory, so our fast kernels (D-044) cannot be
  used (A-049). A gain at equal FLOPs may be a loss at equal time.
- **H-021.** A gate lets one unit multiply two features, "this piece" and
  "in that place", where a plain unit only adds them. Two language studies
  find a gain at equal compute, far above their spread between runs. It can
  help only if the feed-forward layers do real work here (A-051).
  *Against it:* the two chess sources that tried a gate found nothing, or
  a slight loss, and one suspects that chess models lean little on this
  layer. This is the direct evidence, so the agent expects no gain.
- **H-022.** Among functions without a gate the language studies find
  final losses within 0.01 of each other for ReLU, GELU and Swish. If the
  choice does not matter for strength, the cheapest one wins, provided it
  saves enough time to notice (A-052). *Against it:* ReLU units can die,
  and GELU is only 13 of the 235 ms of a pass, of which ReLU saves a part.
