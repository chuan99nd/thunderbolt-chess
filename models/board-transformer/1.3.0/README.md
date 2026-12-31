# board-transformer 1.3.0 — a reply output, in training only

The control with a second policy output that predicts the move the opponent
plays next. It is there to teach the shared layers; in play it is not
computed, and the network is the control's.

**State on 2026-12-30:** built ([model.py](model.py)), not trained. The
`reply` arm of
[EXP-002](../../../experiments/EXP-002-input-and-attention-arms/plan.md).

## Architecture

```mermaid
flowchart TD
    P["position, turned to the side to move's view"] --> T["90 tokens: piece code 0..14"]
    T --> E["piece embedding + position embedding, width 128"]
    E --> B["6 × block: LN → attention, 4 heads → + ; LN → feed-forward 256, GELU → +"]
    B --> N["final layer norm"]
    N --> Q["policy: from · to / sqrt(128), 90 × 90 logits"]
    Q --> M["softmax over legal moves → the move to play"]
    N --> A["mean over the 90 tokens → linear → win / draw / loss"]
    N -. "auxiliary=True" .-> R["reply: linear → 'from' and 'to' vectors of width 32"]
    R -.-> S["from · to / sqrt(32): 90 × 90 logits"]
    S -.-> U["softmax over the whole table → the opponent's next move"]
```

The dotted branch is the change. Measured on 2026-12-30 with
`scripts/measure_model.py`, exact counts, matrix products only:

| Block | Parameters | FLOPs in play | FLOPs in training, forward |
| --- | --- | --- | --- |
| piece and position embeddings | 13,440 | 0 | 0 |
| attention, 6 layers | 396,288 | 95,662,080 | 95,662,080 |
| feed-forward, 6 layers | 395,520 | 70,778,880 | 70,778,880 |
| norms | 3,328 | 0 | 0 |
| policy | 33,024 | 7,971,840 | 7,971,840 |
| value | 387 | 768 | 768 |
| **reply** | **8,256** | **0** | **1,992,960** |
| **all** | **850,243** | **174,413,568** | **176,406,528** |

They equal the counts worked out by hand in section 3 of the plan before
the code existed.

## Base

[`board-transformer/1.0.0`](../1.0.0/README.md). One change: the reply
output. Everything not named below is the base's, with its reasons and
decisions.

## Why it is built this way

| Choice | Reason, in one line |
| --- | --- |
| the target is the opponent's next move | it is in every stored game, so it costs no data; to predict it the layers must represent what the opponent threatens ([H-016](../../../docs/HYPOTHESES.md)) |
| same form as the policy, width 32 in place of 128 | an output that is thrown away should be cheap: +1.14% FLOPs in training |
| the table is in the view of the side to move **now** | the board the network sees is in that view; the opponent's own view would name every point by another number |
| `forward(tokens)` leaves it out; `auxiliary=True` adds it | play pays nothing, and the interface is unchanged |
| the head is built after all others | the seed then gives every shared weight the value it has in the base, so run *s* of both starts from the same function |

How it is trained is not part of the version: the loss and its weight
(`reply_weight`, 0.15) are in the
[plan](../../../experiments/EXP-002-input-and-attention-arms/plan.md),
section 3.

## What is expected of it

Written on 2026-12-30, before any result (INV-12); `UNVERIFIED`; the same
numbers are in section 5 of the plan:

- **Elo against the base: +5, anywhere in −15 to +25,** at equal training
  FLOPs and equal FLOPs per evaluation. H-016 claims at least +20; the
  agent expects it refuted or undecided.
- Validation policy loss at the end equal to the base's.

It has failed if the whole interval of the Elo difference is below 0, and
is dropped as not worth its complexity if the interval lies inside ±20.
Counts other than those above, an output in play that differs from the
base's at step 0, or a score under 0.90 against the random mover mean a
fault, not a result.

## What it cannot do, and other costs

- 1.14% more FLOPs per training sample, paid for by fewer steps, and 33 kB
  of weights that play loads and never uses.
- At 0.85 M parameters a second target may take capacity from the first
  (H-004). The evidence for it comes from Go, with self-play and search.
- Its softmax has no legal-move mask, so the output also has to learn
  which moves exist.
- It sees the position before the move played, not the move: the reply
  depends on a move it is not told, so its loss has a floor well above the
  policy's.
- A position whose move ended the game has no reply and teaches this
  output nothing.
- What the base cannot do, it cannot either: repetition, the capture
  clock.

## Versions that depart from it

None.
