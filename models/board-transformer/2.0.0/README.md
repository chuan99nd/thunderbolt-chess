# board-transformer 2.0.0 — input planes from the rules

The control, [1.0.0](../1.0.0/README.md), with one addition: beside the
piece on each point, the network is told which kinds of piece can move
there, for both sides. The rules engine works that out. It is the `planes`
arm of [EXP-002](../../../experiments/EXP-002-input-and-attention-arms/plan.md)
and tests H-014 of [HYPOTHESES.md](../../../docs/HYPOTHESES.md).

**State on 2026-12-30:** built ([model.py](model.py)), not trained.

## Architecture

```mermaid
flowchart TD
    P["position, turned to the side to move's view"] --> T["90 tokens: piece code 0..14"]
    P --> G["rules engine: legal moves of the mover, and of the opponent if it were its turn"]
    G --> L["90 × 14 planes of 0 and 1: can a piece of this kind move here?"]
    T --> E["piece embedding + position embedding, width 128"]
    L --> X["linear 14 → 128, no bias, starts at zero"]
    E --> S["+"]
    X --> S
    S --> B["6 × block: LN → attention, 4 heads → + ; LN → feed-forward 256, GELU → +"]
    B --> N["final layer norm"]
    N --> F["linear → 'from' vector per token"]
    N --> O["linear → 'to' vector per token"]
    F --> D["dot products / sqrt(128): 90 × 90 logits"]
    O --> D
    D --> M["softmax over legal moves → policy"]
    N --> A["mean over the 90 tokens"]
    A --> V["linear → win / draw / loss"]
```

**Measured** (2026-12-30, `scripts/measure_model.py`, exact counts, matrix
products only; the 6 layers added together):

| Block | Parameters | FLOPs per evaluation | Against the base |
| --- | --- | --- | --- |
| piece and position embeddings, and the layer for the planes | 15,232 | 322,560 | +1,792 parameters, +322,560 FLOPs |
| attention: 4 linear layers of 128 × 128 | 396,288 | 95,662,080 | same |
| feed-forward: 128 → 256 → 128 | 395,520 | 70,778,880 | same |
| layer norms, 2 per layer and the final one | 3,328 | not counted | same |
| policy: two linear layers of 128 × 128, and the 90 × 90 products | 33,024 | 7,971,840 | same |
| value: 128 → 3 | 387 | 768 | same |
| **all** | **843,779** | **174,736,128** | **+0.2% parameters, +0.18% FLOPs** |

The plan worked out both totals by hand before the code: `14 × 128` =
1,792 weights and `2 × 14 × 128 × 90` = 322,560 FLOPs.

## The input

`encode` returns `n × 90 × 15` numbers of type `uint8`, in the mover's view.

| Channel | Meaning |
| --- | --- |
| 0 | the base's piece code: 0 empty, 1–7 the mover's pieces, 8–14 the opponent's |
| 1–7 | 1 where a king, advisor, elephant, horse, rook, cannon or pawn of the mover can go by a legal move |
| 8–14 | the same for the opponent, with the moves it would have if it were its turn on the same board |

So channel `c` belongs to the pieces of code `c`. Both sets of moves come
from `thunderbolt.rules.legal_moves`, the one move generator. When the mover
is in check, the board with its turn changed is one that no game reaches;
the generator accepts it only when asked, with `allow_waiting_check`.

## Why it is built this way

Base: `board-transformer/1.0.0`. The input changes, so this is a MAJOR
version. Every other size and choice is the base's, for the reasons in
[its README](../1.0.0/README.md).

**The reason.** To choose a move the model must first work out where the
pieces can go. The base has to learn that from the piece codes and spends
part of its blocks on it (A-040, untested). The rules engine gives it for
little CPU time (A-039), which may leave those blocks free for judging the
position. *Against it:* if the base has this after a block or two, the
planes save little.

| Choice | Reason, in one line |
| --- | --- |
| legal moves, not all moves a piece could make | one generator, and one meaning for every plane |
| both sides | what the opponent threatens matters as much as what the mover can do |
| the new layer starts at zero | at step 0 the network computes what the base does, so a pair of runs differs by the change alone |
| no bias | the position embedding already gives each point a constant |

The plan, section 3, fixes these choices.

**The seed gives the base's weights.** Built with the same seed, every
weight shared with the base is equal to the base's. A test checks it.

## What is expected of it

Written before any result (INV-12); the source is section 5 of the plan.
Against the base, same data, same seed, FLOPs equal within 0.5%:

- **+25 Elo** in play without search, anywhere in 0 to +60;
- validation policy loss 0.04 nats lower at the end (exploratory);
- above 0.95 against the uniform-random mover.

Three seeds are few for an effect of this size: the agent expects a
positive mean and an undecided verdict.

**What would count as failing.** H-014 says at least 20 Elo.

- It is refuted if the whole 95% interval lies below 20 Elo.
- The change is dropped if the interval lies below 0, or inside ±20.
- The arm is invalid, whatever its Elo, if a guardrail fails: a count that
  differs from the plan, an output at step 0 that differs from the base's,
  `encode` above 0.05 ms per move, a foul, or a score below 0.90 against
  the random mover.

## Costs

- **CPU time outside the network,** which FLOPs do not show. `encode` takes
  about 24 µs for one position against 5.6 µs for the base's, and 3.6 µs
  per position in a batch of 1,024 against 0.23 µs. These are medians on
  the laptop, 2026-12-30, validation positions of REC-001, 3,000 calls and
  60 calls, repeated three times. With other heavy work on the machine an
  earlier form of the code took about 55 µs. The guardrail is 50 µs; A-039
  itself is not tested by this.
- **Prior knowledge.** The features are made by the rules, not learned. A
  gain here is a gain of model and rules together.
- **The input is 15 times as many numbers** as the base's codes. They are
  bytes, so a batch of 1,024 is 1.4 MB.

## What it cannot do

- **It does not always show a check.** The planes are legal moves and
  nothing else. A checking piece pinned to its own king may not legally
  take the mover's king, so the king's point stays 0. In about 0.3% of
  positions with a check (9 of 3,253), the opponent's planes do not show
  the check.
- It marks where a kind of piece can go, not which piece goes there: two
  rooks share one plane.
- It does not show which own pieces are protected: moving onto one's own
  piece is not a move.
- When a side is in check, its planes hold only the moves that answer the
  check, so they do not show what its other pieces attack.
- Everything the base cannot do: no history, no repetition, no counters,
  and a value learned from a noisy label.

## Versions that depart from it

None.
