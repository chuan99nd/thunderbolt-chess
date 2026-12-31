# board-transformer 1.1.0 — a table of attention biases

The control, [1.0.0](../1.0.0/README.md), with one addition: in every
layer, each head has a learned number for each ordered pair of board
points, added to its attention logits. It is the `bias-table` arm of
[EXP-002](../../../experiments/EXP-002-input-and-attention-arms/plan.md)
and tests H-015 of [HYPOTHESES.md](../../../docs/HYPOTHESES.md).

**State on 2026-12-30:** built ([model.py](model.py)), not trained.

## Architecture

```mermaid
flowchart TD
    P["position, turned to the side to move's view"] --> T["90 tokens: piece code 0..14"]
    T --> E["piece embedding + position embedding, width 128"]
    E --> B["6 × block: LN → attention, 4 heads → + ; LN → feed-forward 256, GELU → +"]
    X["6 bias tables, one per layer: 4 heads × 90 query points × 90 key points"] -->|"added to the attention logits, before the softmax"| B
    B --> N["final layer norm"]
    N --> F["linear → 'from' vector per token"]
    N --> O["linear → 'to' vector per token"]
    F --> D["dot products / sqrt(128): 90 × 90 logits"]
    O --> D
    D --> M["softmax over legal moves → policy"]
    N --> A["mean over the 90 tokens"]
    A --> V["linear → win / draw / loss"]
```

In one head of one layer, with `q` and `k` the queries and keys of the 90
points and `B` the head's table:

`attention = softmax(q · k / sqrt(32) + B)`, where `B[i, j]` is what point
`i` adds to its interest in point `j`, whatever stands on them.

**Measured** (2026-12-30, `scripts/measure_model.py`, exact counts, matrix
products only; the 6 layers added together):

| Block | Parameters | FLOPs per evaluation | Against the base |
| --- | --- | --- | --- |
| piece and position embeddings | 13,440 | lookups, not counted | same |
| attention: 4 linear layers of 128 × 128, and the table | 590,688 | 95,662,080 | +194,400 parameters |
| feed-forward: 128 → 256 → 128 | 395,520 | 70,778,880 | same |
| layer norms, 2 per layer and the final one | 3,328 | not counted | same |
| policy: two linear layers of 128 × 128, and the 90 × 90 products | 33,024 | 7,971,840 | same |
| value: 128 → 3 | 387 | 768 | same |
| **all** | **1,036,387** | **174,413,568** | **+23% parameters, equal FLOPs** |

The plan worked out both totals by hand before the code: `6 × 4 × 90 × 90`
= 194,400 new numbers. They are added, not multiplied, and the counter
does not count additions ([COMPUTE.md](../../../docs/COMPUTE.md)). An
addition still takes time; see the costs below.

## Why it is built this way

Base: `board-transformer/1.0.0`. One change; the encoding, the embeddings,
the two outputs and every size are the base's, for the reasons in
[its README](../1.0.0/README.md).

**The reason.** How a piece moves depends on where two points lie relative
to each other. The base knows places only from an embedding added once to
the input, and every block has to work the relation out again. The table
states it where it is used. In chess, biases on attention gained strength
at about the same size; the figures and their sources are in
[MODEL_DESIGN.md](../../../docs/MODEL_DESIGN.md) section 3. Whether that
carries over to xiangqi and to a model this small is not known (A-025).

| Choice | Reason, in one line |
| --- | --- |
| a table by pair of points, not by offset | see below |
| one table per layer and head, nothing shared | each head may follow another kind of piece |
| the tables start at zero | at step 0 the network computes what the base does, so a pair of runs differs by the change alone |
| the position embedding stays | one factor at a time: it is an addition, not a replacement |

These choices are fixed by section 3 of the plan.

**Why by pair and not by offset.** A table by offset has one number for
"two files right, one rank up", the same everywhere on the board. In
xiangqi the same step is not the same everywhere: the king and the
advisors stay in the palace, the elephant does not cross the river, and a
soldier moves sideways only after crossing it. A table by pair can say
that; a table by offset cannot. The price is more numbers, 8,100 per head
against 19 × 17 = 323, and nothing learned at one place is passed on to
another. The form by offset, which Chessformer calls "relative bias", is
not tested here.

**The seed gives the base's weights.** Built with the same seed, every
weight shared with the base is equal to the base's. A test checks it.

## What is expected of it

Written before any result (INV-12); the source is section 5 of the plan.
Against the base, same data, same seed, equal FLOPs:

- **+20 Elo** in play without search, anywhere in −5 to +50;
- validation policy loss 0.03 nats lower at the end (exploratory);
- above 0.95 against the uniform-random mover.

Three seeds are few for an effect of this size: the agent expects a
positive mean and an undecided verdict.

**What would count as failing.** H-015 says at least 20 Elo.

- It is refuted if the whole 95% interval lies below 20 Elo.
- The change is dropped if the interval lies below 0, or inside ±20: then
  it is only the more complicated network.
- The arm is invalid, whatever its Elo, if a guardrail fails: a count that
  differs from the plan, an output at step 0 that differs from the base's,
  a foul, or a score below 0.90 against the random mover.

## Costs

- **Parameters: +23%**, 0.78 MB more in float32. The training data does
  not grow with them. A wider gap between training and validation loss
  than the base's would show it.
- **Time.** Equal FLOPs do not mean equal time: the table is read and
  added in every layer. A-041 allows 2% and is untested.
- **It trains without the Metal kernels of D-044**, which cannot add a
  bias. The plan guesses 3,000 samples per second in place of 4,500
  (`UNVERIFIED`), and 2.3 hours per run in place of 1.5. Playing always
  uses PyTorch's attention, so play does not lose this.
- **The kernels must never be put in its place.** They would drop the
  table, and the check that guards them compares outputs before training,
  when the table is zero and nothing differs. So the layer does not call
  its number of heads `heads`, the name the kernels know a layer by.
  Asking for `tiled_attention` is then refused at the start.

## What it cannot do

- The table is the same in every position. It can say which points a horse
  could reach on an empty board, not that this horse is blocked, nor that
  a cannon has its screen. The bias generated from the position is a later
  arm (H-017).
- It does not know which piece stands on a point: a head's table applies
  to all of them alike. What the piece is still comes from `q` and `k`.
- It learns left and right apart: the mirror image of an entry is another
  entry.
- Everything the base cannot do: no history, no repetition, no counters,
  and a value learned from a noisy label.

## Versions that depart from it

`board-transformer/1.2.0` adds to each table a bias generated from the
position (H-017), and narrows the feed-forward layers to pay for it.
