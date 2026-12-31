# board-transformer 1.0.0 — the control

The first board transformer and the reference every later version is
read against. It is deliberately plain: the simplest encoder that can be
right, so that each technique added later can be measured against it.

**State on 2026-12-29:** built ([model.py](model.py)), not trained.

## Architecture

```mermaid
flowchart TD
    P["position, turned to the side to move's view"] --> T["90 tokens: piece code 0..14"]
    T --> E["piece embedding + position embedding, width 128"]
    E --> B["6 × block: LN → attention, 4 heads → + ; LN → feed-forward 256, GELU → +"]
    B --> N["final layer norm"]
    N --> F["linear → 'from' vector per token"]
    N --> O["linear → 'to' vector per token"]
    F --> D["dot products / sqrt(128): 90 × 90 logits"]
    O --> D
    D --> M["softmax over legal moves → policy"]
    N --> A["mean over the 90 tokens"]
    A --> V["linear → win / draw / loss"]
```

The same drawing with the cost of each block, and of other shapes:
`uv run python scripts/dashboard.py`.

Estimated on paper, before the code:

| Block | Parameters | FLOPs per evaluation |
| --- | --- | --- |
| piece and position embeddings | 13,440 | lookups, not counted |
| attention, per layer: 4 matrices of 128 × 128 | 65,536 | 11.8 M, plus 4.1 M for the 90 × 90 attention itself |
| feed-forward, per layer: 128 → 256 → 128 | 65,536 | 11.8 M |
| 6 layers, with norms and biases | about 0.80 M | about 0.17 G |
| policy: two matrices of 128 × 128, and the table | 32,768 | 5.9 M + 2.1 M |
| value: 128 → 3 | 387 | negligible |
| **all** | **about 0.84 M** | **about 0.17 GFLOP** |

On paper, by the rules of [COMPUTE.md](../../../docs/COMPUTE.md) section
7 (`2 × parameters × tokens`, plus `4 × layers × tokens² × width` for
attention). D-032 quoted 0.14 GFLOP from the first term alone.

**Measured** (2026-12-29, `scripts/measure_model.py`, exact counts, matrix
products only): 841,987 parameters and 174,413,568 FLOPs per evaluation, of
which attention 55%, feed-forward 41%, policy 5%. The figures per block are
in [metadata.yaml](metadata.yaml). The estimates held.

## Why it is built this way

Each choice was made by the owner on 2026-12-29; the decision holds the
alternatives that were rejected and what the choice costs.

| Choice | Reason, in one line | Decision |
| --- | --- | --- |
| the board as the side to move sees it | a position and its colour-swapped image are the same to the player; the model need not learn that | D-030 |
| pieces only as input: no history, no counters | the least that works, and both lot schemas can feed it | D-036 |
| 6 layers, width 128 | the control is trained many times; the number of runs is the limit, not one model's strength | D-032 |
| pre-LN, GELU, learned absolute positions, feed-forward 2×, 4 heads | the Lc0 recipe was tuned at a scale we cannot reach; a control that already holds it cannot measure it | D-034 |
| from–to policy over legal moves | two small layers, and it follows the shape of a move | D-036 |
| value as win/draw/loss from the mean of the tokens | three outcomes, the simplest pooling | D-031, D-036 |

How it is trained is not part of the version: targets (D-031, D-035),
loss weights (D-036), data (D-029), optimizer and length belong to the
experiment, first
[EXP-001](../../../experiments/EXP-001-baseline-pair/plan.md).

## Base

None: `base: null`. The published designs it is measured against in
spirit are summarized in
[MODEL_DESIGN.md](../../../docs/MODEL_DESIGN.md) section 3.

## What is expected of it

Written before any code or result (INV-12); the same numbers are in the
plan of EXP-001:

- every trained copy scores above 0.95 against the uniform-random mover;
  below 0.90, suspect a bug or a size that cannot learn before anything
  else;
- validation policy top-1 accuracy of 30–45% on LOT-002;
- validation and training loss close together (under 0.05 nats for the
  policy): the model is short of capacity, not of data;
- two seeds of it differ by less than 20 Elo;
- weaker than the published Lc0 designs at equal FLOPs.

## What it cannot do, and other costs

- It cannot see that a position has occurred before, or how long since
  a capture: it cannot avoid or seek a draw by repetition.
- With a masked softmax it is never asked to learn legality; the
  probability its unmasked table puts on legal moves is logged apart.
- Its value learns a game's result, a noisy label for a single position;
  the agent expects the teacher's score to do better (D-031).
- Four heads may be too few for seven kinds of piece.
- A bug in the view transform would be shared by every training of it
  and by both arms of EXP-001, and so be invisible to that comparison.

## Versions that depart from it

The four arms of EXP-002, one change each
([plan](../../../experiments/EXP-002-input-and-attention-arms/plan.md)):
`1.1.0` a learned attention bias per pair of points (H-015), `1.2.0` on
top of it a bias generated from the position (H-017), `1.3.0` an output
for the opponent's reply used only in training (H-016), and `2.0.0`
input planes of legal moves (H-014).

Still planned as later MINOR versions, one change each
([MODEL_DESIGN.md](../../../docs/MODEL_DESIGN.md) section 3): a relative
position bias, post-LN with DeepNorm, Mish, other feed-forward ratios
and head counts, past positions as input (a MAJOR change).
