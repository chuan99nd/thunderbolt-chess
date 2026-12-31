# board-transformer 1.2.0 — a bias generated from the position

The base, [1.1.0](../1.1.0/), adds a learned table to the attention logits:
one number per layer, head and pair of points, the same in every position.
This version adds a second bias, made from the position. A narrower
feed-forward pays for it. It is the `bias-generated` arm of
[EXP-002](../../../experiments/EXP-002-input-and-attention-arms/plan.md),
whose section 3 is its specification.

**State on 2026-12-30:** built ([model.py](model.py)), not trained.

## Architecture

```mermaid
flowchart TD
    P["position, turned to the side to move's view"] --> T["90 tokens: piece code 0..14"]
    T --> E["piece embedding + position embedding, width 128"]
    E --> B["6 × block: LN → attention with biases, 4 heads → + ; LN → feed-forward 206, GELU → +"]
    B --> N["final layer norm"]
    N --> F["linear → 'from' vector per token"]
    N --> O["linear → 'to' vector per token"]
    F --> D["dot products / sqrt(128): 90 × 90 logits"]
    O --> D
    D --> M["softmax over legal moves → policy"]
    N --> A["mean over the 90 tokens"]
    A --> V["linear → win / draw / loss"]
```

Inside the attention of each block:

```mermaid
flowchart TD
    X["normalized input x: 90 × 128"] --> QK["query · key / sqrt(32): 4 × 90 × 90"]
    X --> C["compress: linear 128 → 8 per token"]
    C --> FL["flatten: 720"]
    FL --> MI["mix: linear 720 → 32, GELU, LN"]
    MI --> H["heads: linear 32 → 128, GELU, LN, reshaped to 4 × 32"]
    H --> TE["templates: linear 32 → 8,100, reshaped to 4 × 90 × 90"]
    S[("one set of templates for all 6 layers")] -.-> TE
    TA[("table of this layer: 4 × 90 × 90")] --> SUM(("+"))
    QK --> SUM
    TE --> SUM
    SUM --> SM["softmax over the key points"]
    SM --> VA["weighted sum of values → linear"]
    X --> VA
```

The tables and the templates start at zero. At step 0 the version is a
plain encoder with feed-forward 206.

| Block | Parameters | FLOPs per evaluation |
| --- | --- | --- |
| piece and position embeddings | 13,440 | lookups, not counted |
| attention, per layer: query, key, value, out | 66,048 | 15,943,680 |
| — its table | 32,400 | an addition, not counted |
| — `compress` | 1,032 | 184,320 |
| — `mix` and its norm | 23,136 | 46,080 |
| — `heads` and its norm | 4,480 | 8,192 |
| — `templates`, 4 heads | shared, see below | 2,073,600 |
| feed-forward, per layer: 128 → 206 → 128 | 53,070 | 9,492,480 |
| two layer norms, per layer | 512 | not counted |
| **6 layers** | **1,084,068** | **166,490,112** |
| `templates`, one for all layers | 267,300 | counted in the layers |
| final layer norm | 256 | not counted |
| policy | 33,024 | 7,971,840 |
| value | 387 | 768 |
| **all** | **1,398,475** | **174,462,720** |

**Measured** (2026-12-30, `scripts/measure_model.py`, exact counts, matrix
products only): the totals above, equal to the plan's count by hand.
Attention takes 63% of the FLOPs, the generators 8% of the whole;
feed-forward 33%, policy 5%. The figures per block are in
[metadata.yaml](metadata.yaml).

## Why it is built this way

| Change | Reason |
| --- | --- |
| a generated bias, added to the table | what a piece reaches depends on the other pieces: the horse and the elephant are blocked by a neighbour, the cannon needs a piece between. A table says the same in every position; a generated bias can follow the board ([H-017](../../../docs/HYPOTHESES.md)) |
| compress, flatten, two dense layers, templates | the form of Lc0's smolgen and Chessformer's geometric attention bias ([MODEL_DESIGN.md](../../../docs/MODEL_DESIGN.md) section 3), at the sizes of Chessformer's smallest models |
| one `templates` for all layers | as in those designs. Six would cost 1.3 M parameters more |
| feed-forward 206 in place of 256 | to pay for the generator, so that the comparison is at equal compute (INV-4). A generator costs 2,312,192 FLOPs per layer; 50 feed-forward units cost 2,304,000. The version ends 0.03% above its base |
| tables and templates start at zero | the new part starts silent, so the start differs from the base's only in the feed-forward |

Everything else is the control's, with the reasons in
[its README](../1.0.0/README.md).

**The seed.** Built with seed *s*, every weight shared with the control
equals the control's at seed *s*, except the feed-forward layers, which
have another shape. The code builds the whole control first, then replaces
the feed-forward layers and adds the generators and the templates.

## What is expected of it

Written on 2026-12-30, before any code or result (INV-12). It is read
against 1.1.0, not against the control:

- **+10 Elo over 1.1.0**, anywhere in −20 to +40. The smallest effect that
  matters is 20 Elo. The agent expects three seeds to leave H-017
  undecided;
- validation policy loss 0.04 nats below the control's at the end
  (exploratory: it decides nothing);
- validation minus training-subset policy loss under 0.08 nats, and more
  than the control's;
- above 0.95 against the uniform-random mover; below 0.90, suspect a fault.

**What would count as failing.** With the 95% interval of the Elo
difference to 1.1.0: H-017 is refuted if its upper end is below +20. The
version is dropped if the interval lies below 0 or inside ±20, since it is
the more complicated network. The whole rule is in section 6 of the plan.

## What it cannot do, and other costs

- **66% more parameters than the control** (35% more than 1.1.0), on the
  same data. FLOPs are equal; memory is not. If it memorizes, the gap
  between training and validation shows it, and that may be the whole
  story of this arm.
- **It trains without the Metal kernels of D-044**, which know no bias:
  `tiled_attention` must be `false`. Asked for the kernels, the training
  refuses to start. This is on purpose: the check of
  `thunderbolt.metal_attention` runs while the bias is still zero, so it
  could not see a dropped bias. The layer therefore calls its number of
  heads `head_count`, and the kernels do not take it for theirs. Plan's
  guess: 2,700 samples per second, 2.5 hours per run.
- A gain cannot be credited to the generator alone: the feed-forward is
  narrower too. The comparison says which use of the same FLOPs is better.
- The generators get no gradient at the very first step, because the zero
  templates hide them. The templates do, so they learn from the second on.
- The whole board passes through 32 numbers per layer before it becomes a
  bias. Fine detail, such as one blocked horse among many pieces, may not
  survive that.
- What the control cannot do, it cannot do either: it sees no repetition
  and no move counters, and it is never asked to learn which moves are
  legal.
- The evidence for the generated bias is from chess, at larger sizes, with
  one training run per arm. That it carries over to xiangqi at this size is
  `UNVERIFIED` (A-025); measuring it is the purpose of the arm.

## Versions that depart from it

None.
