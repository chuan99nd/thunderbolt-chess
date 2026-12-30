# Compute: budgets, hardware, ledger

Compute is the denominator of the north star, so it is defined and measured
as carefully as Elo.

## 1. Definitions

**FLOP** — one floating-point operation, a count (not a rate). Convention:
one multiply-add is **2 FLOPs**. Tools that report MACs are converted
(`FLOPs = 2 × MACs`). The FLOP counter is validated against a hand
calculation before use (INV-5). 1 GFLOP = 10^9 FLOPs.

**FLOP/s** — a rate, a property of hardware and implementation. It is never
abbreviated to "FLOPs".

## 2. The budget is a profile, not a number

What a player costs has several axes (D-009). They trade against each other —
deeper search for a smaller network, better data for fewer training steps —
and those trades are what this lab studies. So every axis is recorded for
every model, and every comparison says which axes it holds equal.

| Axis | Metric | Unit |
| --- | --- | --- |
| **Inference: network** | FLOPs per network evaluation × evaluations per move = network FLOPs per move (mean and max over a game) | FLOPs |
| **Inference: search** | evaluations per move (1 for a pure policy; one per simulation for tree search); sequential steps per move (what cannot be batched); non-network work such as move generation and tree updates | count; CPU-ms |
| **Inference: memory** | parameters; model bytes at inference precision; peak memory including the search tree | count; bytes |
| **Inference: time** | ms per move on reference hardware | ms |
| **Training** | samples seen × training FLOPs per sample | FLOPs |
| **Tuning overhead** | training FLOPs of every run needed to get the final one, discarded runs included | FLOPs |
| **Data** | generation cost; size; quality (section 8) | CPU-hours; positions |
| **Prior knowledge** | what was borrowed: a teacher engine and its strength, human games, opening book, tablebases, hand-made features | declared |
| **Evaluation** | games × plies × cost per move, for every match the experiment needs | hours |
| **Money and time** | VND, hard cap 2,000,000 (INV-9); wall-clock against the deadline (D-007) | VND; hours |
| **Energy** (optional) | joules per move, where power can be read | J |

Notes on the axes:

- **Search is inside the inference budget.** Running a hundred simulations
  before answering costs a hundred evaluations. A small network that searches
  and a large one that answers at once compete on equal terms.
- **Sequential steps are a separate number** because they set latency, not
  FLOPs: simulations that depend on each other and tokens generated one
  after another cannot simply be batched away.
- **Sequence models pay for history.** If the input grows with the game, cost
  per move grows with the ply; report the mean over games of realistic
  length, and whether cached state is reused.
- **FLOPs are blind to precision.** An 8-bit operation counts the same as a
  32-bit one. Precision is recorded on the card; its benefit shows on the
  realized leaderboard (section 3), not the theoretical one.
- **Non-network work is not FLOPs.** It is reported in CPU-ms and is bounded
  by the realized leaderboard.
- **Evaluation is compute too.** A tier so heavy that a 1,500-game match
  takes a day makes every experiment slow; tier choice must account for it.
- **Prior knowledge is not free.** A model distilled from a strong engine
  inherits that engine's search. It is compared with others on the same
  footing, or the difference is stated.

### Budget card

Every model has one, first as estimates (section 7), then as measurements:

| Field | Estimated | Measured |
| --- | --- | --- |
| parameters; bytes at inference precision | | |
| FLOPs per evaluation | | |
| evaluations per move (mean, max); sequential steps per move | | |
| network FLOPs per move (mean, max) | | |
| non-network CPU-ms per move | | |
| ms per move on reference hardware; peak memory | | |
| samples seen; training FLOPs; tuning overhead | | |
| training hours, compute units, VND | | |
| dataset ID; generation CPU-hours; prior knowledge | | |

### Tiers

A **tier** is a named set of caps on these axes: at least network FLOPs per
move (mean, with a maximum per move), training FLOPs, and the dataset or data
budget. Numeric tiers are **not yet set** (Q-002); they are fixed in Phase 2,
before screening, and recorded in [DECISIONS.md](DECISIONS.md). Once a tier
is used by a registered experiment its definition does not change; a new
tier gets a new name.

### What must be equal for which claim (INV-4)

| Claim | Held equal | Free to vary |
| --- | --- | --- |
| a better model design | inference tier, training FLOPs, dataset, prior knowledge | architecture; how the tier is split between network and search |
| a better search | the network and network FLOPs per move — hence the number of evaluations per move | how those evaluations are spent: the search method and its settings |
| a better training recipe | architecture, dataset, training FLOPs, inference tier | optimizer, schedule, loss |
| a better dataset | a fixed reference model, training FLOPs, inference tier | the dataset, with its generation cost reported |
| a faster implementation | the weights, or shown equivalence (INV-12); reference hardware | precision, compilation, batching, kernels |
| better end to end (not a design claim) | total money and total time | everything, including the inference tier |

Trading network size against the number of evaluations at a fixed FLOPs per
move is a *design* comparison (first row), not a search comparison. The last
row compares at equal money and time rather than at an equal inference tier;
under INV-4 it is labelled as such and supports no claim about design.

A comparison that matches none of these rows can be reported, but as a
description, not as a claim that one thing is better.

## 3. Two leaderboards

| Leaderboard | Budget | What it isolates |
| --- | --- | --- |
| Theoretical efficiency | Elo at fixed FLOPs per move | design quality, hardware-independent |
| Realized efficiency | Elo at fixed ms per move on reference hardware | design + implementation + hardware fit |

The gap between them is the hardware-optimization opportunity. Summarise it as

```
utilization = (FLOPs per move / seconds per move) / ceiling FLOP/s of the device
```

Low utilization means the model is not using the hardware well (memory-bound,
poorly batched, unfused ops, wrong precision); that is where Phase 4
optimization work looks first.

## 4. Hardware

### Local machine (measured 2026-12-29 with `sysctl`, `sw_vers`)

| Property | Value |
| --- | --- |
| Model | MacBook Pro `Mac16,8` |
| Chip | Apple M4 Pro, 8 performance + 4 efficiency cores |
| Memory | 24 GB unified |
| OS | macOS 15.3.1 |
| GPU ceiling, float32 | 5.47 TFLOP/s (A-031, 2026-12-30) |
| GPU memory bandwidth | 226 GB/s (A-032, 2026-12-30) |
| CPU ceiling, float32 | 2.97 TFLOP/s (A-033, 2026-12-30) |
| Training the control, effective | 2.02 TFLOP/s, 37% of the GPU's ceiling ([OPTIMIZATION.md](OPTIMIZATION.md), 2026-12-30); 1.59 before (A-002) |
| Monitoring tools | macOS built-ins, no sudo (checked 2026-12-29); what is and is not measured: D-010 |

Intervals, commands and run IDs are in [ASSUMPTIONS.md](ASSUMPTIONS.md).

**Where the other 71% goes** (exploratory, 2026-12-30, scratch script, no run
record, laptop swapping at the time). The ceiling is one product of
4,096 × 4,096 matrices; the control multiplies matrices of width 128.

| Part of a training step, batch 1,024 | ms | Effective TFLOP/s |
| --- | --- | --- |
| attention, 6 layers | 229 | 1.28 |
| feed-forward, 6 layers | 101 | 2.15 |
| layer norms (no counted FLOPs) | 32 | — |
| policy output and its loss | 14 | not taken |
| loader, not in parallel with the GPU | 19 | — |

| Variant (batch 1,024, float32 unless said) | Samples per second (median; range) |
| --- | --- |
| as planned | 2,924 (2,815–3,011) |
| batch 256 | 3,750 (3,637–3,842) |
| batch 512 | 2,940 (2,817–3,003) |
| batch 2,048 | 2,888 (2,815–2,974) |
| float16 | 3,195 (3,120–3,278) |
| bfloat16 | 3,224 (3,172–3,260) |
| `torch.compile` | 2,200 (2,111–2,215) |

These were candidates, not results. What came of them, and a split taken
without swapping: [OPTIMIZATION.md](OPTIMIZATION.md).

Used for: rules engine, data generation, smoke tests, small training runs,
arena matches, and as the **primary reference inference device** (D-002).

### Paid compute: Google Colab

Used for training runs that do not fit the laptop. Colab sells **compute
units (CU)**; a runtime burns CU per hour at a rate that depends on its GPU.

**Official facts** — read from the Colab pricing page on 2026-12-29
(source [1]):

| Fact | Value |
| --- | --- |
| Pay As You Go | US$9.99 per 100 CU; US$49.99 per 500 CU (no volume discount) |
| Colab Pro | US$9.99 per month, 100 CU per month |
| Colab Pro+ | US$49.99 per month, 600 CU per month, background execution up to 24 h |
| CU expiry | 90 days after purchase or grant; not refundable, not transferable |
| Paid plans sold in Vietnam | yes |
| GPU menu | "will vary over time"; no list and no CU-per-hour rates are published |
| Resources | not guaranteed; availability and limits change dynamically |

**Burn rates** — `UNVERIFIED`: community measurements relayed by a
third-party vendor blog (sources [2], [3]), not Google. Low end is a
July 2026 measurement, high end is user reports from October–December 2026,
when several users reported rates rising. Read the real rate in the Colab
interface before every run.

| Runtime | GPU memory | CU per hour | Sold to |
| --- | --- | --- | --- |
| T4 | 16 GB | 1.07 – 1.19 | all paid plans |
| L4 | 24 GB | 1.54 – 1.94 | all paid plans |
| A100 | 40 GB | 5.30 – ~7 | all paid plans |
| A100 | 80 GB | 6.77 – 8.88 | all paid plans |
| G4 (RTX PRO 6000 Blackwell) | 96 GB | 8.71 – 12.35 | Pro+ only since Aug 2026 |
| H100 | 80 GB | ~18 | Pro+ only since Aug 2026 |
| CPU only | — | ~0.07 (2024 figure) | all |

No consumer RTX 40- or 50-series card appears on any list found. The only
RTX-branded runtime is the G4 workstation/server card.

**The budget in compute units.** Mid-market rate on 2026-12-28 was about
26,000 VND per US$ (source [4]), so the 2,000,000 VND cap is about US$77.
Whether Google adds tax at checkout for a Vietnamese account, and the card's
foreign-exchange markup, are `UNVERIFIED`; hence two cases:

| Case | Purchase | Cost | CU |
| --- | --- | --- | --- |
| No tax, no markup | 7 × 100 CU | US$69.93 ≈ 1,818,000 VND | 700 |
| 10% tax + 3% card markup | 6 × 100 CU | ≈ 1,766,000 VND | 600 |

**Plan with 600 CU.** GPU-hours that buys (600 CU at the high rate, to
700 CU at the low rate):

| Runtime | GPU-hours for the whole budget |
| --- | --- |
| T4 | ~500 – 650 |
| L4 | ~310 – 450 |
| A100 40 GB | ~85 – 130 |
| A100 80 GB | ~70 – 100 |

Which runtime gives the most training per CU for *our* models is not known
and must be measured, not assumed: a few minutes of the real training
workload on each candidate runtime, reported as samples per CU (Q-007).
Small models often cannot fill a large GPU, so the cheapest card may win.

Sources (accessed 2026-12-29):
[1] <https://colab.research.google.com/signup/pricing> ·
[2] <https://fastero.com/blog/colab-compute-units> ·
[3] <https://fastero.com/blog/google-colab-gpu> ·
[4] <https://www.investing.com/currencies/usd-vnd-historical-data>

## 5. Rules for paid runs

The only checklist for paid compute. Other files point here.

**Before the run**

1. Tests green at the commit to be run; the model overfits a tiny batch; the
   full pipeline has run end to end on the laptop at toy scale (INV-9).
2. Instruments the run relies on have passing validation tests (INV-5).
3. The experiment's `plan.md` states estimated hours and cost, a budget and
   a deadline (D-007).
4. If the run is estimated above 1 hour or above 10 compute units: the
   pre-flight efficiency gate has passed on the target runtime
   ([MONITORING_PLAN.md](MONITORING_PLAN.md) section 4). Shorter runs skip
   the gate.

**Buying**

5. Compute units are bought Pay As You Go, 100 at a time, just before the
   run that needs them; they expire after 90 days and cannot be refunded.
   This is the provisional default of D-004; the owner may switch to a month
   of Pro+ (Q-007).

**During**

6. Read the runtime's CU-per-hour rate in the Colab interface at the start
   of the session and write it in the ledger; published rates are unofficial
   and have been moving.
7. Checkpoint often; sessions can be pre-empted and resources are not
   guaranteed.
8. If a run is going to exceed its estimate by more than 50%, stop and
   re-plan rather than push on.

**After**

9. Stop the runtime when the job ends. Idle runtimes burn budget.
10. Add a ledger row the same day.

## 6. Money ledger

Hard cap: **2,000,000 VND**. Append-only.

Two kinds of row: a **purchase** (money leaves, CU arrive) and a **session**
(CU are burned). The cap applies to the "Paid (VND)" running total, taken
from the actual card charge.

| Date | Experiment | Event (GPU type, CU/h read in UI) | Hours | CU +/− | CU balance | Paid (VND) | Total paid (VND) | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| — | — | — | — | 0 | 0 | 0 | 0 | no paid compute yet |

## 7. Estimating before measuring

Most of the budget can be estimated on paper before any code runs, and should
be: an estimate costs nothing and catches plans that cannot fit. Estimates
here are meant to be right **within a factor of 2**. A decision that hinges
on less than a factor of 2 needs a measurement. Every estimate is later
compared with the measured value on the budget card; a ratio outside 0.5–2 is
a surprise to explain (INV-12).

### Rules of thumb

With `P` parameters outside embeddings, `T` tokens or board points
processed, `L` layers, `d` width, and the 2-FLOPs-per-multiply-add
convention:

```
transformer, one evaluation   F_eval ≈ 2·P·T  +  4·L·T²·d      (second term: attention, usually small at T ≈ 90)
  with cached history         F_eval ≈ 2·P·t  +  4·L·t·n·d     (t new tokens, n tokens of context)
convolution layer             F      ≈ 2·k²·C_in·C_out·H·W     (the board has H·W = 90 points)
residual tower                F_eval ≈ 3240·B·C²                (B blocks of two 3×3 convs, C channels)

per move                      F_move  ≈ evaluations_per_move × F_eval
training                      F_train ≈ 3 × F_eval × samples_seen
a match                       F_match ≈ games × plies_per_game × F_move
self-play data                F_data  ≈ games × plies_per_game × F_move
teacher-labelled data         CPU-hours ≈ positions × seconds_per_label / 3600 / cores

hours        ≈ FLOPs / (ceiling FLOP/s × utilization) / 3600
compute units ≈ hours × rate          VND ≈ compute units / 100 × pack price
```

`plies_per_game` and the Colab ceilings are `UNVERIFIED`, and the laptop's
are in section 4; until then use a stated assumption and carry it
through.

### Worked illustration

Not a decision — a hypothetical model, to show the method and the sizes
involved. Assumed (`UNVERIFIED`): 100 plies per game; an effective
1 TFLOP/s on a Colab T4 and 0.2 TFLOP/s on the laptop for a model this
small. The laptop figure has since been contradicted (A-002: 8 times
faster); the table keeps the arithmetic as it was done.

| Quantity | Estimate |
| --- | --- |
| board transformer, P = 5 M, T = 90 | `F_eval ≈ 2 × 5e6 × 90 ≈ 0.9 GFLOP` |
| pure policy, 1 evaluation per move | 0.9 GFLOP per move |
| tree search, 100 simulations per move | 90 GFLOP per move |
| training on 50 M samples | `3 × 0.9e9 × 5e7 ≈ 1.4e17 FLOPs` ≈ 37 h on the T4 ≈ 41 CU ≈ 107,000 VND |
| 1,500-game match, pure policy | `1,500 × 100 × 0.9e9 ≈ 1.4e14 FLOPs` ≈ 11 minutes on the laptop |
| the same match with 100 simulations | 100 times that ≈ 19 hours on the laptop |

Two things the arithmetic already shows: one training run of this size is
about 5% of the money, so the cap allows several candidates and seeds; and
search multiplies the cost of *evaluation*, which is what will limit how
heavy a tier can be.

## 8. Dataset quality

Data is part of the budget because it is bought with compute, and because
the same training FLOPs go further on better data. Every lot manifest
(`data/README.md`) reports these, and a recipe reports its yield:

| Aspect | Metric |
| --- | --- |
| Size | games, positions, unique positions, duplicate rate |
| Label source | teacher and its setting (nodes or depth per label); the teacher's Elo at that setting against our anchors |
| Label noise | on a sample: agreement of the teacher's move at this setting with its move at ten times the effort; spread of the value label |
| Coverage | positions by game phase; distinct openings; balance of win, draw and loss |
| Leakage | overlap with evaluation assets, which must be zero (INV-8) |
| Cost | CPU-hours in total and per position |
| **Yield** | the probe-set score and Elo a fixed small reference model reaches after a fixed number of training FLOPs on this dataset |

Yield is the operational definition of quality here: a dataset is better if
the same model, given the same training compute, plays better. The other
rows explain *why* one dataset yields more than another.
