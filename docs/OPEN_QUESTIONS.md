# Open questions

Things not yet known or decided. When one is resolved, move the answer to
[DECISIONS.md](DECISIONS.md) and mark it here as `resolved → D-nnn` (do not
delete it; the ID stays reserved).

"Owner decides" means an agent may research and recommend but must not settle
it alone.

| ID | Question | Who decides | Needed by |
| --- | --- | --- | --- |
| Q-001 | What does "LLM" mean for this project? | owner | Phase 2 |
| Q-002 | Numeric budget tiers (FLOPs per move, training FLOPs) | owner, on agent's proposal | Phase 2 |
| Q-003 | Source of training data | owner, on agent's proposal | Phase 2 |
| Q-004 | Xiangqi ruleset for repetition and adjudication | owner, on agent's proposal | Phase 1 (arena) |
| Q-005 | ML framework | agent proposes, owner confirms | Phase 2 |
| Q-006 | Anchor opponents beyond the random mover | agent proposes, owner confirms | Phase 1 |
| Q-007 | Which Colab runtime to use (pricing and menu: answered, see notes) | agent measures, owner confirms | before first paid run |
| Q-008 | How many training seeds per configuration the budget allows | agent proposes | Phase 2 |
| Q-009 | Install full Xcode (Instruments) on the laptop? (`macmon`: resolved → D-010, not installed) | owner | Phase 4, only if needed |

## Notes

### Q-001 — What "LLM" means here

The owner's brief says "an LLM that plays xiangqi". Readings, from narrow to
broad:

1. A **language-model-style** network: a decoder-only transformer trained on
   move sequences as tokens, predicting the next move.
2. Any **transformer** over a board or move representation, with policy and/or
   value outputs.
3. Any **neural** player (CNN, transformer, hybrid), with or without search.

A general-purpose pretrained text LLM prompted to play is assumed out of
scope: it cannot be trained within the budget and would not teach the
hardware lessons. Working assumption until the owner answers: reading 3 is
the candidate space, with reading 1 as one candidate family in the screening.

### Q-002 — Budget tiers

A tier is a set of caps, not one number (D-009): network FLOPs per move
(mean and maximum), training FLOPs, and the dataset or data budget. Needs
Phase 1 measurements first — device ceilings, plies per game — because the
cost of *evaluation* (a 1,500-game match at the tier) is what limits how
heavy a tier can be. Paper estimates in [COMPUTE.md](COMPUTE.md) section 7
narrow the range before then.

### Q-003 — Training data

Options: self-play from scratch; positions labelled by a strong engine
(distillation); human game records. They differ greatly in cost, in licence
terms and in what the experiment then measures. Engine labelling on the
laptop is probably the cheapest route to a usable signal (`UNVERIFIED`).

### Q-004 — Ruleset

Xiangqi repetition rules (perpetual check, perpetual chase) differ between
rule bodies and are intricate to implement in full. The arena needs one
written, testable rule: for example a simplified repetition rule plus a
move-limit draw. Whatever is chosen applies identically to all players and is
recorded as a known limitation.

### Q-005 — Framework

Input from the monitoring research (D-006): PyTorch runs the same code on
CUDA and on the Apple GPU and has the richest profiling tools, but its
profiler does not see the Apple GPU. A decision is still needed in Phase 2,
weighing this against Apple-native options.

### Q-006 — Anchors

A strong open-source engine run at a fixed, limited node count would give a
stable strength ladder. Pikafish is the obvious candidate; it is GPL-3
licensed (`UNVERIFIED`), so it would be used only as an external binary over
its protocol, never linked or copied into this code.

### Q-007 — Colab

Answered on 2026-12-29 and recorded in [COMPUTE.md](COMPUTE.md) section 4:
official prices, the 90-day expiry, and the cap converted to compute units
and GPU-hours; purchasing approach in D-004.

Still open:

- **Which runtime.** Measure samples per compute unit for our own training
  workload on T4, L4 and A100 (a few minutes each) once a candidate model
  exists.
- **Real burn rates.** Published rates are unofficial and were reported
  rising in late 2026; read them in the Colab interface.
- **Checkout total.** Tax and card markup for a Vietnamese account are
  unknown until the first purchase; record the actual charge in the ledger.
- **Pay As You Go or one month of Pro+.** Owner decides; trade-off in D-004.

### Q-009 — Tools on the laptop

`macmon`: the owner decided not to install it (D-010). The Mac sampler uses
built-in commands and has no GPU activity, power or temperature readings.

Xcode is **not required** by anything planned. It is listed only because
Apple's profiler, Instruments, ships inside full Xcode and not in the
Command Line Tools already installed. Instruments is the one way to see
per-operation timing on the Apple GPU and CPU cache-miss counters. Without
it the Mac still gives end-to-end timings, the step-time split, GPU
activity and memory, and the deep kernel-level work can be done on CUDA,
where the tools are better. Recommendation: do not install it unless Phase
4 hits a question on the Mac that only Instruments can answer. Installing software on the owner's machine is the owner's call.
