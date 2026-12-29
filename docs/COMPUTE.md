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

## 2. The budgets

| Budget | Unit | What it bounds |
| --- | --- | --- |
| Inference | FLOPs per move | all model evaluations spent choosing one move, **including search** |
| Training | total training FLOPs | every optimizer step of a training run |
| Data generation | CPU-hours / GPU-hours | producing training data (logged, reported next to training) |
| Money | VND | all paid compute, hard cap 2,000,000 VND (INV-9) |
| Wall-clock | ms per move | measured on reference hardware, see section 3 |

Numeric tiers for the inference and training budgets are **not yet set**
(open question Q-002). They are fixed in Phase 2, before screening, and
recorded in [DECISIONS.md](DECISIONS.md). Once a tier is used by a registered
experiment its definition does not change; a new tier gets a new name.

Because the inference budget counts search, a small network that searches
many positions and a large network that evaluates one position compete on
equal terms. That trade-off is one of the things this lab is for.

## 3. Two leaderboards

| Leaderboard | Budget | What it isolates |
| --- | --- | --- |
| Theoretical efficiency | Elo at fixed FLOPs per move | design quality, hardware-independent |
| Realized efficiency | Elo at fixed ms per move on reference hardware | design + implementation + hardware fit |

The gap between them is the hardware-optimization opportunity. Summarise it as

```
utilization = (FLOPs per move / seconds per move) / peak FLOP/s of the device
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
| Peak FLOP/s (CPU, GPU) | not yet measured |

Used for: rules engine, data generation, smoke tests, small training runs,
arena matches, and as the **primary reference inference device** (D-002).

### Paid compute: Google Colab

Used for training runs that do not fit the laptop. GPU types on offer, their
prices and their peak FLOP/s are `UNVERIFIED` and must be checked on the
Colab pricing page before the first paid session (Q-007). Note: the owner
mentioned RTX 40/50 cards; Colab's menu has historically been datacenter GPUs
(T4, L4, A100 class), `UNVERIFIED` for the current menu.

## 5. Rules for paid runs

1. INV-9 checklist passed: tests green, tiny-batch overfit, laptop smoke run.
2. The experiment's `plan.md` states estimated hours and cost.
3. Checkpoint often; Colab sessions can be pre-empted.
4. Stop the runtime when the job ends. Idle runtimes burn budget.
5. Add a ledger row the same day.
6. If a run is going to exceed its estimate by more than 50%, stop and
   re-plan rather than push on.

## 6. Money ledger

Hard cap: **2,000,000 VND**. Append-only.

| Date | Experiment | Runtime (GPU type) | Hours | Cost (VND) | Running total (VND) | Note |
| --- | --- | --- | --- | --- | --- | --- |
| — | — | — | — | 0 | 0 | no paid compute yet |
