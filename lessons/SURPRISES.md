# Surprises

Facts and results that contradicted a stated expectation. Rules in
[README.md](README.md). Each entry: what was expected and where that was
written, what was found, what changed. A result outside its predicted
interval (INV-12) belongs here once it is explained — or with "unexplained"
if it is not.

---

## S-001 — Evaluation, not training, limits how heavy a tier can be

- **Date:** 2026-12-29
- **Expected:** budget numbers could wait for Phase 1 measurements (Q-002 as
  first written); training would be the dominant cost.
- **Found:** a paper estimate for a 5 M-parameter model puts one 1,500-game
  match with 100 search simulations per move at about 19 hours on the laptop,
  against about 37 hours for a whole training run on a T4, and puts that
  training run at about 5% of the money.
- **Changed:** evaluation cost became a budget axis (D-009); tier choice must
  account for it.
- **Caveat:** the speeds used are assumptions, not measurements.

## S-002 — The framework profiler cannot see the Apple GPU

- **Date:** 2026-12-29
- **Expected:** "the framework's own profiler first" on both platforms
  (`docs/MONITORING.md` section 8 as first written).
- **Found:** `torch.profiler`'s activities do not include the Apple GPU
  (PyTorch 2.16 documentation). GPU-side timing on the Mac needs Instruments,
  which ships only with full Xcode.
- **Changed:** deep, kernel-level profiling is planned on CUDA; on the Mac
  the plan relies on end-to-end timing and the step-time split.

## S-003 — "GPU utilization" does not measure what its name says

- **Date:** 2026-12-29
- **Expected:** the agent's first metric catalog listed "device utilization"
  as the always-on signal of "whether the hardware is being used"; the
  owner's request likewise assumed counters that show efficiency directly.
- **Found:** NVML defines it as the share of time at least one kernel was
  running. A small kernel on a few SMs reads 100%.
- **Changed:** the glossary separates "GPU busy time" from "utilization";
  the gate judges efficiency from the step-time split, batch scaling and
  profiler counters.

## S-004 — Colab's prices are published, its real rates are not

- **Date:** 2026-12-29
- **Expected:** a pricing page would give GPU types and hourly rates.
- **Found:** the page gives the price of compute units only. GPU menu and
  burn rates are unpublished, vary, and were reported rising in late 2026
  with no announcement. One RTX-branded card exists (G4), for Pro+ only.
- **Changed:** the plan uses 600 units, reads the rate in the interface at
  each session, and logs it in the ledger.

## S-005 — A decision ID was taken while it was being used

- **Date:** 2026-12-29
- **Expected:** decision IDs are assigned by whoever appends next.
- **Found:** two sessions edited the decision log at once; the ID the agent
  was writing against (D-008) was taken by the other session's entry. It was
  noticed from a file-change notice, not from a test.
- **Changed:** the agent's entry became D-009. See L-003.
