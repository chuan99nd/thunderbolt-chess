# Collaboration log

What owner and agent each added that the other's work lacked. Rules in
[README.md](README.md). Baseline for "before": commit `f8a8908`, the scaffold
the agent wrote from the first brief alone.

## Standing assessment

Updated at each phase gate and whenever a status changes.

**2026-12-29 (Phase 0).** No measurement exists yet. Every owner contribution
so far changed a plan, not a result, so none is proven. The only one with a
visible effect is C-004, whose paper estimate changed how budget tiers will
be chosen — and that estimate rests on unverified assumptions. The agent's
contributions so far are checked facts that corrected the brief (C-007,
C-008). Honest summary: the owner has supplied direction and constraints the
agent did not generate; whether they make the project better or only heavier
is not yet known.

| Direction | Entries | Proven | Partly | Unproven |
| --- | --- | --- | --- | --- |
| owner → agent | C-001 … C-006 | 0 | 1 (C-004) | 5 |
| agent → owner | C-007, C-008 | 2 (verified facts) | 0 | 0 |
| tension / not delivered | C-009 | — | — | — |

---

## C-001 — Monitoring judged against the agent's own prediction

- **Date:** 2026-12-29 · **Direction:** owner → agent
- **Input:** store comprehensive training and inference metrics so an agent
  can tell whether a change made things better or worse *against what it
  expected*, and give the owner a view to decide from.
- **Before:** INV-2 (evidence) and INV-3 (plan before run, for confirmatory
  experiments). No metric catalog, no run-record format, no rule for small
  changes, no owner dashboard.
- **Would the agent have done it alone?** Partly. Logging would have appeared
  in Phase 1 because training needs it. Predicting the effect of *every*
  change beforehand, tracking how often predictions hold, and making that an
  invariant: no.
- **Result:** INV-12, `docs/MONITORING.md`, prediction tables in the
  experiment templates.
- **Status:** unproven. No run exists.
- **Cost:** two documents, one invariant, extra ceremony on every change.

## C-002 — The owner's own decisions are checked for conflicts

- **Date:** 2026-12-29 · **Direction:** owner → agent
- **Input:** decisions may change, but must be checked against earlier ones
  so the direction stays coherent.
- **Before:** an append-only decision log with a "supersede" status. No
  index, no consistency check, nothing that applied to the owner's
  instructions.
- **Would the agent have done it alone?** No. The agent's default is to carry
  out the owner's latest instruction.
- **Result:** INV-13, the process and index in `docs/DECISIONS.md`, a test.
- **Status:** unproven. Used for D-006 to D-010; D-010 was handled as a
  narrowing of D-006 with five documents updated together, instead of a
  stray note. It has not yet met a real conflict.
- **Cost:** a consistency line and an index row per decision.

## C-003 — Look for resource bottlenecks before the expensive run

- **Date:** 2026-12-29 · **Direction:** owner → agent
- **Input:** check memory, CPU, SM, caches, bandwidth for efficient use and
  bottlenecks before long training or costly hardware.
- **Before:** INV-9 (smoke test, tiny-batch overfit, cost estimate) and a
  utilization formula. Hardware profiling was placed in Phase 4 — after the
  screening budget would have been spent.
- **Would the agent have done it alone?** Partly. The ingredients existed;
  the ordering (a gate before the first paid run) and the bottleneck
  classification did not.
- **Agent's correction to the idea:** several of the named counters cannot be
  read the way the request assumed. SM, GPU cache and bandwidth counters
  exist only through a profiler on CUDA; CPU cache counters may be
  unavailable on both machines; "GPU utilization" measures busy time, not
  efficiency. The gate therefore rests mainly on a step-time split and a
  batch sweep.
- **Result:** the pre-flight gate in `docs/MONITORING_PLAN.md` section 4.
- **Status:** unproven. Its thresholds are guesses.
- **Cost:** up to 10 minutes of paid time per protected run; one planning
  document.

## C-004 — The budget has many factors; estimate them now

- **Date:** 2026-12-29 · **Direction:** owner → agent
- **Input:** the compute budget includes dataset quality, training and
  inference FLOPs, and the steps of search before a move; these can be
  estimated without exact accounting.
- **Before:** five budget lines in `docs/COMPUTE.md`, and in Q-002 the
  sentence "Proposal to be written with numbers, not guessed now". The agent
  had chosen to defer every number to Phase 1.
- **Would the agent have done it alone?** On estimating early: no — it had
  decided the opposite. On the axes: partly; inference with search, training
  and data hours were there, dataset quality was not.
- **Agent's additions:** tuning overhead, prior knowledge, evaluation cost,
  and the table of what must be equal for which claim.
- **Result:** D-009, `docs/COMPUTE.md` sections 2, 7 and 8.
- **Status:** partly proven. The first paper estimate showed that one match
  with search (about 19 hours) costs as much time as a training run (about
  37 hours), and that a training run is about 5% of the cap. Both change how
  tiers will be set. Caveat: the estimate uses assumed speeds.
- **Cost:** a budget card to fill in for every model.

## C-005 — Time is a constraint beside money

- **Date:** 2026-12-29 · **Direction:** owner → agent
- **Input:** money matters, and so does time.
- **Before:** a VND cap only. "Fast" was a word in the vision with no rule.
- **Would the agent have done it alone?** No. With only a money cap, the
  cheapest GPU always wins on paper.
- **Result:** D-007; a deadline field in every plan.
- **Status:** unproven.

## C-006 — A serving job description as a metric reference

- **Date:** 2026-12-29 · **Direction:** owner → agent
- **Input:** a job description for LLM inference optimization, offered as a
  reference for monitoring and profiling.
- **Before:** latency in ms per move and a utilization formula.
- **Would the agent have done it alone?** Mostly yes for percentiles and
  throughput. The mapping to time-to-first and time-per-evaluation, the
  roofline framing, and quality-after-optimization as a guardrail came from
  the reference.
- **Status:** unproven; a small contribution.

## C-007 — Colab facts that contradicted the brief

- **Date:** 2026-12-29 · **Direction:** agent → owner
- **Input:** the brief assumed RTX 40/50 cards on Colab. The agent flagged
  this as doubtful, then verified: no consumer RTX card on the menu; compute
  units expire after 90 days; burn rates are unofficial and rising.
- **Evidence:** `docs/COMPUTE.md` section 4 and its sources.
- **Effect:** the laptop became the reference device (D-002); units are
  bought 100 at a time (D-004); the budget is planned at 600 units.
- **Status:** verified fact.

## C-008 — Two ambiguous terms in the brief

- **Date:** 2026-12-29 · **Direction:** agent → owner
- **Input:** "LLM" and "GFLOPs" each had more than one reading. A
  general-purpose text LLM cannot be trained in this budget; "GFLOPs" can
  mean a count or a rate. The agent fixed the second (a count, search
  included) and raised the first as Q-001.
- **Status:** the FLOP definition is in force; Q-001 is still unanswered by
  the owner, so the candidate space is still an assumption.

## C-009 — Wanted visibility, declined tool

- **Date:** 2026-12-29 · **Direction:** tension between two owner wishes
- **What happened:** the owner asked for resource-level monitoring (C-003),
  then decided not to install `macmon` (D-010), the only sudoless source of
  GPU activity, power and temperature on the Mac. Separately, the CPU cache
  counters the owner named cannot be read with the tools available.
- **Effect:** on the Mac, GPU use and throttling are inferred, not measured;
  energy per move cannot be reported there. Stated in D-010.
- **Status:** accepted trade-off. Whether inference is good enough will show
  in Phase 1, step M6.
