# Roadmap

Phases run in order. A phase ends only when its exit gate is met and recorded
in [STATE.md](STATE.md), and the decision index has been re-read against the
vision ([DECISIONS.md](DECISIONS.md), step 6). The order is deliberate: instruments before design,
design before spending, breadth before depth.

Status of each phase lives in `STATE.md`, not here.

## Phase 0 — Scaffold

Agent-friendly repo: guide, vision, invariants, methodology, templates.

**Exit gate:** integrity tests pass; the owner has reviewed the vision,
invariants and open questions.

## Phase 1 — Instruments

Everything needed to measure, none of which depends on the model design.
The framework is PyTorch (D-015), installed at the first step that needs it.
All of it runs on the laptop at zero cost.

- Monitor, built first because everything after it reports through it: run
  records, system sampler, the change verdict (baseline, prediction,
  guardrails), the pre-flight efficiency gate and the owner's dashboard.
  Contract in [MONITORING.md](MONITORING.md); build order M1–M8 in
  [MONITORING_PLAN.md](MONITORING_PLAN.md) section 7.
- Rules engine: board, move generation, game end, the declared repetition
  ruleset (Q-004).
- Arena: match runner, paired openings, budget enforcement, full game records.
- Frozen opening suite, versioned and hashed.
- Rating and statistics: Elo with pair-level intervals, round-robin fit,
  sample-size calculator.
- FLOP counter and benchmark harness.
- Anchor players: uniform-random mover at minimum (Q-006).

**Exit gate:** an instrument validation report (`R-001`) showing every test in
[METHODOLOGY.md](METHODOLOGY.md) section 3 passing, with the measured
`sigma_game` and draw rate replacing the `UNVERIFIED` assumptions; the
dashboard generated from those real runs; and one change taken through the
full predict–measure–verdict loop as a worked example.

## Phase 2 — Design

Done with the owner.

- Resolve the owner-decides questions in
  [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md): what "LLM" means here, budget
  tiers, data source.
- Write up candidate model designs, each with a block diagram and a FLOP
  breakdown, each fitted to the same budget tier.
- Data pipeline with a manifest and a frozen train/validation split.
- Pre-register the screening experiment, including its cost estimate.

**Exit gate:** screening `plan.md` committed and approved by the owner; data
pipeline and each candidate pass the INV-9 checklist on the laptop.

## Phase 3 — Screening

Train every candidate at the same small budget and play the tournament.

**Exit gate:** screening report with ratings, intervals, figures,
architecture diagrams and example games; the owner picks one to three
candidates.

## Phase 4 — Depth

For the chosen candidates:

- scaling curves: Elo against training budget and against inference budget;
- hardware optimization: precision, batching, compilation, memory layout,
  search/network balance — each change measured on both leaderboards;
- confirmation matches on fresh games.

**Exit gate:** a report per candidate plus a comparison at matched budgets.

## Phase 5 — Final report

One document: what was tried, what was learned about design and about
hardware, what the evidence does and does not support, and what the owner
would do next.
