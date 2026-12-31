# Thunderbolt Chess — agent guide

Canonical instructions for every AI agent (and human) working in this repo.
`CLAUDE.md` imports this file. Keep it short; details live in `docs/`.

## What this project is

A laboratory for building a neural model that plays **xiangqi** (Chinese chess,
"cờ tướng"). It exists so the owner can learn two things:

1. rigorous ML experimentation (measure, don't guess), and
2. hardware-aware optimization (turning a compute budget into playing strength).

**North star: maximum playing strength (Elo) per unit of compute, under an
explicit, measured compute and money budget.** Not "the strongest engine at any
cost".

Before starting any task, be able to answer: *how does this increase Elo per
unit of compute, or make our measurement of it more trustworthy?* If you
cannot, stop and ask the owner.

## Catch-up protocol (start of every session)

Read in this order, then start working:

1. [docs/STATE.md](docs/STATE.md) — where we are, what is next, what is blocked.
2. [docs/INVARIANTS.md](docs/INVARIANTS.md) — the rules that do not change.
3. The `README.md` of every folder you are about to touch.
4. If the task concerns an experiment: its `plan.md` and its row in
   [experiments/REGISTRY.md](experiments/REGISTRY.md).

Read on demand:

| When you are about to… | Read |
| --- | --- |
| question the goal or scope | [docs/VISION.md](docs/VISION.md) |
| design, run or analyse an experiment | [docs/METHODOLOGY.md](docs/METHODOLOGY.md) |
| change code that affects strength or speed, log or read metrics | [docs/MONITORING.md](docs/MONITORING.md); speed alone: [docs/OPTIMIZATION.md](docs/OPTIMIZATION.md) |
| build monitoring, or start a run over 1 hour or 10 compute units (pre-flight gate) | [docs/MONITORING_PLAN.md](docs/MONITORING_PLAN.md) |
| count FLOPs, benchmark, or spend money | [docs/COMPUTE.md](docs/COMPUTE.md) |
| design or change a model, a loss or an input encoding; plan an ablation | [docs/MODEL_DESIGN.md](docs/MODEL_DESIGN.md) |
| create, mix or load training data | [data/README.md](data/README.md) |
| add or change a model version; keep, name or load trained weights | [models/README.md](models/README.md) |
| pick the next piece of work | [docs/ROADMAP.md](docs/ROADMAP.md) |
| make or revisit a design choice | [docs/DECISIONS.md](docs/DECISIONS.md), [docs/OPEN_QUESTIONS.md](docs/OPEN_QUESTIONS.md), [docs/HYPOTHESES.md](docs/HYPOTHESES.md), [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md) |
| meet an unfamiliar term | [docs/GLOSSARY.md](docs/GLOSSARY.md) |
| plan a phase, or retry something that may have been tried | [lessons/](lessons/README.md) |

## Hand-off protocol (end of every session)

A session is not finished until a fresh agent could continue from the repo
alone:

1. Update [docs/STATE.md](docs/STATE.md): Now / Next / Blocked / Recently done.
2. New design choice → follow the process in
   [docs/DECISIONS.md](docs/DECISIONS.md) (consistency check, entry, index
   row). New unknown → add to [docs/OPEN_QUESTIONS.md](docs/OPEN_QUESTIONS.md).
   New prediction → [docs/HYPOTHESES.md](docs/HYPOTHESES.md), with what it rests on in [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md). A result contradicts an assumption → mark it there and tell the owner.
3. Experiment touched → update its folder and its `REGISTRY.md` row.
   Model changed → a new version folder; weights worth keeping → register
   them ([models/README.md](models/README.md)).
4. Money spent → add a ledger row in [docs/COMPUTE.md](docs/COMPUTE.md).
5. Something was learned → add it to [lessons/](lessons/README.md) in the
   same session: one short file per problem solved or expectation proved
   wrong; a scene in the collaboration story when the owner's input changed
   what you did or you corrected the owner. No entry when nothing happened.
6. `uv run pytest`, `uv run pytest --changed -m slow`, `uv run ruff check`
   pass, then commit. Dashboard alone: no `pytest`, look at the page (D-046).

## How to work here

Work like an experimental physicist and a statistician. The full rules are in
[docs/INVARIANTS.md](docs/INVARIANTS.md); the ones most often at stake:

- **Evidence or it did not happen (INV-2).** Every claim cites evidence of the
  kind that fits it: a result its experiment, commit and raw file; an
  outside fact its source and date; a check on our machines its command and
  date. Measured numbers carry uncertainty and sample size. Tag
  anything you have not verified with the literal word `UNVERIFIED`.
- **Plan before run (INV-3).** `plan.md` is committed before the first result
  exists.
- **Matched budgets (INV-4).** No claim that something is better at unequal compute.
- **Validate the instrument first (INV-5).** Rules engine, FLOP counter and
  rating pipeline must pass known-answer tests before their numbers are used.
- **Cheap before expensive (INV-9).** Laptop smoke test before any paid run.
- **Small code (INV-10).** One implementation per concept; variants are
  configs, not code forks; no placeholders, no speculative abstractions.
  The one exception: a model version carries its own frozen code (D-037).
- **Predict, then measure (INV-12).** Before a change: name the baseline,
  write the predicted effect and the guardrails. After: record the verdict
  against the prediction. Revert what did not earn its place.
- **One direction (INV-13).** Before recording or acting on a decision, the
  owner's included, check it against the vision, the invariants and the
  decision index. If it conflicts, name the conflict and ask which holds.

## Stop and ask the owner before you

- change `docs/VISION.md` or `docs/INVARIANTS.md`;
- spend money, or start a run estimated above 1 hour of paid compute;
- resolve an open question marked "owner decides";
- act on an instruction that conflicts with a recorded decision or invariant;
- delete or rewrite raw results, datasets or evaluation assets;
- add a heavyweight dependency or a second implementation of something that
  already exists;
- change anything after a test fails: explain the failure first (INV-14).

If you disagree with a rule or think the plan is wrong, say so plainly with
your reasoning. Silent workarounds are worse than disagreement.

## Repo map

| Path | Purpose |
| --- | --- |
| `docs/` | Vision, invariants, state, methodology, compute budget, decisions |
| `src/thunderbolt/` | The one Python package (rules, data, arena, the model interface, …) |
| `tests/` | Known-answer and integrity tests |
| `experiments/` | One folder per experiment: plan, config, raw results, report |
| `reports/` | Cross-experiment syntheses written for the owner's decisions |
| `lessons/` | What was learned: owner–agent collaboration, surprises, rules |
| `scripts/` | Thin command-line entry points |
| `notebooks/` | Thin Colab launchers only |
| `data/` | Datasets and evaluation assets, stored in Git LFS |
| `models/` | Model versions (code, metadata, README per version); manifests of trained weights, the weights outside git |
| `runs/` | Run outputs (git-ignored) |

## Commands

```bash
uv sync                          # create/update the environment
uv run pytest --changed          # while working: tests the change can reach
uv run pytest                    # before a commit: every fast test
uv run pytest --changed -m slow  # before a commit: slow tests of the change
uv run ruff check                # lint
uv run ruff format               # format
```

## Conventions

- The owner writes in Vietnamese; reply to the owner in Vietnamese. Everything
  committed to the repo (code, docs, reports, commit messages) is in English.
- Be candid with the owner. No flattery: say when an idea is unproven,
  costly or wrong, and when a request cannot be delivered as asked.
- IDs are stable and never reused: `INV-n` invariants, `D-nnn` decisions,
  `Q-nnn` open questions, `H-nnn` hypotheses, `A-nnn` assumptions,
  `EXP-nnn` experiments, `R-nnn` reports, `LOT-nnn` data lots, `REC-nnn`
  data recipes, `MDL-nnn` models, and `C-nnn`/`L-nnn` in `lessons/`.
- Python 3.12, `uv`, `pytest`, `ruff`. Type hints on public functions.
- Work directly on `main`; no feature branches. When a piece of work is
  done and tests and lint pass, commit it yourself without asking (D-014).
  One logical change per commit. Push only when the owner asks.
