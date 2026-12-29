# Invariants

Rules that hold in every phase and every session. Owner-controlled: changing
one requires the owner's explicit approval and a new entry in
[DECISIONS.md](DECISIONS.md). IDs are stable and never reused.

If a task seems to require breaking an invariant, stop and raise it. Do not
work around it.

## INV-1 — North star

Every design choice, experiment and optimization is judged by playing strength
per unit of compute under the declared budgets ([COMPUTE.md](COMPUTE.md)). Work
that serves neither that nor the trustworthiness of its measurement is out of
scope.

## INV-2 — Evidence or it did not happen

Every claim in a report, in `STATE.md` or in a decision cites evidence of the
kind that fits it:

- a measured result — the experiment ID, the commit and the raw result file;
- a fact from outside — its source and the date it was read;
- an observation of our own machines — the command and the date.

Every measured quantity carries an uncertainty and a sample size. A statement
that has not been verified is tagged with the literal word `UNVERIFIED` until
it is.

## INV-3 — Plan before run

A confirmatory experiment's hypothesis, primary metric, comparison, budget,
sample size or stopping rule, and decision rule are committed in `plan.md`
before its first result exists. Deviations are recorded in the report, never
made silently. Exploratory runs are allowed but are labelled exploratory and
cannot support a claim.

## INV-4 — Matched budgets

A claim that one design, search method, training recipe or dataset is better
is made only at an equal, measured budget. Which budget axes must be equal
depends on the claim; the table is in [COMPUTE.md](COMPUTE.md) section 2. A
comparison at unequal budgets may be reported, labelled as such, and supports
no such claim.

## INV-5 — Validate the instrument before using it

The rules engine, the FLOP counter and the rating pipeline must each pass
known-answer tests before any number they produce is trusted, and again after
any change to them:

- rules engine: perft counts match an independent reference engine;
- FLOP counter: matches a hand calculation on a tiny model;
- rating pipeline: an A-versus-A match is statistically indistinguishable from
  0 Elo, and known simulated strengths are recovered within their intervals.

## INV-6 — Reproducible runs

Every run records: git commit (clean working tree), fully resolved config,
seeds, dataset manifest hash, hardware, and library versions. A result that
cannot be traced to these is not a result.

## INV-7 — Raw results are immutable

Raw results are append-only. A mistake is fixed by a new run plus an erratum,
never by editing or deleting. Negative and null results are kept and
registered like any other.

## INV-8 — Training and evaluation stay separate

Evaluation assets (opening suite, test positions, anchor opponents) are frozen,
versioned and hashed, and are never used for training or tuning. A candidate
chosen because it scored best is re-measured on fresh games before the number
is reported.

## INV-9 — Cheap before expensive

Before any paid run: tests pass, the model can overfit a tiny batch, the full
pipeline has run end to end on the laptop at toy scale, and the plan states a
cost estimate. Total paid spend never exceeds 2,000,000 VND, and every paid
session is logged in the ledger in [COMPUTE.md](COMPUTE.md).

## INV-10 — Small code

One implementation per concept. Experiment variants differ by config, not by
copied code. No placeholder modules, no speculative abstractions, no dead code
(git remembers). A new module arrives together with its first test.

One exception (D-037): the definition of a model version, in
`models/<name>/<version>/`, is a record and not a variant. Each version
carries its own code; a later version copies and changes it; a version with
registered weights is never edited. Everything a version does not define —
the interface, the training loop, data, the arena — keeps one implementation.

## INV-11 — English artifacts

Everything committed to the repo — code, comments, docs, reports, commit
messages — is in English.

## INV-12 — Observe every run, judge every change against a prediction

Every training, match and benchmark run writes its metrics and provenance to
a run record in the catalogued format ([MONITORING.md](MONITORING.md)). Every
change that claims an effect states, before it is measured, the predicted
effect and the guardrail metrics that must not get worse, and is then judged
against both. A change with no baseline, no prediction or no measurement is
not an improvement, whatever it looks like. "No quality loss" must be shown
as equivalence within a declared margin, not as a failure to see a
difference.

## INV-13 — One coherent direction

Every decision, the owner's included, is checked against the vision, these
invariants and the decision log before it takes effect
([DECISIONS.md](DECISIONS.md)). Decisions can change; they change explicitly,
by superseding the earlier one and updating everything that depended on it,
and from the top down — never by a silent exception underneath a higher-level
text. An agent that sees a conflict names it and asks; it neither complies
silently nor refuses silently.

## INV-14 — A failing test is explained and asked about, never edited to pass

When a test fails, the agent stops and tells the owner, in plain words:
what the test checks, why it failed, whether the code or the test is wrong
and how that is known, and what it proposes. It then waits for the owner's
answer. No test is changed so that it passes — not its expected value, its
tolerance, its input, nor by skipping, marking or deleting it — without
the owner's explicit approval of that change. This holds for tests written
in the same session too.
