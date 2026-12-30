# EXP-nnn — Title: report

- **Status:** done | invalidated | abandoned
- **Run at commit:** · **Dates:** · **Hardware:**
- **Raw results:** `results/…` (list files with SHA-256)

## Summary

Three sentences at most: claim → evidence → uncertainty. Then the decision
the plan's rule produces.

## Factor check

The compare tool's diff of the arms' factors, set against the plan's
declared diff. An undeclared difference is a confound: name it, and say
whether the result survives it.

## Deviations from the plan

Everything that differed from `plan.md`, and its likely effect. Write "None"
only if that is true.

## Results

Primary metric first, with 95% interval and `n`. Then secondary metrics.
Each figure and table names the script that produced it.

## Outcome against prediction (INV-12)

| Metric | Role | Baseline | Predicted | Measured (95% interval, n) | Verdict | Against prediction |
| --- | --- | --- | --- | --- | --- | --- |
| | primary | | | | improved / regressed / equivalent / inconclusive | as / better / worse than predicted |
| | guardrail | | | | | |

- **Overall:** accepted | reverted | left off by default.
- **Surprises:** anything outside its predicted interval, and the
  explanation. No explanation yet → say so; do not build on it.

## Checks

- Instrument checks run (A/A, anchors) and their outcome.
- Systematics examined (METHODOLOGY section 4) and what was found.
- Anything surprising, and whether it was explained.
- Assumptions this result contradicts: marked `fails` in
  `docs/ASSUMPTIONS.md`, with a row under Conflicts, and raised with the
  owner. "None" only after comparing.

## Examples

Concrete illustrations: positions, moves chosen, a short game fragment.

## Interpretation and limits

What the result does and does not support. What would change the conclusion.
Post-hoc observations go here, labelled as post-hoc.

## Cost

Actual laptop time and paid compute against the estimate; ledger row added.
The budget card per arm with its measured column, and measured ÷ estimated
for each field; any ratio outside 0.5–2 is explained.

## Errata

Append-only. Date, what was wrong, which run supersedes it.
