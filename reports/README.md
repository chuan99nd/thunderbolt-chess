# reports/

Cross-experiment syntheses written for the owner: the documents decisions are
made from (instrument validation, candidate screening, deep dives, the final
report). A single experiment's analysis belongs in its own
`experiments/EXP-*/report.md`; a report here draws on one or more of those.

## Layout

```
reports/
  R-001-short-slug/
    report.md        the document
    figures/         generated figures
    make_figures.py  regenerates every figure from experiments/*/results
```

Create a report folder when there is something to report; no empty folders.

## What a report contains

1. **Summary for the owner** — the decision asked for, the recommendation, and
   the confidence, in under ten lines.
2. **What was compared** — each model with a block diagram (Mermaid, or a
   scripted figure) and a table of parameters and FLOPs per block.
3. **Method** — budget tier, match protocol, sample sizes; link to the
   pre-registered plans.
4. **Results** — ratings with intervals; strength against compute on both
   leaderboards ([docs/COMPUTE.md](../docs/COMPUTE.md)).
5. **Examples** — positions and game fragments that show how the models
   differ.
6. **Threats to validity** — systematics checked, what remains unchecked.
7. **Decision brief** — when the report asks the owner to decide: options,
   costs, recommendation, and the consistency check against the vision,
   invariants and earlier decisions, in the format given in
   [docs/DECISIONS.md](../docs/DECISIONS.md).

The owner's live view between reports is the generated dashboard described in
[docs/MONITORING.md](../docs/MONITORING.md) section 7.

## Rules

- No number without a source: experiment ID, commit, raw file (INV-2).
- No figure without a script: `make_figures.py` must rebuild all of them from
  raw results. Error bars on every measured quantity; `n` stated.
- A report never contains a result that is not in some experiment's
  `results/`.
- The owner chooses; the report recommends. State the alternatives fairly.
- Published reports are not rewritten. Corrections are appended as errata.
