# Experiment registry

One row per experiment, newest last. Every `EXP-*` folder must appear here
and every row must have a folder (checked by `tests/test_repo_integrity.py`).

The "Result" column states the measured outcome with its uncertainty, not an
opinion. Leave it empty until `report.md` exists.

| ID | Title | Kind | Status | Hypothesis (one line) | Result (with uncertainty) | Cost (VND) |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-001 | [The baseline pair](EXP-001-baseline-pair/plan.md): the control board transformer, plain and mirrored | confirmatory | running | Mirroring half the samples adds at least 20 Elo at equal training FLOPs; two seeds of the control differ by less than 20 Elo in 95% of cases | | |
