# EXP-nnn — Title

- **Kind:** confirmatory | exploratory
- **Author / date:**
- **Plan committed at:** (commit hash, filled in right after committing this file)

## 1. Question and decision

What do we want to know, and which decision will the answer inform? How does
it serve the north star (INV-1)?

## 2. Hypothesis

A statement that the result can contradict. State the expected direction and
the smallest effect that matters (for example "A is at least 30 Elo stronger
than B at tier T").

## 3. Design

- **Factors changed:** exactly what differs between the arms.
- **Factors held equal:** code commit, model config, training config, data
  recipe, seeds, budget tier, inference settings, evaluation assets — list
  each with its ID or hash. Anything not listed as changed must be equal.
- **Budget tier:** inference and training budgets, identical across arms
  (INV-4). State which row of "what must be equal for which claim"
  (docs/COMPUTE.md section 2) this comparison is.
- **Budget card per arm:** the estimated column filled in now, from the
  rules of thumb in docs/COMPUTE.md section 7; evaluation cost included.
- **Controls:** baseline, anchors, A/A check if the instrument changed.
- **Data:** recipe ID and hash, and the lots it draws on (data/README.md).
- **Evaluation assets:** opening suite version and hash (INV-8).
- **Seeds:** how many per arm, which ones.

## 4. Primary metric and analysis

- **Primary metric:** one metric, defined exactly.
- **Secondary metrics:** reported, but not used for the decision.
- **Analysis:** the exact procedure (see METHODOLOGY section 2), fixed now.
- **Sample size or stopping rule:** number of game pairs and why, or the
  sequential test with its error rates.

## 5. Baseline and predictions (INV-12)

- **Baseline run:** ID and commit of what this is compared with.
- **Reasoning:** why the change should have the predicted effect.

| Metric | Role | Baseline | Predicted | Smallest effect that matters / margin |
| --- | --- | --- | --- | --- |
| | primary | | | |
| | guardrail | | | |

## 6. Decision rule

"If … then we conclude/do …; if … then …; otherwise inconclusive." Written
before the data exists.

## 7. Cost

- **Laptop time:**
- **Paid compute:** runtime type, estimated hours, estimated VND, remaining
  budget after this run.
- **Deadline:** wall-clock hours from first start to last finish (D-007).

## 8. Pre-flight checklist (INV-9)

- [ ] `uv run pytest` green at the commit to be run
- [ ] model overfits a tiny batch
- [ ] full pipeline ran end to end on the laptop at toy scale
- [ ] instruments used here have passing validation tests (INV-5)
- [ ] cost estimate above is filled in and within budget
- [ ] long (over 1 hour) or paid run: pre-flight efficiency gate passed on
      the target runtime, output committed in `results/`
      (docs/MONITORING_PLAN.md section 4)

## 9. Known risks and systematics

Which items from METHODOLOGY section 4 could bias this experiment, and how
each is controlled or measured.
