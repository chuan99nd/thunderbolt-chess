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

- **Compared:** which models / settings; what is held constant.
- **Budget tier:** inference and training budgets, identical across arms
  (INV-4).
- **Controls:** baseline, anchors, A/A check if the instrument changed.
- **Data:** dataset manifest ID and hash.
- **Evaluation assets:** opening suite version and hash (INV-8).
- **Seeds:** how many per arm, which ones.

## 4. Primary metric and analysis

- **Primary metric:** one metric, defined exactly.
- **Secondary metrics:** reported, but not used for the decision.
- **Analysis:** the exact procedure (see METHODOLOGY section 2), fixed now.
- **Sample size or stopping rule:** number of game pairs and why, or the
  sequential test with its error rates.

## 5. Decision rule

"If … then we conclude/do …; if … then …; otherwise inconclusive." Written
before the data exists.

## 6. Cost

- **Laptop time:**
- **Paid compute:** runtime type, estimated hours, estimated VND, remaining
  budget after this run.

## 7. Pre-flight checklist (INV-9)

- [ ] `uv run pytest` green at the commit to be run
- [ ] model overfits a tiny batch
- [ ] full pipeline ran end to end on the laptop at toy scale
- [ ] instruments used here have passing validation tests (INV-5)
- [ ] cost estimate above is filled in and within budget

## 8. Known risks and systematics

Which items from METHODOLOGY section 4 could bias this experiment, and how
each is controlled or measured.
