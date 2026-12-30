# Hypotheses and assumptions: an index

Where to find everything this project believes and has not settled. **This
file is an index, never the source** (D-040). It holds no predicted number,
no status and no result, because each has a home:

| What | Source of truth |
| --- | --- |
| what was expected when a choice was made, and why | the `D-nnn` entry |
| the hypothesis under test, its sample size and decision rule | the experiment's `plan.md` |
| the measurements | the experiment's raw results |
| the verdict | the experiment's `report.md` |

If a row disagrees with its source, the row is wrong. The last column says
how far a row has come: `—` means no test is planned; an experiment's
status and result are in its [REGISTRY.md](../experiments/REGISTRY.md) row;
a check done outside an experiment is linked directly.

**Adding a row.** A new prediction, or an assumption that a plan rests on,
gets a row in the same commit. IDs are never reused and rows are never
deleted. Outside facts quoted from papers are not listed; they keep their
`UNVERIFIED` tag where they are cited.

## Hypotheses

Claims about what makes a player stronger or cheaper.

| ID | About | Source | Tested by |
| --- | --- | --- | --- |
| H-001 | Mirroring training samples left to right | [EXP-001 plan](../experiments/EXP-001-baseline-pair/plan.md), section 2 | EXP-001 |
| H-002 | Spread between seeds of the control | [EXP-001 plan](../experiments/EXP-001-baseline-pair/plan.md), section 2 | EXP-001 |
| H-003 | The control's size is enough to learn the game | [D-032](DECISIONS.md) | EXP-001 |
| H-004 | The control is short of capacity, not of data | [EXP-001 plan](../experiments/EXP-001-baseline-pair/plan.md), section 5 | EXP-001 |
| H-005 | Value trained on the teacher's score against the game's result | [D-031](DECISIONS.md) | — |
| H-006 | Policy trained on the teacher's candidates against the move played | [D-035](DECISIONS.md) | — |
| H-007 | Position encoding against other changes to the block | [D-034](DECISIONS.md) | — |
| H-008 | The control against the Lc0 recipe | [D-034](DECISIONS.md) | — |
| H-009 | What leaving out past positions and counters costs | [D-036](DECISIONS.md) | — |
| H-010 | Colour symmetry built in against learned | [D-030](DECISIONS.md) | — |
| H-011 | Move-sequence decoder against board transformer | [D-022](DECISIONS.md) | — |
| H-012 | NNUE with alpha-beta against the transformers | [D-022](DECISIONS.md) | — |
| H-013 | Gains measured without search carry over to play with search | [Q-015](OPEN_QUESTIONS.md) | — |

## Assumptions

What plans, estimates and instruments rest on. If one is wrong, work built
on it has to be redone.

| ID | About | Source | Tested by |
| --- | --- | --- | --- |
| A-001 | `sigma_game` and the game counts that follow from it | [METHODOLOGY.md](METHODOLOGY.md) section 2 | — |
| A-002 | Plies per game and effective FLOP/s in cost estimates | [COMPUTE.md](COMPUTE.md) section 7 | — |
| A-003 | Cost of the EXP-001 runs on the laptop | [EXP-001 plan](../experiments/EXP-001-baseline-pair/plan.md), sections 3 and 7 | — |
| A-004 | Colab burn rates, tax and card markup | [COMPUTE.md](COMPUTE.md) section 4, [Q-007](OPEN_QUESTIONS.md) | — |
| A-005 | `ncu` and CPU hardware counters on Colab | [MONITORING_PLAN.md](MONITORING_PLAN.md) section 7, step M9 | — |
| A-006 | A C compiler on Colab | [D-019](DECISIONS.md) | — |
| A-007 | Move generation is a material share of the cost of play | [D-021](DECISIONS.md) | — |
| A-008 | Which federation's chase rules the reference follows | [D-020](DECISIONS.md) | — |
| A-009 | Engine labelling as the cheapest data route | [Q-003](OPEN_QUESTIONS.md) | — |
| A-010 | Proxy metrics follow Elo | [METHODOLOGY.md](METHODOLOGY.md) section 6 | — |
| A-011 | The floor of the policy and value losses | [METHODOLOGY.md](METHODOLOGY.md) section 9 | — |
| A-012 | Perft depth 5 from the start position | [GLOSSARY.md](GLOSSARY.md) | — |
| A-013 | Training on the teacher's positions serves the model in its own | [Q-014](OPEN_QUESTIONS.md) | — |
