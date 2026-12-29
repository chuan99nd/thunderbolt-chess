# L-001 — Estimate on paper before waiting to measure

**Situation.** Setting the compute budget, before any code existed.

**Problem.** The agent deferred every number until it could be measured. A
whole planning round passed with no idea which cost would bind.

**What we did.** At the owner's push, estimated a hypothetical 5 M-parameter
model with rules of thumb good to a factor of 2.

**Result.** Minutes of arithmetic showed that one 1,500-game match with
search (about 19 hours on the laptop) rivals a whole training run (about 37
hours on a T4), and that the run costs about 5% of the money. Evaluation
cost became a budget axis (D-009). The speeds used are still assumptions.

**Lesson.** A factor-of-2 estimate costs minutes and shows which constraint
binds. Measure only when the decision hinges on less than that.

*2026-12-29 · partly proven · `docs/COMPUTE.md` section 7 · C-004*
