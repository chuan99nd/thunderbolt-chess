# L-014 — An assumed speed shaped a plan that two minutes could have checked

**Situation.** EXP-001 was planned before the model existed. Its cost, 110
hours of laptop time, came from an assumed 0.2 TFLOP/s.

**Problem.** The assumption was marked `UNVERIFIED` and then used: it
weighed against more seeds and a larger model (D-032). Once the model was
built, nobody went back to measure it.

**What we did.** The owner asked for assumptions to be checked strictly.
Each got a criterion first; the ones that needed no training were run.

**Result.** 1.59 TFLOP/s, 8 times the assumption: about 14 hours, not 110.
A short run, without the legal-move mask or hours of heat.

**Lesson.** A tag does not check anything. When the thing an assumption
waits for exists, measure it before the next choice leans on it.

*2026-12-30 · measured once · A-002, run `20261230T042358919724-benchmark-65a3d79`*
