# L-016 — A change that trained faster would have played slower

**Situation.** Another way to write attention, `baddbmm`, trained 4.1%
faster with the same gradient and FLOPs. It passed every check we had set.

**Problem.** The checks covered training only. The change sat in the
model's code, which also plays.

**What we did.** Timed an evaluation both ways before keeping it.

**Result.** Playing was 10% slower on the CPU and 15% on the GPU for one
position, 65% and 29% for 64. Dropped; a check of playing time was added to
the rule.

**Lesson.** List everything that runs the code being changed, and time each.
Equal FLOPs do not mean equal time, and the goal is strength per unit of
compute at play.

*2026-12-30 · measured, exploratory · [OPTIMIZATION.md](../docs/OPTIMIZATION.md) section 4*
