# L-020 — What was built was not what had been measured

**Situation.** A trial version of faster linear layers gained 5% on the
network. It was rewritten shorter for the repo, with 4.5% predicted.

**Problem.** The step gained 3.4%, with an interval of 0.3 points. That is
still a gain and above the keep line, so it could have been filed as "close
enough".

**What we did.** Asked what differed from the trial. The trial had its own
backward pass; the short version left it to autograd, which read a
transposed copy of the weight against its order in memory. We wrote the
prediction for the correction, 5%, then made it.

**Result.** 5.5% [5.3, 5.6], with the same gradient.

**Lesson.** A miss smaller than the effect is still a miss: ask what was
built differently from what was measured. And a trick in the forward pass is
differentiated along with it, so time the backward pass too.

*2026-12-30 · measured · [OPTIMIZATION.md](../docs/OPTIMIZATION.md) section 4*
