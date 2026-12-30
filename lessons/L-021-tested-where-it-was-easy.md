# L-021 — The kernel was tested where it was easy

**Situation.** Our attention kernels matched PyTorch's gradient in every test
and were used for the first trainings.

**Problem.** A tuning run at learning rate 0.01 ended in numbers that are not
numbers. The obvious reading was "the rate is too high", and it would have
been written down as the result.

**What we did.** The loss had been normal until it broke, which is not how a
high rate usually fails. We replayed the run to its first bad step and
computed that one step with PyTorch's layers: finite. An empty place in the
last tile of the board overflowed when all scores of a row were very
negative.

**Result.** One line corrected; the same step is now closer to the exact
gradient than PyTorch's. The six long trainings had not started.

**Lesson.** Weights at the start are the easiest input a kernel will see.
Test it at the extremes training reaches, and on weights that were trained.
When a run fails with code of our own in it, compute the failing step with
the reference before blaming the setting.

*2026-12-30 · measured · [OPTIMIZATION.md](../docs/OPTIMIZATION.md) section 9*
