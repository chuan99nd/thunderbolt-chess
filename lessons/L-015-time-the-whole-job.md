# L-015 — The fault was assumed from a part; the whole job said otherwise

**Situation.** Training used 29% of the GPU. An exploratory split blamed,
among others, a loader taking 19 ms of a 350 ms step.

**Problem.** That split was taken while the laptop was swapping. A thread
that prepares batches ahead was predicted to give 7%.

**What we did.** Wrote down predictions and what must not change, then timed
the whole step with each change, alternating with the version before.

**Result.** The loader waited 1%, and the thread gave 0.3%. Splitting each
batch into passes of 256 gave 27%, as predicted, with the same gradient.
Two of three ideas were dropped and their code removed.

**Lesson.** Before building a fix for a part, measure on the whole job how
long it waits for that part: that share is the most the fix can give.

**Use again.** The procedure and script in
[OPTIMIZATION.md](../docs/OPTIMIZATION.md); the best pass size must be swept
again for another model, GPU or PyTorch version.

*2026-12-30 · measured · runs `20261230T063600447955-benchmark-fffed24`, `20261230T063745060548-benchmark-fffed24`, `20261230T064220464628-benchmark-3ef6f68`*
