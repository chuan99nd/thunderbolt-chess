# L-004 — A named tool is a guess until it has run on the target machine

**Situation.** Choosing profiling tools for the Mac and for Colab.

**Problem.** The first plan said "the framework's own profiler first" on
both platforms, written from memory.

**What we did.** Read the current documentation and ran checks on the
laptop.

**Result.** The framework profiler does not see the Apple GPU. GPU-side
timing there needs Instruments, which needs full Xcode, which is not
installed. Whether the NVIDIA profiler and CPU counters work on Colab is
still unknown. Deep profiling moved to CUDA, and the first Colab session
starts with an availability check.

**Lesson.** Before planning around a tool, run it where it will be used.

*2026-12-29 · half verified (laptop yes, Colab pending) ·
`docs/MONITORING_PLAN.md` step M9 · D-010*
