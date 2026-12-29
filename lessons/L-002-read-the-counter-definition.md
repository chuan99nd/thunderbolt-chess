# L-002 — Read a counter's definition before trusting its name

**Situation.** Planning how to tell whether a GPU is being used efficiently.

**Problem.** Both the owner's request and the agent's first metric list
treated "GPU utilization" as that signal.

**What we did.** Read the vendor's definition instead of the label.

**Result.** It is the share of time at least one kernel was running; a small
kernel on a few SMs reads 100%. It shows an idle GPU, never an efficient one.
The pre-flight gate now judges efficiency from the step-time split, batch
scaling and profiler counters, and the glossary separates "GPU busy time"
from "utilization".

**Lesson.** Look up what a metric measures before building a check on it.

*2026-12-29 · the fact is verified, the gate is untested ·
`docs/MONITORING_PLAN.md` section 2*
