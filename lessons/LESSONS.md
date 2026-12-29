# Lessons

Short rules worth following next time, each traced to the event that taught
it. Rules in [README.md](README.md). A lesson that is never used is removed
at a phase gate, with a note saying so.

---

## L-001 — Estimate on paper before deferring to measurement

A factor-of-2 estimate takes minutes and can reveal which constraint binds.
Deferring every number "until it can be measured" hid one for a whole
planning round. *From:* S-001, C-004.

## L-002 — Read a counter's definition before trusting its name

Find the vendor's definition of a metric before building a check on it.
*From:* S-003.

## L-003 — Re-read the index immediately before appending

Decision, question and experiment IDs can be taken by another session
between reading and writing. Re-read the index right before adding an entry,
and again before committing. *From:* S-005.

## L-004 — Check the tool on the actual machine before planning around it

A plan that names a tool is a guess until the tool has been run where it
will be used. Verified so far only by absence: `xctrace` is not on the
laptop; whether `ncu` and CPU counters work on Colab is unknown.
*From:* S-002, and the checks behind D-010.

## L-005 — The process is ahead of the evidence

Phase 0 ends with thirteen invariants, about two thousand lines of rules,
and no measurement. Every threshold in them is provisional. Untested rules
can slow a one-person lab as easily as they protect it. At the Phase 1 gate,
list which rules were actually exercised and cut or relax the ones that were
not. *From:* the agent's own review of Phase 0; not prompted by a failure.
