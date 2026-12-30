# L-012 — The tree had moved since the catch-up read

**Situation.** A session read `STATE.md` at its start, spent some hours on
research with the owner, and was then asked to build the rating pipeline.
`STATE.md` as read listed rating as not built.

**Problem.** Another session in the same checkout had written
`rating.py`, its tests and D-027 five minutes earlier, uncommitted. The
plan to write the module was already on screen. A second Elo function is
what INV-10 forbids, and writing the file would have overwritten work in
progress.

**What we did.** The first command of the task was `git status`, run to
look at the arena; it listed the untracked `rating.py`. The session read
it, ran its tests instead of writing its own, and reported the one gap it
found: the simulation did not exercise correlation inside a pair.

**Result.** No duplicate. The gap became a test: with an opening effect
shared by the two games of a pair (spread 250 Elo), the pair-level
interval held the truth in 95.4% of 2,000 simulated matches of 200 pairs.

**Lesson.** The catch-up read is a snapshot. Run `git status` and re-read
`STATE.md` immediately before building anything, not only at the start
of the session; where sessions share a checkout, untracked files are the
only notice.

*2026-12-29 · caught by luck of command order, not by a rule · `tests/test_rating.py`*

*2026-12-30, again: two sessions edited DECISIONS.md at once and both took
D-044. A commit of the whole file carried the other session's unfinished
entry, and went in although a test failed, because the command did not stop
on it. Before committing a shared file, read its diff; chain the commit to
the tests with `&&`. (`9359744`)*
