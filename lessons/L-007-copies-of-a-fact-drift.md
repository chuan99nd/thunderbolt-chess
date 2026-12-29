# L-007 — A fact written in five places goes stale in one

**Situation.** Two decisions changed facts on the same day: `data/` moved
into Git LFS, and `macmon` was declined.

**Problem.** Each fact was stated in four or five files. Both times the
update missed one copy. One stale line told agents that `data/` is
git-ignored — in a repo where anything placed there gets committed.

**What we did.** Kept each fact in one place and replaced the copies with
links. The four versions of the paid-run checklist became one.

**Result.** Both stale lines fixed. Whether the rule holds as the docs grow
is untested.

**Lesson.** State a fact once and link to it. A link cannot go stale.

*2026-12-29 · applied once · D-017, `experiments/README.md`*
