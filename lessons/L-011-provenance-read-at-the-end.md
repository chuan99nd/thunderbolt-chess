# L-011 — Provenance read at the end describes the end, not the run

**Situation.** LOT-002 was being generated, a job of about two and a half
hours, while another session built the arena in the same checkout and was
about to commit, as D-014 tells it to.

**Problem.** The generator checks for a clean tree when it starts but reads
`git rev-parse HEAD` when it writes the manifest, after the last game. A
commit made in between would have been recorded as the commit that
generated the lot. Nothing would have failed, and no test looks.

**What we did.** Read the script before committing, because a job was seen
running. Held every commit until the generation had finished. The run
record writer already captures the commit at the start; the generator
script was brought into line once the lot was done.

**Result.** LOT-002's manifest names the commit that was checked out for
the whole run. The cost was a session's work left uncommitted for some
hours.

**Lesson.** Capture provenance when a run starts, in the same step that
checks the tree is clean. Before committing in a checkout, look for a job
that is still running there.

*2026-12-29 · caught by reading, not by a test; the script now reads the commit at its start · `scripts/generate_engine_games.py`, lines 38 and 66 at commit `e67ad84`*
