# L-008 — Ten green tests, thirteen contradictions

**Situation.** End of Phase 0. The integrity tests passed and the agent
reported the scaffold as coherent.

**Problem.** The owner gave the docs to a second agent that had not written
them. It found thirteen contradictions and five duplications. The worst:
Phase 1 needed a framework that was only to be chosen in Phase 2.

**What we did.** Checked every quote against the repo. All were accurate;
the agent disputed the reading of five and accepted the rest. Fixed them in
one change.

**Result.** The tests check form — links, IDs, file names — and none of
them could have caught a single one of these. The author's own re-reading
had not caught them either.

**Lesson.** Before a phase gate, have the docs read by someone who did not
write them. A passing test suite says nothing about meaning.

*2026-12-29 · verified once · D-015, D-016, D-017*
