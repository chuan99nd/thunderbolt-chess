# L-003 — Re-read the index right before taking an ID

**Situation.** Two agent sessions were editing the decision log at once.

**Problem.** One was writing references to "D-008" while the other
registered a different D-008. No test caught it; it surfaced only through a
file-change notice.

**What we did.** Renumbered to D-009 and fixed every reference before
anything was committed.

**Result.** No duplicate reached git. But the index test would not have
caught a reference pointing at the wrong decision — luck did.

**Lesson.** Re-read the index immediately before appending an ID, and again
before committing.

*2026-12-29 · applied once · `docs/DECISIONS.md` index*
