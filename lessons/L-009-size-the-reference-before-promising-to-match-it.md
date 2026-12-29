# L-009 — Size the reference before promising to match it

**Situation.** The owner had to choose the game-end rules. The agent
proposed "as the reference engine rules them", because every case can then
be checked against an independent engine. The owner agreed.

**Problem.** The agent had probed the reference with three hand-made cases
before proposing it. Its rule for perpetual chase turned out to be a long
list of special cases — protected pieces, pinned defenders, discovered
attacks — larger than the rest of the adjudication together. And the
reference is GPL-3, so it can be imitated from outside but not copied.

**What we did.** Implemented the rest: no legal move, repetition,
perpetual check, the move limit. Left chase out and said so in D-020.

**Result.** On 400 random games built to repeat, we and the reference
agree in all 400 on when the game ends, and in 399 on who lost. The one
difference is a chase. Scratch run, not registered.

**Lesson.** "Do what the reference does" is a specification. Before
offering it, list what the reference does and size each part.

*2026-12-29 · unresolved until chase is implemented · D-020, `tests/test_rules.py`*
