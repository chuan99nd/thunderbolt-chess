# L-013 — "15 codes" and "codes up to 15" are not the same input

**Situation.** The control was built from its specification: 15 piece
codes, 0 to 14, one embedding row each. The boards come from the rules
engine, whose documentation says "type 1–7, plus 8 for Black".

**Problem.** The engine's codes are also 15 in number, but run to 15: 8 is
never used. The first version of `encode` passed them through, so the
opponent's pawn asked for a row that does not exist. On the CPU that is an
error; an accelerator may not check the index (`UNVERIFIED` for ours).

**What we did.** `encode` closes the gap. A test now asks that the start
position, which holds every piece, gives exactly the codes 0 to 14.

**Result.** Found minutes after the code was written, before any training,
by the first test that ran a real position through the network. The
parameter and FLOP counts had already matched the hand calculation: they
cannot see this.

**Lesson.** Run real data through a network before believing its counts,
and test an encoding by the set of values it gives, not by their number.

*2026-12-29 · caught by a test · `tests/test_models.py`*
