# L-010 — A guess anchored on the slow path was fifty times too low

**Situation.** The owner asked whether a compact data format, where a
position is rebuilt by replaying its game, would slow training down. The
agent measured the existing Python path — 15,000 positions a second — and
predicted that a batch decoder in C would reach "a few hundred thousand".

**Problem.** The prediction was a guess scaled up from the slow number, not
an estimate of the work: fifty byte moves and a 90-byte copy per position
is a few hundred machine operations, which is millions a second.

**What we did.** Built the decoder and measured it before writing anything
down as a property of the format.

**Result.** 10.3 million positions a second in random order on one core,
166 million in stored order: 50 and 80 times the prediction. A second
step, visiting only occupied squares when unpacking, was predicted to
double the packed-position rate and took it from 5.4 to 23.9 million.
Exploratory runs, random games.

**Lesson.** Estimate a speed from the work to be done (L-001), not from the
current implementation times a hopeful factor. An error in the safe
direction is still an error: it would have justified building a cache
nobody needs.

*2026-12-29 · measured once, exploratory · D-023, run `20261229T040512189536-benchmark-3386019`*
