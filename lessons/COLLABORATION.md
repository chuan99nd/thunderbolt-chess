# Owner and agent: what each one brought

One person and an AI agent run this lab. This page keeps score of what the
pair produced that the agent alone would not have — and what it cost —
without flattering either side. Rules in [README.md](README.md). "Before"
always means commit `f8a8908`, the scaffold the agent wrote from the first
brief with no further input.

## Score so far

*2026-12-29, Phase 0.* Nothing has been measured yet, so no idea about the
model is proven. The owner has supplied direction and constraints the agent
did not generate; whether they make the project better or only heavier is
unknown. The one confirmed gain is C-012: defects found in the agent's own
documents.

| Who helped whom | Scenes | Proven | Partly | Unproven |
| --- | --- | --- | --- | --- |
| owner → agent | C-001 – C-006, C-010 – C-015 | 1 (C-012) | 2 (C-004, C-015) | 9 |
| agent → owner | C-007, C-008 | 2 (checked facts) | 0 | 0 |
| a wish that could not be met | C-009 | — | — | — |

---

## C-001 — "Tell me if it got better than you expected"

The agent had rules for evidence and for planning experiments, but nothing
that said what to record in a run or how to judge a small change. The owner
asked for monitoring an agent could use to check its own work against its
own prediction. That became an invariant: predict, measure, compare.

*Alone? Partly — logging would have come; predicting every change would
not. Proven? No run exists. Cost: two documents and ceremony on every
change. → INV-12*

## C-002 — The owner asked to be checked too

The agent kept a decision log, and would have followed whatever the owner
said last. The owner asked for the opposite: check my decisions against the
earlier ones, and tell me when they clash.

*Alone? No. Proven? Not yet — it has not met a real conflict. Cost: one
extra line per decision. → INV-13*

## C-003 — Look for the bottleneck before paying

The agent had put hardware profiling in Phase 4, after the screening budget
would already be spent. The owner wanted memory, cache and bandwidth checked
before any long or costly run. The agent had to push back on half of it:
several of those counters can only be read through a profiler, some possibly
not at all. What survived is a ten-minute gate built mostly on timing.

*Alone? Partly — the pieces existed, the order did not. Proven? No; its
thresholds are guesses. → L-002, L-004*

## C-004 — "Just estimate it"

The agent had written that budget numbers would be "written with numbers,
not guessed now". The owner said a rough estimate was enough. Ten minutes of
arithmetic showed that one match with search costs as much time as a whole
training run — a constraint the agent's caution had been hiding.

*Alone? No — the agent had chosen the opposite. Proven? Partly; the
arithmetic rests on assumed speeds. → L-001, D-009*

## C-005 — Cheap is not the only goal

With only a money cap, the slowest GPU wins every comparison on paper. The
owner added the missing half: time matters too. Every plan now has a
deadline next to its budget.

*Alone? No. Proven? No. → D-007*

## C-006 — A job advert as a checklist

The owner handed over a job description for LLM inference optimization. The
agent already had latency and utilization; the advert added the framing —
time to first answer, percentiles, the roofline, and checking quality after
every speed-up.

*Alone? Mostly yes. A small contribution.*

## C-007 — The GPU that was not there

The brief assumed RTX 40 or 50 cards on Colab. The agent doubted it, then
checked: none on the menu, units that expire in 90 days, burn rates nobody
publishes. The laptop became the reference machine instead.

*Agent → owner. Checked fact. → L-006, D-002, D-004*

## C-008 — Two words that meant two things

"LLM" and "GFLOPs" each had more than one reading. A text LLM cannot be
trained on this budget; "GFLOPs" can be a count or a rate. The agent fixed
the second and asked about the first.

*Agent → owner. The first question (Q-001) was answered later: C-014.*

## C-009 — Wanting to see, declining the tool

The owner asked to see how the hardware is used, then chose not to install
the one tool that shows the Mac's GPU. Both are the owner's call. The price
is that on the Mac, GPU use and overheating are inferred, not measured.

*A trade-off, accepted with its cost stated. → D-010*

## C-010 — The data is part of the experiment

The agent already had immutable datasets with hashes. The owner pushed
further: sort the data by purpose, fix the mix, and store it with the model
so every comparison shows what changed and what did not. The agent added
the check that catches an undeclared difference.

*Alone? The principle yes, the structure no. Proven? No lot exists yet.
→ D-012*

## C-011 — Shorter

The agent's first version of this folder was three long logs. The owner
asked for one short file per lesson and a story someone else would want to
read. This page is the result.

*Alone? No — the agent's default was thorough and heavy. → D-013*

## C-012 — A second reader

The agent's tests were green and it called the scaffold coherent. The owner
handed the docs to another agent and brought back its review: thirteen
contradictions, five duplications. Every quote checked out. The agent
argued with five readings and conceded the rest, including one that blocked
Phase 1.

*Alone? No — the agent's check was its own tests, which passed. Proven?
Yes, narrowly: the defects were real and are fixed; none had caused harm
yet. → L-007, L-008, D-015, D-016, D-017*

## C-013 — Fast first, measured later

For the rules engine the agent recommended Python first, then a measurement
to decide whether native code was worth it, and keeping the rule that
optimization stops when it no longer pays. The owner chose a C core at once
and no stopping rule for this one module. The agent said which decision
and which assumption that set aside, wrote both down, and built it. The
core counts about 84 million positions a second; whether that speed moves
playing strength is not known.

*Alone? No — the agent would have written Python and stopped sooner.
Proven? No: nothing yet measures the rules engine's share of a move.
→ D-019, D-021*

## C-014 — The owner kept the two the agent would have cut

The agent laid out four model families and recommended screening three:
a convolution tower as the known baseline, a board transformer, and a
move-sequence model, leaving the CPU engine with a tiny network (NNUE) out
because it teaches little about GPUs. It also said it expected the
move-sequence model to lose and NNUE to win. The owner dropped the baseline
and kept NNUE. The agent recorded the price: no known-good neural network
to compare against, and no common unit of compute for the three yet.

*Alone? No — the agent would have kept the baseline and left NNUE out.
Proven? No: nothing is trained. → D-022, Q-010*

## C-015 — "Are you sure the whole board comes back?"

The agent proposed a compact data format and gave its sizes. The owner
asked two plain questions: can the full board be rebuilt from it, and what
does decoding cost. Answering the first, the agent listed what the rules
need to know and found its own format had left out the capture clock for
stand-alone positions. Answering the second, it measured, guessed, built,
and found its guess fifty times too low.

*Alone? Partly — the round-trip tests would have come; the missing counter
would have surfaced later, as a wrong draw. Proven? The format round-trips
against the reference engine; that it helps training is not shown. → D-023,
L-010*
