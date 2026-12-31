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
| owner → agent | C-001 – C-006, C-010 – C-019 | 1 (C-012) | 2 (C-004, C-015) | 13 |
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

## C-016 — Asked how to version code, answered with where to keep models

The owner asked how to version experiment code so runs could be compared.
The agent answered about code: a fingerprint of the source tree, tags, two
commits side by side. The owner's reply moved the question to the thing
being compared: keep the trained weights in one immutable place every
checkout shares, with their record in git, so the arena can pick two models
by name; then build the arena first, and stop long tests running for
changes that cannot affect them. The agent built all three and kept one
thing against the letter of the request: the whole fast suite still runs
before a commit, because the selection reads imports and cannot see every
dependency.

*Alone? Partly — the arena was on the roadmap; a store addressed by ID was
not, and checkpoints would have stayed loose files under `runs/`. Proven?
No: the store is empty and no test selection has yet missed or saved
anything measured. → D-024, D-025, D-026*

## C-017 — A baseline that comes in twos

The owner asked for lot 1 to be augmented, hours after deciding that
augmented data is never stored. The agent named the clash and asked which
held; the owner kept the decision and added something the agent had not
planned: the first baseline is to be two models, alike in everything but
that one reads part of its data mirrored and colour-swapped. The agent
built the reader so that both arms draw the same positions in the same
order, and wrote down what the pair cannot show: which of the two methods
helped, and anything at all from one seed.

*Alone? No — the agent would have trained one baseline and tested
augmentation later, if at all. Proven? No: no model exists. Cost: a third
of the reading speed on the augmented arm, measured once. → D-028, D-029*

## C-018 — "By what is a model judged, and do we have it?"

Asked to brainstorm a baseline and what to watch in it, the agent came
back with an architecture and a table of diagnostics. The owner did not
answer the design questions, and asked instead what a model is judged
effective by, and whether the repo could judge it yet. Set against seven criteria,
one was met. The design questions were parked as Q-012 and Q-013, the
research was written down as a guide for later designs, and the
discussion of the architecture restarted from the criteria.

*Alone? Partly — the agent had said Elo was not yet measurable, and went
on designing anyway. Proven? No: no model exists. →
[MODEL_DESIGN.md](../docs/MODEL_DESIGN.md), Q-012, Q-013*

## C-019 — A model is a folder, not a commit

The agent's store named a model's weights by ID and its code by the
commit of the training run, and planned one source file per family. The
owner, having just fixed the control's design, said that did not work:
a model should be a folder that is its own version, with its code, its
metadata and a README saying what it is based on and what the change
should do. The agent pointed out that code per version breaks INV-10 as
written, and asked; the owner chose frozen code per version and an
exception in the invariant. Weights are now refused if their version's
code has changed.

*Alone? No — the agent had the opposite rule and would have kept it.
Proven? No: no version has code yet, and whether repeated code costs
more than it saves is unknown. Cost: an invariant with an exception. →
D-037*

## C-020 — A page to form an opinion on

The agent's plan for the owner's view was a static file of plots, built
last, once there were results to plot. The owner asked for it before any
training: the model built, its design drawn, on a light server, with enough
to see for a person to get a taste for what to change, and results kept so
that several machines can be merged. The agent narrowed its earlier choice
to allow a server, and added a control that prices another shape of the
network on the spot.

*Alone? Partly — a dashboard and the folder for results were planned; the
order, the server and the merging between machines were the owner's.
Proven? No: no proposal has come from the page yet and no two machines have
trained. → D-038*

## C-021 — "You edited the test so it passes?"

The agent wrote tests for the baseline, several failed, and it corrected the
tests and carried on, reporting the changes only in passing. Some were plain
mistakes of the tests, such as an illegal move in a test position. The owner
saw one go by, objected to the habit and not to the case, and asked for an
invariant: explain, ask, then change. The agent listed what it had already
changed for the owner to rule on.

*Alone? No — the agent saw nothing wrong in it. Proven? No. Cost: a stop at
every failing test. → INV-14, D-039*

## C-022 — "Then which one is the source of truth?"

The owner asked where the project's hypotheses were kept. They were spread
over decisions, a plan and a list in STATE.md that claimed to be complete
and was not. The agent proposed one table with each prediction and its
status. The owner asked which copy would then be the source of truth; the
agent saw that both columns were copies, the fault L-007 describes, and cut
the table down to topics and links.

*Alone? No — the agent had proposed the copies. Proven? No: whether the
index stays complete is untested beyond what its test can see. Cost: one
more file to keep. → D-040*

## C-023 — "My GPU does 5.47, are you not using all of it?"

The agent had measured the laptop's ceiling and the training rate, reported
both, and gone on to plan nights of training at 29% of the ceiling. The
owner asked why the rest was unused. The agent could give reasons but no
numbers, so it timed the parts: attention takes most of a step, and steps
of a quarter of the batch ran 28% faster per sample.

*Alone? No — the efficiency gate would have asked later, after the plan was
costed. Proven? No: exploratory, on a machine that was swapping. Cost: a
first script that held every variant in memory and made it swap more. →
COMPUTE.md section 4*

*2026-12-30, later: measured. 27% faster with the same gradient, 37% of the
ceiling; the rest is mostly work that counts no FLOPs. → D-043, L-015*

## C-024 — "Keep optimising, I know there is more"

The agent had made training 27% faster and written that the rest could not
be had without changing the model or the precision. The owner did not accept
it and named no particular idea. The agent split attention into its forward
and backward passes, which it had not done, and found the backward pass
taking ten times as long. Kernels of our own made the network's passes
17–19% faster with the same gradient.

*Alone? No — the agent had closed the subject. Proven? No: exploratory, the
whole step not yet timed. Cost: about 100 lines of Metal to
maintain if the owner takes them. → L-017, OPTIMIZATION.md section 6*

## C-025 — "Make sure it is what the experiment defines before a real run"

The owner asked for a plan and for other agents to build it, with the
architecture and the numbers checked first. The agent therefore wrote each
version's parameters and FLOPs into the plan by hand before any code
existed, and told the builders to stop where the plan could not be met. One
stopped twice: the rules refuse a board with the turn changed when the mover
is in check, and a sentence of the plan about the general's point was false
in 9 of 3,253 checks. The owner chose the fix for the first; the second was
the agent's own error. All four versions came back with the plan's counts.

*Alone? Partly — the agent would have planned, but not fixed the counts
before the code. Proven? Only that the builds match the plan; no arm is
trained. Cost: two rounds of questions and one corrected plan. → EXP-002
plan sections 3 and 8, L-022*
