# Decisions

The log of design choices, and the process that keeps them pointing one way
(INV-13). Decisions may change. What may not happen is two decisions in force
that contradict each other, or a decision that quietly contradicts the vision.

## Index

Read this table before recording any decision. One row per entry; the
`Status` column is the only part of a past entry that is ever edited.

| ID | Decision | Level | Status |
| --- | --- | --- | --- |
| D-001 | Repo operating model: one canonical guide, `docs/` as memory | project | accepted; narrowed by D-017 |
| D-002 | Reference inference hardware: the M4 Pro laptop, plus one Colab GPU | project | provisional |
| D-003 | Tooling baseline: Python 3.12, uv, pytest, ruff; no ML framework yet | project | accepted; narrowed by D-015 |
| D-004 | Paid compute bought Pay As You Go, 100 units at a time; plan on 600 | project | provisional |
| D-005 | Monitoring and decision coherence become invariants INV-12, INV-13 | invariant | accepted |
| D-006 | Monitoring stack: own run files, psutil/NVML/macmon, torch.profiler, ncu, matplotlib dashboard | project | provisional; narrowed by D-010 |
| D-007 | Money against time: every plan has a budget and a deadline; cheapest runtime that meets the deadline | project | accepted; narrowed by D-021 |
| D-008 | Data in `data/` is committed through Git LFS | project | accepted |
| D-009 | The compute budget is a profile of axes with a budget card; estimate first, then measure | project | accepted |
| D-010 | No `macmon` on the laptop; Mac metrics from built-in commands only (narrows D-006) | project | accepted |
| D-011 | `lessons/` records collaboration, surprises and lessons, under honesty rules; updated at hand-off | project | accepted; narrowed by D-013 |
| D-012 | Training data is a factor: typed immutable lots, immutable recipes, lineage stored with the model, factor diff | project | accepted; narrowed by D-023 |
| D-013 | Lessons are one short file each; collaboration is told as short scenes; surprises fold into lessons (narrows D-011) | project | accepted |
| D-014 | Work directly on `main`; agents commit on their own when work is done and green | project | accepted |
| D-015 | The ML framework is PyTorch (answers Q-005; narrows D-003) | project | accepted |
| D-016 | INV-2 reworded: evidence of the kind that fits the claim | invariant | accepted |
| D-017 | Corrections from the independent review: gate threshold, one paid-run checklist, state each fact once (narrows D-001) | project | accepted |
| D-018 | INV-4 reworded: equal budgets are required for a claim of "better", not for every comparison | invariant | accepted |
| D-019 | The rules engine is our own C core, compiled on import; Fairy-Stockfish (`pyffish`) is the reference | project | accepted |
| D-020 | Game end follows Fairy-Stockfish's xiangqi rules (answers Q-004) | project | accepted |
| D-021 | The rules engine is optimised until ideas run out (narrows D-007) | project | accepted |
| D-022 | Three model families are studied: board transformer, move-sequence decoder, NNUE with alpha-beta (answers Q-001) | project | accepted |
| D-023 | Lots are stored as compact binary arrays in two schemas, games and packed positions; decoding is done in the C core (narrows D-012) | project | accepted |

Status values: `accepted`, `provisional` (in force; revisit at the stated
point), `superseded by D-nnn`. Either of the first two may be followed by
`; narrowed by D-nnn`: the entry stays in force except for what the later
one changes, so read that one too.

## Levels

A lower level never contradicts a higher one.

| Level | Lives in | Changed by |
| --- | --- | --- |
| vision | [VISION.md](VISION.md) | owner only |
| invariant | [INVARIANTS.md](INVARIANTS.md) | owner only, with an entry here |
| project | this file | owner, or agent where delegated |
| experiment | the experiment's `plan.md` | whoever writes the plan |

## Process for every decision, the owner's included

1. **Check before recording.** Read the vision, the invariants and the index
   above. Ask: does the new decision contradict any of them? Does it change
   what earlier results mean (a redefined budget tier, a changed ruleset, a
   new evaluation suite)?
2. **No conflict** → append the entry, with its `Consistency` line stating
   what was checked.
3. **Conflict with an earlier decision** → say so to the owner before acting:
   what conflicts, why, and the options (keep the old one, supersede it, or
   narrow the new one). If the owner supersedes: append the new entry with
   `Supersedes D-nnn`, flip the old entry's status, and do the **impact
   sweep** in the same commit — update every doc that states the old
   decision, and mark in the experiment registry every result measured under
   it that is no longer comparable.
4. **Conflict with an invariant or the vision** → the higher text is changed
   first, explicitly and by the owner, and everything below is then brought
   into line. An exception is never carved out underneath it.
5. **An instruction in chat that conflicts with this log** is neither obeyed
   silently nor refused silently. The agent names the conflict and asks which
   one holds.
6. **At every phase gate** the index is re-read against the vision: stale
   `provisional` entries are confirmed or superseded, and drift is reported.

## Decision brief (what the owner is given to decide)

```
Decision needed:  one sentence
Why now:          what it blocks
Options:          for each — what it is, evidence (links), cost, risk
Recommendation:   which, and how confident
Consistency:      vision points, invariants and decisions it touches;
                  conflicts; what would be superseded; which results
                  would stop being comparable
```

## Entry format

Append-only below this line. Keep entries short.

---

## D-001 — Repo operating model

- **Date:** 2026-12-29 · **By:** agent, at owner's request
- **Decision:** `AGENTS.md` is the single canonical agent guide (`CLAUDE.md`
  imports it). Durable context lives in `docs/`; `docs/STATE.md` is the
  catch-up entry point; each folder has a `README.md` with its local rules.
  Stable IDs (`INV`, `D`, `Q`, `EXP`, `R`) are used for cross-references and
  checked by `tests/test_repo_integrity.py`.
- **Why:** sessions are stateless; an agent must be able to resume correctly
  from the repo alone, with one source of truth per fact.
- **Rejected:** per-tool instruction files with duplicated content (drift); a
  session journal (duplicates git history).
- **Consistency:** first decision; follows the owner's brief. No conflict.

## D-002 — Reference inference hardware

- **Date:** 2026-12-29 · **By:** agent (owner delegated the choice)
- **Decision:** the local MacBook Pro (M4 Pro, 24 GB) is the primary reference
  device for wall-clock measurements. One Colab GPU type, chosen in Phase 2,
  is the secondary reference. Confirm in Phase 2.
- **Why:** always available, free, and the same physical machine across the
  whole project, so timings stay comparable. Apple Silicon and an NVIDIA GPU
  together cover both optimization targets the owner wants to learn.
- **Rejected:** RTX 40/50 as primary — not owned, and not on Colab's menu
  (see D-004).
- **Consistency:** serves INV-1 and INV-4 (one fixed device makes timings
  comparable). No conflict.
- **Revisit if:** the owner gets steady access to an RTX card.

## D-003 — Tooling baseline

- **Date:** 2026-12-29 · **By:** agent
- **Decision:** Python 3.12, `uv` for environments, `pytest`, `ruff`. A single
  package `thunderbolt` under `src/`. No ML framework is installed yet.
- **Why:** minimal and standard. The framework is a design decision (Q-005)
  and should not be made by a scaffold.
- **Consistency:** serves INV-10. No conflict.

## D-004 — How paid compute is bought

- **Date:** 2026-12-29 · **By:** agent; owner may override
- **Decision:** buy Colab compute units Pay As You Go, 100 at a time, just
  before the run that needs them. Plan the whole project on **600 CU**; a
  seventh pack is bought only if the actual charges leave room under the cap.
- **Why:** units expire 90 days after purchase and are not refundable, so
  buying up front risks losing them; the 500-unit pack has no discount; tax
  and card markup at checkout are unknown, so 600 is the safe planning
  figure. Evidence: [COMPUTE.md](COMPUTE.md) section 4.
- **Rejected:** one month of Pro+ (US$49.99 for 600 CU, about 17% cheaper per
  unit, adds background execution and the G4/H100 runtimes). It forces most
  of the budget into one 90-day window and must be cancelled by hand. Worth
  reconsidering once Phase 3 has a firm schedule.
- **Consistency:** implements INV-9 (the cap, cheap before expensive);
  compatible with D-002, since no consumer RTX card was found on Colab's
  menu. No conflict.

## D-005 — Monitoring and decision coherence become invariants

- **Date:** 2026-12-29 · **By:** owner (requested in chat); wording by agent,
  awaiting the owner's review of the text
- **Decision:** add INV-12 (every run is observed in the catalogued format;
  every change is judged against a prediction written beforehand) and INV-13
  (every decision is checked against the vision, the invariants and this log
  before it takes effect; conflicts are resolved explicitly, top-down). The
  contract for the first is [MONITORING.md](MONITORING.md); the process for
  the second is at the top of this file. This log gained its index and the
  `Consistency` line on every entry.
- **Why:** the owner wants agents to be able to improve the system on their
  own and to know whether a change helped, and wants the direction to stay
  coherent as decisions accumulate and change.
- **Rejected:** a third-party hosted experiment tracker as the source of
  truth — agents read files more reliably than dashboards, and run data would
  leave the machine. A hosted viewer may still be layered on top later.
- **Consistency:** extends INV-2, INV-3 and INV-6 without changing them;
  adds work to Phase 1 in [ROADMAP.md](ROADMAP.md), no reordering. The
  earlier entries were reformatted in Phase 0, before the owner's first
  review; their content is unchanged except D-002's note on RTX cards,
  updated after the Colab check. No conflict.

## D-006 — Monitoring stack

- **Date:** 2026-12-29 · **By:** agent (owner delegated the choice)
- **Decision:** the stack in [MONITORING_PLAN.md](MONITORING_PLAN.md)
  section 1. Our own run-record files stay the source of truth, read through
  a small CLI. Metrics come from `psutil`, NVML and `macmon`; operator
  profiles from `torch.profiler`; GPU hardware counters from Nsight Compute
  on demand. The owner's dashboard is static HTML drawn with `matplotlib`;
  TensorBoard is an optional second sink. A pre-flight efficiency gate runs
  before any long or paid job.
- **Why:** agents read files from a terminal more reliably than they read a
  tracker's UI; files move between Colab and the laptop by copying; every
  piece is free, offline and replaceable. Evidence and sources in the plan.
- **Rejected:** Trackio (beta, schema may change, no documented merge of a
  remote store), MLflow (server and database for one laptop), Weights &
  Biases (data leaves the machine), Aim (maintenance unclear), DCGM (needs a
  root host engine).
- **Consistency:** implements INV-12 and D-005 (files as source of truth);
  the gate is a procedure under INV-9; one writer and one plotting library
  follow INV-10. Assumes PyTorch for the profiling rows, which Q-005 has not
  settled — hence provisional. No conflict.
- **Revisit if:** Q-005 picks another framework; Trackio becomes stable; or
  `ncu` turns out not to work on Colab.

## D-007 — Money against time

- **Date:** 2026-12-29 · **By:** owner (stated in chat: cost matters, and so
  does time); rule worded by agent
- **Decision:** every plan states a budget in VND and a deadline in
  wall-clock hours. The runtime chosen is the cheapest one that meets the
  deadline. A dearer GPU is taken when it is cheaper per sample or when the
  deadline cannot otherwise be met, with the extra cost stated. Optimization
  effort stops when what it can still save is worth less than the time it
  takes.
- **Why:** minimising money alone would always pick the slowest card and
  could stall the project; minimising time alone would burn the cap.
- **Consistency:** refines "fast, frugal, efficient" in the vision's
  constraints; operates inside the cap of INV-9 and the purchasing rule of
  D-004; choosing by cost per sample is INV-1 applied to training. No
  conflict.

---

## D-008 — Data is committed through Git LFS

- **Date:** 2026-12-29 · **By:** owner (stated in chat); wording by agent
- **Decision:** files under `data/` are committed to the repo through Git LFS.
  `data/README.md` and `data/manifests/` stay ordinary git files; `runs/`
  stays git-ignored. Replaces the unnumbered convention that data is never
  committed.
- **Why:** data can be kept on GitHub without bloating git history.
- **Consistency:** manifests and hashes still identify datasets (INV-6, INV-8
  unchanged). LFS storage and bandwidth are metered by GitHub; anything beyond
  the free quota is paid spend under the cap of INV-9. No conflict.

## D-009 — The compute budget is a profile

- **Date:** 2026-12-29 · **By:** owner (stated in chat: the budget has many
  factors, estimates are enough to start); axes and rules worded by agent
- **Decision:** a model's cost is recorded on every axis of
  [COMPUTE.md](COMPUTE.md) section 2 — network FLOPs per move, evaluations
  and sequential steps per move, memory, training FLOPs, tuning overhead,
  data cost and quality, prior knowledge, evaluation cost, money and time —
  on a budget card. Each field is estimated on paper first, to within a
  factor of 2, then measured, and the ratio is tracked. A tier is a set of
  caps on these axes. Each kind of claim has a stated list of axes that must
  be equal.
- **Why:** one number hides the trades the lab exists to study (network
  against search, data against training steps), and a paper estimate catches
  a plan that cannot fit before any compute is spent.
- **Rejected:** a single FLOPs-per-move quota (ignores data, training and
  evaluation cost); exact accounting from the start (not needed for
  decisions that differ by more than a factor of 2).
- **Consistency:** makes INV-4 precise without changing its text ("matched
  budgets" now names which axes); estimate-then-measure is INV-12 applied to
  cost; the data axis uses the manifests of D-008; money and deadline are
  those of D-004 and D-007. Q-002 now asks for a set of caps rather than one
  number. No registered result exists yet, so nothing loses comparability.
  No conflict.

## D-010 — No macmon on the laptop

- **Date:** 2026-12-29 · **By:** owner (stated in chat)
- **Decision:** `macmon` is not installed. On the Mac the sampler uses only
  what the system already provides without sudo: host metrics, the
  memory-pressure level, `pmset -g therm`, and the framework's memory
  counters. Narrows D-006, which stays in force for everything else.
- **Why:** the owner's call on what is installed on their machine.
- **Cost, stated plainly:** GPU activity, power and temperature are not
  sampled on the Mac. GPU use there is inferred from the step-time split and
  batch scaling, and throttling from thermal warnings and throughput drift.
  Energy per move cannot be reported for the Mac. Direct GPU counters exist
  only on CUDA.
- **Consistency:** D-006 listed `macmon` as the Apple source but left the
  install to the owner (Q-009), so this resolves an open question rather than
  contradicting a decision. D-002 (the Mac as reference device) is
  unaffected: wall-clock timing does not depend on these counters. The
  optional energy axis of D-009 is CUDA-only. Docs updated in the same
  change: MONITORING_PLAN sections 1–4 and 7, MONITORING, COMPUTE, Q-009.
- **Revisit if:** a Phase 4 question on the Mac needs power or GPU-activity
  data; `sudo powermetrics`, run by the owner, is the fallback.

## D-011 — A lessons folder, kept honestly

- **Date:** 2026-12-29 · **By:** owner (requested in chat); rules worded by
  agent
- **Decision:** `lessons/` holds three logs — collaboration (what owner and
  agent each added that the other lacked, and what cost or failed),
  surprises, and distilled lessons — under the honesty rules in
  [lessons/README.md](../lessons/README.md). Updating them is a step of the
  hand-off protocol, and their statuses are reviewed at every phase gate.
- **Why:** the owner wants to know, without flattery, what working together
  produces that the agent alone would not.
- **Rejected:** folding this into `STATE.md` or the decision log (it is
  neither status nor a decision); writing it only at the end of the project
  (memory of what existed "before" fades, and with it the honesty).
- **Consistency:** extends the operating model of D-001 with one folder and
  one hand-off step; the surprises log is the "learn" step of INV-12; entries
  cite evidence as INV-2 requires. Adds a duty to every session, which L-005
  in that same folder flags as a risk. No conflict.

## D-012 — Training data is a factor of the experiment

- **Date:** 2026-12-29 · **By:** owner (stated in chat); structure worded by
  agent
- **Decision:** data is split into typed, immutable **lots** (human games,
  engine games, self-play, distillation, endgames, tactics). A training set
  is an immutable **recipe** over lots. Models are trained only from recipes;
  the recipe and lot hashes are stored with every run and checkpoint. Every
  comparison declares which factors change and which are held equal, and the
  compare tool checks the actual difference against the declaration. Details
  in [data/README.md](../data/README.md) and
  [MONITORING.md](MONITORING.md) section 4.
- **Why:** without it a difference between two models cannot be attributed —
  it might be the design, or it might be the data.
- **Rejected:** one manifest per dataset with no lot/recipe split (a new mix
  of the same sources would look like unrelated data); storing lots as
  model-specific tensors (two architectures could then never share a lot).
- **Consistency:** makes "dataset held equal" in D-009 precise (same recipe
  hash) and extends the provenance INV-6 already requires, without changing
  its text; lots are stored as D-008 lays out, manifests in ordinary git.
  Self-play models cannot share a recipe: there the data budget and
  generation rule are held equal instead, as D-009's tier definition already
  allows. Q-003 (which sources to use) stays open. No registered result
  exists, so nothing loses comparability. No conflict.

## D-013 — Lessons: one short file each, and a story

- **Date:** 2026-12-29 · **By:** owner (stated in chat)
- **Decision:** each lesson is its own short file — situation, problem, what
  we did, result, lesson. The collaboration record is written as short
  scenes a reader outside the project can follow. The separate surprises log
  is gone: a surprise is written as a lesson. Narrows D-011, whose honesty
  rules and hand-off duty stay in force.
- **Why:** the owner wants content that is short, clear and readable by
  others.
- **Consistency:** D-011's three logs become lesson files plus one story;
  the earlier entries were rewritten into the new form on the same day they
  were written, with their content and their verdicts kept. INV-12's "learn"
  step now points at a lesson file. Answers the risk raised in L-005 by
  making this folder lighter. No conflict.

## D-014 — Work on main, commit when done

- **Date:** 2026-12-29 · **By:** owner (stated in chat)
- **Decision:** agents work directly on `main`, create no feature branches,
  and commit on their own initiative once a piece of work is finished and
  tests and lint pass. Pushing is not covered and still waits for the owner.
- **Why:** a solo lab; branches and asking before each commit were friction.
- **Consistency:** refines the commit convention of D-001's operating model.
  INV-6 still requires a clean tree for a registered run, which frequent
  commits make easier. Concurrent sessions now share one branch, so L-003
  (re-read before appending, and before committing) matters more. No
  conflict.

## D-015 — The framework is PyTorch

- **Date:** 2026-12-29 · **By:** owner, on the agent's recommendation
- **Decision:** PyTorch. It is added as a dependency at monitoring step M4,
  the first step that needs it. Narrows D-003, whose "no framework yet"
  ends there. Answers Q-005.
- **Why:** monitoring steps M4–M6 and the FLOP counter need a framework, and
  Phase 1 was otherwise blocked on a Phase 2 question. One code base runs on
  CUDA and on the Apple GPU, with the richest profiling tools.
- **Rejected:** an Apple-native framework — no Colab path, so two code
  bases (INV-10).
- **Cost, stated plainly:** its profiler does not see the Apple GPU (L-004).
- **Consistency:** D-006 assumed PyTorch and is now firm on that point; it
  stays provisional for its other reasons. D-002 unaffected. No conflict.

## D-016 — INV-2 accepts evidence by kind of claim

- **Date:** 2026-12-29 · **By:** owner (approved the agent's wording)
- **Decision:** INV-2 now names three kinds of evidence: a measured result
  cites experiment, commit and raw file; an outside fact its source and
  date; a check on our own machines its command and date.
- **Why:** as written, a price or a hardware fact could never comply, since
  no experiment produces it. Found by the independent review.
- **Consistency:** an invariant changed by the owner, with this entry, as
  the levels table requires. Nothing is loosened for measured results. The
  Colab and hardware facts in COMPUTE.md already cite sources and dates.
  No conflict.

## D-017 — Corrections from the independent review

- **Date:** 2026-12-29 · **By:** agent, at the owner's instruction
- **Decision:**
  1. The pre-flight gate applies to runs above 1 hour or 10 compute units,
     and is capped at about 10 minutes and 10% of the run. Measurement
     sessions are planned and logged but not gated.
  2. COMPUTE.md section 5 is the only checklist for paid runs; other files
     point to it.
  3. A fact is stated in one place and linked from the others.
  4. Monitoring step M9 belongs to the first Colab session, not to Phase 1.
  5. Narrows D-001: the integrity tests check `INV`, `D` and `Q` references
     and match experiment folders to the registry; report IDs are not
     checked. `docs/` has no `README.md`; `AGENTS.md` is its index.
- **Why:** an outside review found thirteen contradictions that the tests
  could not see; most came from one fact stated in several places (L-007,
  L-008). The old gate cap of 2% was impossible for short runs.
- **Consistency:** the gate is a procedure under INV-9, whose own list is
  unchanged. Point 3 restates D-001's "one source of truth per fact". The
  index status `narrowed by` now marks D-001, D-003, D-006 and D-011.
  No conflict.

## D-018 — INV-4 limits claims, not comparisons

- **Date:** 2026-12-29 · **By:** owner (approved in chat)
- **Decision:** INV-4's first sentence now says a claim that a design,
  search method, training recipe or dataset is better is made only at an
  equal, measured budget, and points to the table in COMPUTE.md section 2
  for which axes must be equal. Its second sentence keeps its meaning: an
  unequal comparison may be reported, labelled, and supports no such claim.
- **Why:** the old first sentence ("compared only at an equal tier") forbade
  what the second sentence and the "better end to end" row allowed. Found
  by the independent review.
- **Consistency:** an invariant changed by the owner, with this entry. No
  comparison that was allowed becomes forbidden, and no claim of "better"
  that was forbidden becomes allowed. D-009 already defined the axes; METHODOLOGY
  still has both sides of a match play at the same tier. No results exist
  yet, so nothing loses comparability. No conflict.

## D-019 — Our own rules engine in C, Fairy-Stockfish as the reference

- **Date:** 2026-12-29 · **By:** owner (chosen in chat, over the agent's
  recommendation to write it in Python first and measure)
- **Decision:** `thunderbolt.rules` is our own engine. Its core is one C
  file, compiled with the system C compiler on first import and called
  through `ctypes`; the build is cached under a hash of source, flags,
  compiler and machine, and `THUNDERBOLT_BUILD_DIR` moves the cache to
  persistent storage on Colab. Fairy-Stockfish, through the `pyffish`
  package, is the independent reference INV-5 asks for; it is a dev
  dependency that only tests import. Work counters and self-checks live in
  a separate debug build ([MONITORING.md](MONITORING.md) section 9). The
  engine was built before the monitor, at the owner's instruction; the rest
  of the roadmap's order stands. A C compiler joins the tooling of D-003.
- **Why:** data validation, the arena, self-play and search all call it,
  and the owner wants it fast from the start.
- **Rejected:** Python first (the agent's recommendation: nobody has
  measured what share of a move the rules engine costs); a Rust core (no
  Rust toolchain on the laptop, checked 2026-12-29 with `which rustc`);
  `pyffish` as the engine itself (about 1.6 ms per call through its Python
  interface — about 3,900 calls in 6.5 s for perft 3 on the laptop, 2026-12-29 —
  and GPL-3).
- **Cost, stated plainly:** every machine needs a C compiler (Apple clang
  17 on the laptop; Colab is `UNVERIFIED`); C is not memory-safe, which is
  what the debug build's self-checks are for; `pyffish` is GPL-3 (its
  package metadata, read 2026-12-29), so it is never copied or linked into
  the package.
- **Consistency:** serves INV-5; one implementation with no Python fallback
  (INV-10). The package rule "keep the slow reference version as the test
  oracle" is met by the external reference instead, and is reworded in the
  same change. The speed figures so far were taken without a run record
  and are exploratory (INV-12). No conflict.

## D-020 — Game end follows Fairy-Stockfish's xiangqi rules

- **Date:** 2026-12-29 · **By:** owner, on the agent's proposal. Answers
  Q-004.
- **Decision:** a game ends as the reference rules it. A side with no legal
  move loses, checkmated or stalemated. At the third occurrence of a
  position, a side that gave check on every move since the first occurrence
  loses, and likewise a side that chased on every move; otherwise the game
  is drawn. 100 plies without a capture is a draw. We add one rule: a draw
  when neither side has a chariot, horse, cannon or soldier, which agrees
  with the reference's own insufficient-material test.
- **Not implemented yet:** perpetual chase. Until it is, those games are
  scored as draws. In 400 repetition-heavy random games the reference
  named a loser where we said draw in 1 (scratch run, 2026-12-29, not
  registered). It must be closed before any arena result is registered.
- **Why:** every case can be checked against an independent engine. The
  owner asked for modern rules; a federation's full text has no reference
  to test against, so we could not show an implementation of it correct.
- **Rejected:** the full WXF or AXF text; a simplified rule with no chase.
- **Cost, stated plainly:** which federation's text Fairy-Stockfish follows
  in rare chase cases is `UNVERIFIED`. What we implement is "the rules as
  Fairy-Stockfish applies them", a known limitation of every result.
- **Consistency:** gives METHODOLOGY's "one written ruleset, identical for
  all players" its content. No registered result exists, so nothing loses
  comparability. No conflict.

## D-021 — The rules engine is optimised until ideas run out

- **Date:** 2026-12-29 · **By:** owner (chosen in chat, over the agent's
  recommendation to keep D-007's rule)
- **Decision:** for the rules engine only, D-007's stopping rule does not
  apply: optimisation continues until no idea is left untested. Every step
  still goes through INV-12 — baseline, prediction, measurement, verdict —
  with equality of perft counts against the reference as the guardrail,
  and a step that does not improve is reverted. Narrows D-007, which holds
  for everything else.
- **Why:** the owner treats this module as the project's exercise in
  hardware-aware optimisation, the second thing the lab exists to teach,
  and expects it to be called more than any other code.
- **Cost, stated plainly:** the time spent is not justified by a measured
  gain in Elo per unit of compute. D-007's test would probably stop
  earlier.
- **Consistency:** INV-1 puts work that serves neither strength per compute
  nor its measurement out of scope. This decision meets it only on the
  assumption, `UNVERIFIED`, that move generation is a material share of
  the cost of self-play and search. The vision's second learning goal
  supports it independently.
- **Revisit if:** once a model exists, the rules engine measures as a
  negligible share of time per move.

## D-022 — Three model families: board transformer, move-sequence decoder, NNUE with alpha-beta

- **Date:** 2026-12-29 · **By:** owner (chosen in chat, from the agent's
  four candidates). Answers Q-001.
- **Decision:** the candidate space is three families:
  1. **Board transformer** — an encoder over the 90 board points as tokens,
     with policy and value outputs.
  2. **Move-sequence decoder** — a decoder-only transformer that reads the
     game as move tokens and predicts the next one; the literal reading of
     "LLM" in the brief.
  3. **NNUE with alpha-beta** — a very small network evaluated
     incrementally on the CPU inside an alpha-beta search.

  A residual convolution tower is not studied.
- **Why:** the owner's choice of what the lab should teach. The agent's
  predictions, all `UNVERIFIED`: family 1 is the main GPU candidate; family
  2 loses to it by more than 100 Elo at equal FLOPs per move; family 3 is
  the strongest per unit of compute.
- **Rejected:** the residual tower (proposed by the agent as the known
  baseline); leaving family 3 out of the first round (the agent's
  recommendation, because it teaches little about GPUs).
- **Cost, stated plainly:** with no residual tower there is no known-good
  neural baseline: if families 1 and 2 both play badly, a bug cannot be
  told from a weak design by comparison, so the overfit test and the anchor
  ladder must carry that. Family 3 needs an alpha-beta search and an
  incremental, quantised evaluator, most likely in C. Its cost is integer,
  sparse and incremental work on the CPU, which FLOPs per move describe
  poorly; the three families meet fairly only on the realized leaderboard,
  and how a tier is stated for all three is open (Q-010).
- **Consistency:** the vision names Apple Silicon and NVIDIA GPUs as
  optimization targets and does not exclude the CPU; D-021 already puts CPU
  work in scope. INV-4 and the "better model design" row of COMPUTE.md
  section 2 require an equal inference tier, which cannot yet be written
  for family 3 against the others: no design claim across them until Q-010
  is answered. An alpha-beta search is a new concept, not a second
  implementation (INV-10). All three can train from one lot whose unit is
  the game, labelled at every ply (D-012); Q-003 stays open. No registered
  result exists, so nothing loses comparability. No conflict.

## D-023 — Lots are compact binary arrays: games as moves, positions packed

- **Date:** 2026-12-29 · **By:** owner (asked in chat for a schema that
  stays small, also holds endgame studies, openings and saved games, and
  never becomes the bottleneck of training); design by agent.
- **Decision:** a lot is a directory of flat little-endian arrays in one of
  two schemas, specified in [data/README.md](../data/README.md) and
  implemented in `thunderbolt.data.lots`:
  1. `games-v1` — every game as its sequence of moves, 2 bytes each, with
     an 8-byte record per game and an optional packed start position. Used
     for human, engine and self-play games, opening lines, and studies that
     come with a solution. A position inside a game costs its move; the
     board is rebuilt by replaying.
  2. `positions-v1` — stand-alone positions, packed into 13 to 29 bytes.
     Used where no game leads to the position.

  Labels are optional columns declared per lot. Decoding runs in the rules
  core, a whole batch per call. `numpy` becomes the first runtime
  dependency. Narrows D-012: "plain notation" becomes "model-neutral";
  lots are binary, and text is produced from them on request.
- **Why:** measured on 2,000 random games (exploratory, run
  `20261229T040512189536-benchmark-3386019`, laptop, one core unless
  stated): 2.08 bytes per position inside a game and 27.5 per packed
  midgame position, against about 60 for a FEN; decoding at 10.3 M
  positions/s in random order, 166 M/s in stored order, 61 M/s in random
  order on 8 threads, and 23.9 M/s for packed positions.
- **Rejected:** FEN in JSON lines (an order of magnitude larger, and parsed
  in Python); Parquet (a heavy dependency for arrays this simple); a move
  as an index into the legal-move list (1 byte, but tied to the generator's
  order); a fixed 29-byte position (larger for endgames, where it matters).
- **Cost, stated plainly:** the files cannot be read without the code. A
  stand-alone position has no history, so a model that reads history sees
  none there and the move-sequence family cannot use such a lot directly.
  The capture clock is stored up to 255 and the move number is dropped.
  Games ended by perpetual chase cannot be checked on writing until the
  rules implement it (D-020). The NNUE family will need its feature
  indices emitted by the same C decoder, which is not written: the
  feature set is not designed yet.
- **Consistency:** D-012's lots, recipes, immutability and lineage stand.
  INV-8: games from evaluation matches start from the frozen opening suite
  and are therefore never made into training lots; this is now a rule in
  `data/README.md`. INV-5 in spirit: the fast decode is tested against a
  replay under the rules and against the reference engine. INV-10: replay
  inside the decoder is three lines beside `make`, kept apart because it
  carries no hash and no history, and tested equal to it. INV-12: the
  speeds above are exploratory and wait for the benchmark script to be
  registered. Q-003 stays open; no lot exists. No conflict.
