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
| D-006 | Monitoring stack: own run files, psutil/NVML/macmon, torch.profiler, ncu, matplotlib dashboard | project | provisional; narrowed by D-010; narrowed by D-038 |
| D-007 | Money against time: every plan has a budget and a deadline; cheapest runtime that meets the deadline | project | accepted; narrowed by D-021 |
| D-008 | Data in `data/` is committed through Git LFS | project | accepted |
| D-009 | The compute budget is a profile of axes with a budget card; estimate first, then measure | project | accepted |
| D-010 | No `macmon` on the laptop; Mac metrics from built-in commands only (narrows D-006) | project | accepted; narrowed by D-045 |
| D-011 | `lessons/` records collaboration, surprises and lessons, under honesty rules; updated at hand-off | project | accepted; narrowed by D-013 |
| D-012 | Training data is a factor: typed immutable lots, immutable recipes, lineage stored with the model, factor diff | project | accepted; narrowed by D-023 |
| D-013 | Lessons are one short file each; collaboration is told as short scenes; surprises fold into lessons (narrows D-011) | project | accepted |
| D-014 | Work directly on `main`; agents commit on their own when work is done and green | project | accepted; narrowed by D-046 |
| D-015 | The ML framework is PyTorch (answers Q-005; narrows D-003) | project | accepted |
| D-016 | INV-2 reworded: evidence of the kind that fits the claim | invariant | accepted |
| D-017 | Corrections from the independent review: gate threshold, one paid-run checklist, state each fact once (narrows D-001) | project | accepted |
| D-018 | INV-4 reworded: equal budgets are required for a claim of "better", not for every comparison | invariant | accepted |
| D-019 | The rules engine is our own C core, compiled on import; Fairy-Stockfish (`pyffish`) is the reference | project | accepted |
| D-020 | Game end follows Fairy-Stockfish's xiangqi rules (answers Q-004) | project | accepted |
| D-021 | The rules engine is optimised until ideas run out (narrows D-007) | project | accepted; narrowed by D-042 |
| D-022 | Three model families are studied: board transformer, move-sequence decoder, NNUE with alpha-beta (answers Q-001) | project | accepted |
| D-023 | Lots are stored as compact binary arrays in two schemas, games and packed positions; decoding is done in the C core (narrows D-012) | project | accepted |
| D-024 | Registered models live in an immutable store outside git, shared by every checkout; their manifests are in git | project | accepted; narrowed by D-037 |
| D-025 | The arena meets every player through one interface, owns the game, and stores every game with its cost | project | provisional |
| D-026 | Tests are selected by what a change can reach; the fast suite still runs whole before a commit | project | accepted; narrowed by D-046 |
| D-027 | Rating of a two-player match: pair-level Elo with a delta-method and a bootstrap interval; a one-sided match has no Elo interval | project | accepted |
| D-028 | Augmentation is applied at load time and declared in manifests; lots hold original data only | project | accepted; narrowed by D-029 |
| D-029 | A recipe gives each augmentation a share; the baseline is trained as a pair, plain and augmented, reading the same positions | project | accepted; narrowed by D-030 |
| D-030 | The board transformer reads the board from the side to move's view; the augmented arm of the baseline pair is the left-right mirror alone (narrows D-029) | project | accepted |
| D-031 | The baseline's value output is win/draw/loss trained on the game's result; the teacher's score is an arm, not part of the control | project | accepted |
| D-032 | The baseline board transformer has 6 layers of width 128, chosen for the number of runs it allows | project | provisional |
| D-033 | Training runs keep their loss history; scaling surveys use checkpoint snapshots and a search sweep | project | accepted |
| D-034 | The baseline's block is a plain pre-LN encoder: GELU, learned absolute positions, feed-forward 2×, 4 heads; the Lc0 techniques are arms | project | accepted |
| D-035 | The baseline's policy learns the move the teacher played; a distribution over its candidate moves is an arm | project | accepted |
| D-036 | The baseline's outputs: from–to policy logits over legal moves, a pooled win/draw/loss value, losses weighted 1 : 1; its input is the pieces alone (closes Q-012) | project | accepted |
| D-037 | A model is a named, semantically versioned folder in `models/` holding its own frozen code, metadata and README; one shared interface in the package; INV-10 gains an exception (narrows D-024) | invariant | accepted |
| D-038 | The dashboard is a small local web server over the files of the checkout; published runs are one folder each, so machines merge by git (narrows D-006) | project | accepted |
| D-039 | INV-14 added: a failing test is explained to the owner and asked about, never edited to pass | invariant | accepted |
| D-040 | `docs/HYPOTHESES.md` indexes every hypothesis and assumption by link; it is never their source | project | accepted; narrowed by D-041 |
| D-041 | Every hypothesis names the assumptions it is argued from; each assumption has a check and a criterion fixed beforehand; no verdict on a hypothesis before they hold (narrows D-040) | project | accepted |
| D-042 | Optimising the rules engine is paused until a search exists (narrows D-021); EXP-001 is costed at the measured rate and proposes 8 seeds per arm | project | accepted; narrowed by D-043 |
| D-043 | EXP-001 runs 3 seeds per arm (narrows D-042); a speed-up must leave the result unchanged and earn 3% on the whole job, by the procedure of `docs/OPTIMIZATION.md` | project | accepted |
| D-044 | Training on the Mac may use our own Metal kernels for attention, kept only if they earn 3% on the whole step; PyTorch's stays the default and the reference | project | accepted |
| D-045 | The dashboard shows CPU and GPU use live, from `iostat` and `ioreg`, and stores nothing (narrows D-010) | project | accepted; narrowed by D-047 |
| D-046 | A change to the dashboard alone is committed without running the tests; speed of building comes first (narrows D-014, D-026) | project | accepted |
| D-047 | The dashboard samples CPU, each core, GPU and memory all the time it runs and holds six hours in memory, nothing on disk; `psutil` is added (narrows D-045) | project | accepted |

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

An entry that expects an effect says so on a line that starts with
`**Prediction (INV-12)`, and gets a row in [HYPOTHESES.md](HYPOTHESES.md)
(D-040).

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

## D-024 — A model store: immutable files outside git, manifests inside

- **Date:** 2026-12-29 · **By:** owner (asked in chat for weights kept out
  of git but in this folder, shared between checkouts, immutable once
  training is confirmed finished, with versioning information in git and
  instructions for agents); design by agent.
- **Decision:** a finished run's weights are **registered** as a model
  `MDL-nnn-slug`. Registration copies the files to the store,
  `models/weights/` of the main checkout (git-ignored; every worktree
  resolves to the same place; `THUNDERBOLT_MODEL_STORE` moves it, for
  Colab), makes them read-only, and writes `models/manifests/<id>.yaml`,
  which is committed. The manifest holds the run's own `run.json` and
  `summary.json`, so code commit, configs, data lineage and seeds come from
  the run and are not retyped, and the size and SHA-256 of every file.
  Loading checks the files against the manifest and refuses a mismatch.
  Only a completed, non-debug run yields a model. A manifest is never
  edited or deleted; a changed model is a new ID, with `parent` naming the
  one it came from. Contract and procedure: [models/README.md](../models/README.md);
  code: `thunderbolt.model_store`.
- **Why:** the arena has to name a model and get exactly those weights,
  whatever commit is checked out; and a result must say which model it
  measured (INV-6).
- **Rejected:** Git LFS as for `data/` (the owner wants weights out of git;
  checkpoints are larger and more numerous than lots); leaving checkpoints
  only in `runs/` with a manifest line (nothing to address them by, nothing
  stops an overwrite); an external tracker such as MLflow or DVC (a heavy
  dependency for a copy, a hash and a YAML file).
- **Cost, stated plainly:** the store is one copy on one disk. Git can
  prove a file is wrong or missing; it cannot bring it back. Back-up is
  open (Q-011). A manifest embeds the whole run record, library versions
  included, so it runs to a few hundred lines.
- **Consistency:** INV-6 and D-012: lineage travels with the model, as the
  run's own factor list. INV-7 in spirit: registered models are append-only
  like raw results. D-008 covers `data/` only and is untouched. Working
  checkpoints stay under `runs/` (MONITORING_PLAN section 6); what changes
  is where a *kept* checkpoint goes, and `experiments/README.md`,
  `data/README.md` and MONITORING_PLAN section 6 are updated to say so.
  D-014: worktrees are not branches, and sharing the store across them is
  what lets an old commit's code load a model. No model exists, so nothing
  loses comparability. No conflict.

## D-025 — The arena: one player interface, the arena owns the game

- **Date:** 2026-12-29 · **By:** owner (asked for the arena's interface and
  the arena itself to be built before any model); design by agent.
- **Decision:** `thunderbolt.arena`. A player has an `identity` and three
  methods: `new_game()`, `move(position, history)` returning a move and
  what it cost (`Spent`: network evaluations and FLOPs), and `close()`. The
  arena owns the game: it hands the player a copy of the position and the
  full move history, applies the rules, times every move, adjudicates a
  game of `max_plies` as drawn, and stops the match with a `Foul` on an
  illegal move or a move over a per-move cap. Every pairing plays every
  opening twice with colours swapped. Games are stored in the `games-v1`
  format (D-023) with per-ply columns for time, evaluations and FLOPs,
  inside the match's run record. Players are built from a config: `random`,
  `uci` (an external engine at a fixed node count) or `model` (an ID in the
  model store, D-024, turned into a player by its family's adapter). No
  family has an adapter yet.
- **Why:** the three families of D-022 need different things from a
  position — a board, a move sequence, a search tree — so the interface
  gives both the position and the history, and lets a player search on its
  copy. Built first because every later comparison passes through it.
- **Rejected:** letting a player keep the game state itself (a bug in one
  player would then decide the result); a separate game-record format (the
  lot writer already replays and checks every game).
- **Cost, stated plainly:** the caps are checked against what the player
  reports, which is not yet the enforcement METHODOLOGY section 2 asks for;
  it becomes that when a family's adapter counts network calls in one
  place. Only a maximum per move is capped: a tier's mean is not, and time
  is recorded but not capped. Matches run in one process; the time for a
  1,500-game match is not measured. There is no rating module, so a match
  gives wins, draws, losses and pair scores, with no Elo and no interval,
  and supports no claim about strength (INV-2). Openings are random lines
  until the frozen suite exists, so results are not on its scale.
  Provisional until the rating pipeline's A/A and recovery tests (INV-5)
  have run through it.
- **Consistency:** METHODOLOGY section 2: paired openings, declared rules,
  complete records, seeded. INV-5: instrument tests are written for the
  arena itself (an A/A match of a deterministic player scores exactly half
  in every pair; a player over its budget is caught); the rating tests wait
  for `rating`. INV-8 and `data/README.md`: match games sit under `runs/`,
  never under `data/`. INV-12: a match writes a run record through
  `monitor`. D-020: perpetual chase is still scored as a draw, so no arena
  result is registered before it is implemented (STATE). Q-002 (tiers) and
  Q-006 (which anchors) stay open; the `uci` player is the mechanism, not
  the choice. No conflict.
- **Revisit when:** `rating` lands; and when the first family adapter is
  written, to move the evaluation count out of the player's hands.

## D-026 — Tests run by what a change can reach

- **Date:** 2026-12-29 · **By:** owner (asked that a change run only the
  tests of what changed, so that long tests stop costing time); design by
  agent, who kept one part of the old rule and says so below.
- **Decision:** `uv run pytest --changed` runs only the test files that
  uncommitted changes can affect; `--changed-since REF` does the same for
  everything that differs from a revision. The selection follows the
  imports in the source: a module selects the tests that import it,
  directly or through other modules; a file that is not Python stands for
  its package (`core.c` selects every user of `rules`); documents and data
  select the integrity tests; a change that cannot be placed (the project
  file, the lock file, `conftest.py`, a deleted module) selects everything.
  A changed file no test reaches is reported. The marker stays separate:
  `--changed -m slow` runs the slow tests of the changed parts only.
  Before a commit: the whole fast suite, and the slow tests selected by
  the change. Every slow test runs before a paid run and at a phase gate.
- **Why:** the slow tests are the cost — 31 of them, all on the rules
  engine — and more are coming with matches and training. A change to the
  monitor has no reason to wait for perft.
- **Kept from before, against the letter of the request:** the fast suite
  still runs whole before a commit. The selection reads imports; it cannot
  see a dependency through a data file, an environment variable or a
  program started by path, and the whole fast suite is what catches such a
  miss. It took 25 s on the laptop on 2026-12-29 (`uv run pytest`, 182
  tests, while another job held 8 cores). The rule that keeps this cheap is
  the existing one: a test that is not fast is marked slow.
- **Rejected:** `pytest-testmon` (a dependency and a local database, and it
  tracks Python lines only, so a change to `core.c` would select nothing);
  a hand-written table from source files to test files (goes stale
  silently).
- **Consistency:** INV-5: a change to an instrument still re-runs its
  known-answer tests, slow ones included, because they import it. INV-9:
  all tests before a paid run, unchanged. INV-10: no new dependency; the
  selection is 100 lines with its own tests. AGENTS.md hand-off step 6 and
  `tests/README.md` are updated in the same change. No conflict.

## D-027 — Rating a match: two intervals, and none when the score is 0 or 1

- **Date:** 2026-12-29 · **By:** agent, at the owner's request for the
  rating module.
- **Decision:** `thunderbolt.rating` implements METHODOLOGY section 2 for
  two players as written, with these choices where the text leaves room:
  the standard deviation of pair scores is the sample one (n − 1); the 95%
  Elo interval is given twice, by the delta method and as percentiles of
  2,000 seeded resamples of the pairs, and both are printed side by side;
  a score of exactly 0 or 1 gives an infinite Elo difference and **no** Elo
  interval, only the score's; fewer than two pairs is an error. A match's
  run record summarises each pairing's score and Elo with the pair count as
  `n`. `games_needed` is the sample-size formula of the same section.
- **Why:** the arena's output was unusable for a claim without it (INV-2).
  A one-sided match bounds the difference from one side only, and a number
  with a made-up interval is worse than none.
- **Not built:** the round-robin fit for many players, anchors on a common
  scale, and SPRT. A tournament of more than two players is rated pairing
  by pairing, and those ratings are not on one scale.
- **Evidence (INV-5):** `tests/test_rating.py`, 2026-12-29. On 2,000
  simulated matches of 200 pairs with a 40% draw rate and a 60 Elo
  first-move advantage, the delta-method interval held the true difference
  in 93–97% of matches, at 0 and at 100 Elo, and its width matched the
  spread of the estimates within 5%; the bootstrap interval agreed with it
  within 6 Elo. Two random movers through the arena, 100 pairs: both
  intervals contain 0. The simulation draws the two games of a pair
  independently given the colour, so correlation through the opening is
  not exercised; `sigma_game` and the draw rate of real games are still
  `UNVERIFIED`.
- **Consistency:** METHODOLOGY section 2 is followed, not changed; its
  game-count table is reproduced by a test. `rating` depends on nothing in
  the package, as the module map requires; `arena` now imports it for the
  summary. D-025 stays provisional: its caps still rest on what a player
  reports. No registered result exists. No conflict.

## D-028 — Augmentation is declared in manifests and never stored

- **Date:** 2026-12-29 · **By:** owner (asked in chat for augmentation and
  its methods in the dataset metadata, and for no duplicated data); design
  by agent.
- **Decision:** lot and recipe manifests carry `augmentation`, a list of
  method names defined in [data/README.md](../data/README.md). A lot holds
  original data only, so its list is empty; a recipe names what the loader
  applies while training. A position and its mirrored or colour-swapped
  image count as one for splits, de-duplication and leakage.
- **Why:** a stored augmented copy would look like new data, inflate
  `positions` and `unique_positions`, and could put one position on both
  sides of a split.
- **Rejected:** writing augmented lots (the duplication the owner wants
  avoided, and twice the storage).
- **Consistency:** D-012 and D-023: lots stay immutable and model-neutral.
  INV-8: the leakage check gets stricter. The rule that a registered lot is
  never edited: the owner chose on 2026-12-29 to add `augmentation: []` to
  LOT-001's manifest anyway, once; its files and `content_hash` are
  unchanged. A missing field means no augmentation. LOT-002 is being generated by a process
  started before this, so its manifest may lack the field, with the same
  meaning. The loader transforms and the mirrored-duplicate check are not
  built. No conflict.

## D-029 — Augmentation by share while reading; the baseline is a pair

- **Date:** 2026-12-29 · **By:** owner (chose in chat: augmentation while
  reading; the baseline as two models on the same compute and data, one
  plain and one with part of the data augmented; LOT-002; mirror on half
  and colour swap on half; "note and version it fully"); design by agent.
- **Decision:**
  1. `thunderbolt.data.augment` applies `mirror-lr` and `color-swap` to
     decoded batches: boards, side to move, every column of moves, and the
     game result. Narrows D-028: a recipe's `augmentation` entry is a
     method **and a share**, the probability that a training sample is
     transformed; methods are drawn independently. A lot's list stays `[]`.
  2. `thunderbolt.data.recipes` registers and reads recipes: every lot
     pinned by content hash, a `recipe_hash` over the whole manifest, files
     checked on opening, every n-th game of a lot held out for validation,
     validation never augmented. A run records its data as
     `REC-nnn@<12 characters of recipe_hash>`.
  3. The positions drawn depend on the seed alone, and the augmentation
     choices come from a second stream. Two recipes that differ only in
     augmentation therefore read the same positions in the same order.
  4. **The baseline is a pair.** Whatever the first baseline model is, it
     is trained twice with one model config, one training config, one
     budget and the same seeds: on `REC-001-pikafish-main-plain` and on
     `REC-002-pikafish-main-mirror-swap-half` (LOT-002; mirror 0.5 and
     colour swap 0.5, so a quarter of the samples stay as stored). Both
     are registered in the model store (D-024) with slugs ending `-plain`
     and `-aug`, and their manifests carry the recipe reference through
     the run record. The two recipes are registered when LOT-002 is.
- **Why:** the owner wants to know what augmentation buys at equal cost,
  from the first model on, and to be able to tell later which model saw
  what.
- **Cost, stated plainly:** exploratory, LOT-001, laptop, one core while
  another job held eight, median of 5 runs of 50 batches of 4,096,
  2026-12-29, no run record: reading gave 3.28 M positions/s plain, 2.74 M
  with mirror on half, 2.16 M with both methods on half — 16% and 34%
  slower. That time is loader CPU, outside training FLOPs; whether it
  limits training is not known until a model exists. Two methods change at
  once, so the pair cannot say which of them helped. For a model whose
  input is written from the side to move's view, `color-swap` changes
  nothing and the arm reduces to mirroring. One seed per arm cannot
  separate the effect from seed variance (METHODOLOGY section 5): the
  comparison needs its own pre-registered plan and, budget allowing, three
  seeds per arm. No model, training loop or plan exists yet, so no model
  has been produced.
- **Not built:** treating a position and its images as one for
  de-duplication and leakage (D-028); filters and staged training in a
  recipe; position lots in a recipe.
- **Consistency:** INV-4, "a better training recipe" row of COMPUTE.md
  section 2: architecture, dataset, training FLOPs and inference tier are
  equal across the pair; the lot is the same, the recipe differs by the
  declared factor only. INV-6 and D-012: the recipe reference is the data
  factor. D-028: lots stay original; its list of names becomes a list of
  names with shares, in recipes only, and `data/README.md` is updated.
  INV-5 in spirit: the transforms are tested against positions built from
  rewritten FEN text under the rules engine. INV-3: the comparison is not
  yet an experiment; it gets a `plan.md` before either model is trained.
  Q-003 stays open in general; the owner chose LOT-002 for this pair. No
  registered result exists. No conflict.

## D-030 — The board from the side to move's view; the augmented arm is the mirror alone

- **Date:** 2026-12-29 · **By:** owner (chose in chat between this and an
  absolute board with a side-to-move flag, told what it does to D-029).
  Answers one part of Q-012.
- **Decision:**
  1. The board transformer's input is written from the side to move's
     view. When Black is to move, the position, the move targets and the
     value target go through the `color-swap` transform of
     `thunderbolt.data.augment` (colours swapped, board turned half a
     circle), so the mover's pieces always sit on the same side and carry
     the same codes. The value output is the result for the side to move.
     A move chosen by the model is mapped back before it is played.
  2. Narrows D-029, item 4: the augmented arm of the baseline pair is
     `mirror-lr` at share 0.5 and nothing else. Its config is now
     `REC-002-pikafish-main-mirror-half`; the earlier config, with
     `color-swap` at 0.5, was never registered and is replaced.
- **Why:** a position and its colour-swapped image are the same position
  to the player; written this way the model cannot treat them
  differently and does not spend capacity or data learning that they are
  equal. The Lc0 networks do the same (Monroe et al. 2024, read
  2026-12-29). With one method in the arm, the pair can attribute its
  difference to that method — a cost D-029 had named.
- **Rejected:** an absolute board with a side-to-move flag, which keeps
  D-029 as written and leaves the symmetry to be learned.
- **Cost, stated plainly:** what colour-swap augmentation is worth is no
  longer measured for this family; the symmetry is built in instead,
  and whether building it in beats learning it is `UNVERIFIED` here. The
  transform runs on about half of all samples in both arms and at
  inference, where D-029 measured it as loader time on the samples it
  touched. A bug in it would be invisible to both arms alike, so it needs
  its own test: a position and its image must give identical inputs, and
  mirrored outputs.
- **Consistency:** D-022: applies to the board transformer; the other two
  families choose their own view. D-028 and D-029: lots stay original,
  augmentation stays a recipe's share, the two arms still read the same
  positions and differ in one declared factor (INV-4). INV-10: the
  transform is the one already in `augment`, not a second copy. No
  recipe or result is registered, so nothing loses comparability. The
  rest of Q-012 stays open. No conflict.

## D-031 — The baseline's value learns the game's result

- **Date:** 2026-12-29 · **By:** owner (chose in chat among the game's
  result, the teacher's score, and both). Answers one part of Q-012.
- **Decision:** the control's value head gives three logits, win, draw
  and loss for the side to move (D-030), trained by cross-entropy on the
  result of the game the position came from. The teacher's score
  (`ply.cand_value` in LOT-002) is not a target in the control: using it,
  alone or beside the result, is an arm to be measured against the
  control.
- **Why:** the control is the simplest thing that can be right, and
  every lot of games carries a result while only engine lots carry a
  score. Keeping the score out is what lets its worth be measured.
- **Rejected:** the teacher's score as the control's target (the agent
  expects it to be stronger, see below); both targets in the control
  (their effects could not be told apart).
- **Prediction (INV-12), `UNVERIFIED`:** the agent expects the arm
  trained on the teacher's score to beat this control at equal training
  FLOPs, in value error on the validation split and in Elo: one game's
  result is a noisy label for each of its positions, and LOT-002 holds
  30,000 games. If so, the control is knowingly the weaker of the two.
- **Cost, stated plainly:** a weaker value head than the data allows,
  which matters most once a search reads it. Results from this lot are
  also those of our rules engine, where perpetual chase is scored as a
  draw (D-020), and games of 300 plies are adjudicated drawn: the label
  carries those conventions.
- **Consistency:** D-022, D-029, D-030: no conflict; both arms of the
  baseline pair share this target. INV-4: the arm that adds the score
  uses more of the teacher's knowledge, which the budget card records as
  prior knowledge; it is the same lot. The policy target, the size and
  the block stay open in Q-012. No registered result exists. No conflict.

## D-032 — The baseline is 6 layers of width 128

- **Date:** 2026-12-29 · **By:** owner (chose in chat among three sizes
  and measuring first). Answers one part of Q-012.
- **Decision:** the control board transformer has 6 encoder layers of
  width 128 over the 90 tokens. Depth and width are arms, compared at
  equal FLOPs per evaluation.
- **Why:** the control is trained many times: twice for the pair
  (D-029), per seed, and again as the reference of every later arm,
  whose learning rate is retuned. What limits us is the number of runs,
  not the strength of one model, so the cheapest size that can still
  learn the game is the useful one.
- **Estimates, on paper, `UNVERIFIED`:** with 4 heads and a feed-forward
  layer of twice the width — both part of the block, still open in
  Q-012 — about 8·d² weights per layer, 0.8 M parameters in all, and
  0.14 GFLOP per evaluation by `2 × parameters × tokens`
  ([COMPUTE.md](COMPUTE.md) section 7). The FLOP counter replaces these
  when it exists (INV-5).
- **Rejected:** width 192 (about 1.8 M parameters, twice the cost per
  run); 8 layers of width 256 (about 4.2 M, five times the cost, near
  the smallest Lc0 ablation model); trying all three at toy scale first
  (the agent's fourth option).
- **Cost, stated plainly:** that a model this small learns xiangqi well
  enough for arms to differ measurably is `UNVERIFIED`. If every arm
  plays near the random mover, or the differences drown in seed
  variance, the size was wrong and this entry is superseded; results
  measured at the old size then stay valid only against each other. Four
  heads may be too few for seven kinds of piece (MODEL_DESIGN.md
  section 3).
- **Revisit if:** the overfit test or the first pair shows the model
  cannot fit the data, or when Q-002 fixes a tier this size does not fit.
- **Consistency:** D-022, D-029, D-030, D-031: no conflict. Q-002: no
  numeric tier exists; this size is not a tier and does not set one.
  INV-9: free on the laptop. No registered result exists. No conflict.

## D-033 — Training curves and scaling surveys

- **Date:** 2026-12-29 · **By:** owner (asked in chat for checkpoint
  snapshots, the node sweep, the loss history and what else shows whether a
  model can still improve); details by agent, after Kaplan et al. 2020
  (arXiv:2001.08361) and Jones 2021 (arXiv:2104.03113).
- **Decision:** [METHODOLOGY.md](METHODOLOGY.md) section 9.
- **Why:** whether to spend more on training, data, size or search is the
  question of INV-1, and a final loss value does not answer it.
- **Rejected:** full scaling-law sweeps as in the papers (beyond the
  budget); judging saturation from the training loss alone.
- **Consistency:** builds on MONITORING_PLAN section 6 (log-spaced
  milestones), which keeps its probe set and checkpoints; no metric is
  defined twice. INV-3 and INV-12: the fit is declared before the point it
  predicts. INV-4: sweep points are a curve, not a design claim. INV-8:
  stopping is read on validation, never on evaluation assets. Nothing is
  built yet: no training loop exists. No conflict.

## D-034 — The baseline's block is a plain pre-LN encoder

- **Date:** 2026-12-29 · **By:** owner (chose in chat among this, the Lc0
  recipe scaled down, and this with a relative position bias). Answers
  one part of Q-012.
- **Decision:** each of the control's 6 layers (D-032) is: layer norm,
  self-attention with 4 heads of depth 32, residual; layer norm, a
  feed-forward layer of width 256 with GELU, residual. A final layer
  norm precedes the output heads. Position enters once, as a learned
  embedding per board point added to the token embedding. Post-LN with
  DeepNorm, Mish, relative and generated attention biases, other
  feed-forward ratios and head counts are arms, one factor each.
- **Why:** the Lc0 recipe was tuned at a scale we cannot reach
  ([MODEL_DESIGN.md](MODEL_DESIGN.md) section 3). Whether its parts help
  at ours is what the lab is to measure, and a control that already
  holds them cannot measure it. Pre-LN is the arrangement least in need
  of warmup and careful initialization (Xiong et al. 2020, abstract,
  read 2026-12-29), which suits a control that is rerun often.
- **Rejected:** the Lc0 recipe scaled down, with ablation by removal (a
  stronger start, but several untested parts at once in the control);
  plain with a relative bias (the technique the sources credit most
  would then never be measured here).
- **Prediction (INV-12), `UNVERIFIED`:** the agent expects the
  position-encoding arm to gain more than any other single block change,
  as the sources report; and expects this control to be weaker than the
  Lc0 recipe at equal FLOPs.
- **Cost, stated plainly:** a control known in advance to be weaker than
  the best published design: Chessformer reports +40 Elo for a relative
  bias over absolute positions at 3.7 M parameters (`UNVERIFIED`, from a
  summary of its table 5). Reaching the published design takes several
  arms, each a run with its own tuning.
- **Consistency:** D-030: positions are those of the board as seen by
  the side to move, so one embedding table serves both colours. D-032:
  4 heads and feed-forward 2× are the values its estimate assumed.
  INV-10: arms are config values of one block, not copies of it. No
  registered result exists. No conflict.

## D-035 — The baseline's policy learns the move played

- **Date:** 2026-12-29 · **By:** owner (chose in chat among this, a
  distribution over the teacher's candidates, and measuring the lot
  first). Answers one part of Q-012.
- **Decision:** the control's policy is trained by cross-entropy on the
  move stored in the game: in LOT-002, the engine's final choice. The
  candidate columns (`ply.cand_move`, `ply.cand_value`) are not a target
  in the control: a soft target built from them is an arm.
- **Why:** every lot of games has a move per ply; only a lot generated
  with several candidate lines has more. A soft target also needs a
  temperature to turn scores into probabilities, one more value to tune
  in the control. Same reasoning as D-031.
- **Rejected:** the soft target in the control; looking at how far the
  four candidates' scores spread in LOT-002 before choosing (the agent's
  third option — still worth doing before the arm is planned).
- **Prediction (INV-12), `UNVERIFIED`:** the agent expects the
  soft-target arm to improve policy loss on validation at equal training
  FLOPs, by less than the teacher's score improves the value (D-031).
- **Cost, stated plainly:** a position with two moves of equal worth
  teaches the model that one is right and the other wrong. Top-1
  accuracy against the move played therefore has a ceiling below 100%
  that is not known for this lot.
- **Consistency:** D-030: the move target goes through the same
  transform as the board. D-031: both heads of the control learn from
  what every game lot carries. INV-4: an arm using the candidates uses
  more of the teacher's knowledge from the same lot. The form of the
  policy output and the weights of the two losses stay open in Q-012.
  No registered result exists. No conflict.

## D-036 — The baseline's outputs and loss weights; Q-012 is closed

- **Date:** 2026-12-29 · **By:** owner (confirmed in chat the policy
  output and the weights, and asked for Q-012 to be closed); items 3 and
  4 are the agent's proposal, carried in the same answer and not
  discussed one by one. Answers the rest of Q-012.
- **Decision:**
  1. **Policy output.** After the final layer norm, two linear layers
     give every token a "from" vector and a "to" vector of width 128.
     The logit of a move is their dot product divided by `sqrt(128)`: a
     90 × 90 table. The softmax, in training and in play, runs over the
     legal moves only. The probability the unmasked table puts on legal
     moves is logged apart, since masking makes that metric of
     [MONITORING.md](MONITORING.md) section 3 trivially 1.
  2. **Loss.** Policy cross-entropy (D-035) plus value cross-entropy
     (D-031), each with weight 1.
  3. **Value output.** The mean of the 90 tokens after the final layer
     norm, one linear layer, three logits.
  4. **Input.** One token per board point holding its piece, or empty:
     15 codes. No past positions, no capture clock, no repetition count.
  Other ratios of the two losses, a fixed table of moves as policy
  output, other pooling, counters and past positions are arms.
- **Why:** the from–to form costs two small layers and follows the
  shape of a move; a fixed table of moves needs a wide output layer and
  treats two moves from one point as unrelated. Weights of 1 are the
  default with nothing to justify, as in the Lc0 networks for their two
  main losses (Monroe et al. 2024, read 2026-12-29). Items 3 and 4 are
  the least that works.
- **Rejected:** a linear layer onto a fixed table of moves; unequal loss
  weights in the control.
- **Cost, stated plainly:** the model cannot see that a position has
  occurred before or how long since a capture, so it cannot avoid or
  seek a draw by repetition and will misjudge positions where that
  decides the result. With D-020's rules this matters more in xiangqi
  than the sources' 1.4 points for history in chess suggest
  (`UNVERIFIED`). A masked softmax learns nothing about legality on its
  own; the separate metric is what shows whether it did.
- **Consistency:** D-030, D-031, D-032, D-034, D-035: together with this
  entry they are the control's whole specification; none is changed.
  D-023: a lot of stand-alone positions has no history, and this input
  needs none, so both lot schemas can feed it. D-029: both arms of the
  pair share all of it. INV-3: no model is built or trained before the
  pair's `plan.md`. No registered result exists. No conflict.

## D-037 — Models are versioned folders with their own code

- **Date:** 2026-12-29 · **By:** owner (changed their mind in chat: one
  shared interface kept outside the models; the code that builds a model
  kept in `models/`, in a folder that is its version, numbered
  semantically, with metadata and a README on the architecture, the
  reasons, the model it is based on and what the change is expected to
  do; "identifying a model's code by commit does not work well"). The
  owner chose frozen own code per version over shared blocks and over
  config only, and chose to keep `MDL-nnn` for weights; design by agent.
  Narrows D-024.
- **Decision:**
  1. **A model version** is the folder `models/<name>/<MAJOR.MINOR.PATCH>/`
     with `model.py` (the code that builds the network; it imports the
     shared interface and the framework, never another version),
     `metadata.yaml` (what it is, its base, its hyperparameters, what is
     expected of it) and `README.md` (architecture, reasons, costs).
     Contract: [models/README.md](../models/README.md).
  2. **Version numbers.** MAJOR: what goes in or comes out changes, so
     neither weights nor players of the earlier version fit. MINOR: the
     network changes and must be retrained; inputs and outputs do not.
     PATCH: the earlier weights load and give the same outputs, shown by
     a test. An ablation arm that changes the network is a new version
     whose `base` is the control; an arm that changes only training
     (data, loss target, optimizer) is not a version, and lives in the
     experiment's config.
  3. **Frozen by its first weights.** Narrows D-024: a model is
     registered with the version it is weights of. The manifest records
     `model: <name>/<version>` and the hash of that version's code;
     loading refuses weights whose version's code no longer has that
     hash. A version without registered weights may still be edited. The
     code that built a model is thus named by a path at any commit, no
     longer by the commit of the run.
  4. **One interface.** What every version must provide — build from
     hyperparameters, encode positions, give policy and value in agreed
     shapes — is defined once in `src/thunderbolt/`, with the loader that
     imports a version by name and one arena adapter per `<name>`.
  5. **INV-10 gains an exception**, by the owner: a model version's
     definition is a record, not a variant, and carries its own code.
- **Why:** a model named by a commit cannot be loaded beside another
  without two checkouts, cannot be read without `git show`, and breaks
  silently when shared code is refactored. A folder per version is
  loadable, readable and diffable at any commit, and the README puts the
  prediction beside the design, where INV-12 wants it.
- **Rejected:** versions as config and README only, code shared in the
  package (keeps INV-10 whole, and keeps the problem); own code that
  imports shared blocks (less repetition, but an edit to a block changes
  old versions unseen); naming weights by version in place of `MDL-nnn`
  (one version is trained many times: seeds, recipes).
- **Cost, stated plainly:** code is repeated between versions, and a bug
  found in one stays in every frozen version that copied it: fixing it
  is a new PATCH or MINOR, and results from the old version keep the
  bug. The interface becomes hard to change, since frozen versions are
  written against it. Code under `models/` sits outside the package:
  the loader must import it by path, and the test selection of D-026
  treats `models/` as documents until that is changed.
- **Not built:** the interface, the loader and any `model.py` — they
  arrive with PyTorch (D-015) and the first model. Built now: the
  layout, its integrity tests, the first version's metadata and README
  (`board-transformer/1.0.0`, the control of D-030 to D-036), and the
  registration and loading rules of item 3.
- **Consistency:** INV-10 is reworded first, by the owner's choice,
  before anything below it (process step 4). D-024: IDs, the store,
  immutability and lineage stand; `family` in a manifest becomes the
  version's name, and the commit in the run record stays as provenance
  of the training code. D-025: one adapter per name, as before per
  family. D-022: three families, each one or more names. D-012 and
  INV-6: the model version joins the factor list through the manifest.
  INV-12: `metadata.yaml` carries the expectation against the base.
  D-026: noted above. No model is registered, so nothing loses
  comparability. No conflict remains.

## D-038 — A light server for the dashboard; one folder per published run

- **Date:** 2026-12-29 · **By:** owner (asked in chat for the experiment's
  information in one folder that merges between machines, and for a view of
  it on a light server, with the architecture drawn, figures and charts);
  design by agent. Narrows D-006.
- **Decision:**
  1. `scripts/dashboard.py` serves a read-only page: the version's
     architecture, its cost per block and that of other shapes, the board as
     the network reads it, the experiment's predictions and pre-flight, and
     run curves, headline numbers and factors. Everything is read from the
     checkout when asked for. It listens on the laptop alone unless
     `--host` is given, and has no login.
     A person can also play there against any arena player: a registered
     model, Pikafish, the untrained control or the random mover, with
     colour, difficulty and nodes per move to choose. Difficulty is a
     policy temperature or a centipawn margin, set by hand and not
     measured in Elo. These games are not recorded.
  2. Charts are drawn by the page itself. `matplotlib` stays the choice
     for figures in reports.
  3. A finished run is published to `experiments/EXP-nnn-*/results/<run_id>/`
     by `scripts/publish_run.py`. Run IDs differ between machines, so two
     clones never write the same file and git merges them without a
     conflict. A published record is never changed (INV-7). A match is
     published with all its games; the page lists results by player, so a
     model's record is a view of its matches and not a second copy.
- **Why:** curves to hover over, runs to pick and shapes to try need a page
  that answers; a static file would have to be rebuilt for each question.
- **Rejected:** a tracker with its own store (D-006's reasons stand);
  a folder shared by all runs with one index file (every merge would
  conflict in the index).
- **Cost, stated plainly:** the page has to be served to be read. The panels
  for money and calibration of MONITORING.md section 7, and strength against
  compute, are not built: there is nothing to show in them. A match without
  an experiment stays in `runs/` on its machine. Two machines can still both take
  the number `MDL-001`; weights are registered on one machine, after the
  merge.
- **Consistency:** files stay the source of truth and the server writes
  nothing (INV-12, D-006). It adds `markdown`, a small package; PyTorch
  arrived with the first `model.py`, as D-037 says, ahead of step M4
  (D-015). INV-3: nothing was trained. No conflict remains.

## D-039 — INV-14: a failing test is explained, not edited

- **Date:** 2026-12-29 · **By:** owner (asked in chat for the invariant,
  on seeing the agent change tests of its own that had failed); worded by
  agent.
- **Decision:** INV-14 is added to [INVARIANTS.md](INVARIANTS.md).
- **Why:** a test changed by whoever wrote the code, at the moment it
  fails, no longer checks that code. Even when the test is what is wrong,
  only an explanation lets the owner see that.
- **Rejected:** leaving it to the agent to judge which failures are the
  test's own fault: that judgement is what needs a second reader.
- **Cost, stated plainly:** work stops at every failure until the owner
  answers, a missing import included.
- **Consistency:** strengthens INV-5 (instruments are validated before
  use); INV-2: the explanation cites the failure. D-014: an agent still
  commits on its own when tests pass, but not after changing a failing
  test without approval. No conflict.

## D-040 — An index of hypotheses and assumptions, not a second home

- **Date:** 2026-12-30 · **By:** owner (asked in chat why hypotheses were
  scattered and which copy would be the source of truth, then approved the
  reduced form); design by agent.
- **Decision:** [HYPOTHESES.md](HYPOTHESES.md) lists every hypothesis
  (`H-nnn`) and every assumption work rests on (`A-nnn`): a topic, a link to
  the source, and what tests it. Predicted numbers, status and results stay
  at their sources. It replaces the hand-kept list in STATE.md. A decision
  that predicts an effect uses the label `**Prediction (INV-12)`, and a test
  checks that every such decision and every experiment is in the index.
- **Why:** INV-2, INV-3 and INV-12 say where a belief is written, and none
  gave a way to find it again. STATE.md claimed to list everything tagged
  `UNVERIFIED` and lacked the predictions of D-022, D-031, D-034, D-035 and
  D-036.
- **Rejected:** columns for the prediction and its status (the agent's first
  proposal: copies that go stale, L-007); moving hypotheses out of the
  entries that explain them.
- **Cost, stated plainly:** one more file and one more hand-off step, while
  L-005 warns that process is ahead of evidence. The test cannot see a
  prediction written in prose without the label, nor a missing assumption.
- **Consistency:** D-017, item 3 (a fact is stated once and linked): kept,
  since the index holds topics and links. INV-3, INV-12: unchanged. D-001:
  STATE.md stays the source for where the project stands. No registered
  result exists. No conflict.

## D-041 — Hypotheses are argued from assumptions, and assumptions are checked first

- **Date:** 2026-12-30 · **By:** owner (asked in chat for a table of contents
  of hypotheses, each derived from assumptions, missing ones added, and
  assumptions checked strictly; then that base assumptions be the figures
  that cannot be derived, such as hardware speed and prices, and that
  experiments contradicting an assumption be marked and raised); design by
  agent.
- **Decision:** Narrows D-040.
  1. [HYPOTHESES.md](HYPOTHESES.md) is the table of contents. It gains the
     assumptions each hypothesis rests on and the argument from them, and is
     the source of that argument.
  2. [ASSUMPTIONS.md](ASSUMPTIONS.md) is the source of every assumption's
     statement, check, criterion and verdict. The criterion is committed
     before the check, and the whole 95% interval decides.
  3. A hypothesis gets no verdict while an assumption it rests on does not
     hold.
  4. Assumptions have two layers: base quantities (hardware, prices,
     constants of the game), and premises, which may follow from them. A
     price or a speed keeps its value in [COMPUTE.md](COMPUTE.md); the
     assumption says how far it is trusted.
  5. A result that contradicts an assumption marks it `fails`, gets a row
     under Conflicts with what rests on it, and is raised with the owner.
  6. `scripts/check_assumptions.py` runs the checks that need no trained
     model.
- **Why:** a result read through a false assumption is wrong however
  carefully it was measured, and nothing linked the two before.
- **Prediction (INV-12)**, for the checks that can run today, written before
  they did: A-003, A-012, A-018, A-019, A-023 and
  A-031 to A-033 hold; A-002 fails because
  the laptop is faster than assumed; A-007 fails, the network taking nearly
  all of a move.
- **Rejected:** one file for both (the contents page would drown in
  criteria); an assumption without a number.
- **Cost, stated plainly:** the gate can hold up a finished experiment, and
  today it would hold up EXP-001: A-016 fails and most of the rest is
  untested. The thresholds are the agent's judgement, not derived. L-005's
  warning applies.
- **Consistency:** INV-5 asks for validated instruments; this asks the same
  of premises. INV-3: criteria before results. D-040: topics and links stay
  links; the argument and the verdicts had no home and now have one. D-021:
  A-007 is the check its revisit clause asks for, without search. No
  registered result exists. No conflict.

## D-042 — The rules engine waits; the time goes to seeds

- **Date:** 2026-12-30 · **By:** owner (chosen in chat among three ways to
  settle the conflicts of A-002 and A-007); the number of seeds and the
  analysis are the agent's proposal, and stay marked as such in the plan
  until the owner confirms it.
- **Decision:** Narrows D-021.
  1. No further work on the speed of the rules engine until a search or the
     NNUE family exists and A-038 has been checked on it. If A-038 holds,
     D-021 resumes as written; if it fails, D-021 is put to the owner again.
     Correctness is not paused: perpetual chase (D-020) comes first.
  2. The plan of EXP-001 is costed at the measured training rate and
     proposes 8 seeds per arm, with the training as the unit of analysis.
- **Why:** without a search the engine is 0.29% of a move (A-007): making it
  free would not show. A run takes 2.2 hours, not 17 (A-002), and three
  seeds would see a 20 Elo gain in fewer than half of cases
  (`experiments/EXP-001-baseline-pair/power.py`).
- **Rejected:** updating the numbers only; measuring longer before changing
  the plan (A-037 does it on the first run instead).
- **Cost, stated plainly:** four or five nights of the owner's laptop, and
  the learning goal D-021 serves waits. The measured rate comes from a
  75-second run.
- **Consistency:** meets D-021's own revisit clause for the play measured.
  D-029 asked for three seeds "budget allowing": more is within it. INV-3:
  no run of EXP-001 exists, so its draft may change. INV-4: both arms get
  the same tuning. Q-008 and Q-013 stay open. No conflict.

## D-043 — Three seeds first; a speed-up changes the time and nothing else

- **Date:** 2026-12-30 · **By:** owner (three seeds, told twice what they
  can and cannot show; optimise the GPU first, with a metric and without
  touching the requirements); the procedure and its thresholds by agent.
- **Decision:** Narrows D-042.
  1. EXP-001 trains 3 seeds per arm, not 8. A single extension to 8, with a
     stricter interval, is proposed in its plan and needs the owner's word.
     Two recipes by three seeds are six models of one version, each
     registered and rated by itself; they are never merged into one, and
     none stands for its arm (owner). Named `<data>-s<seed>`
     ([models/README.md](../models/README.md)).
  2. [OPTIMIZATION.md](OPTIMIZATION.md) is how a speed-up is made and
     judged, and the log of every one tried. What a training computes
     (`train.Config`) is kept apart in the code from how
     (`train.Execution`).
  3. Training takes each batch of 1,024 in passes of 256.
- **Why:** three seeds cost about 12 hours, not 30, and are enough for a
  baseline and a test of the chain. Passes of 256 run 27% faster with the
  same gradient (run `20261230T064220464628-benchmark-3ef6f68`).
- **Rejected:** float16 or bfloat16 (another computation, under 10% faster
  in an exploratory run); prefetching and the fused optimizer (under 1%);
  attention by `baddbmm` (4% faster to train, 10–65% slower to play).
- **Cost, stated plainly:** if mirroring is worth 20 Elo, three seeds show it
  in 23–40% of cases, by simulation with an unmeasured `tau` of 10 or 5.
  The most likely end of H1 is "undecided".
- **Consistency:** D-029 asked for three seeds. INV-3: no run of EXP-001
  exists, so its draft may change; predictions for the speed-ups were
  committed (`fffed24`) before their registered runs, after one smoke run
  of the script. INV-4: every arm uses the same execution. INV-10: rejected
  settings are removed from the code. INV-12: predicted, measured, kept or
  dropped. No conflict.

## D-046 — Dashboard changes skip the tests

- **Date:** 2026-12-30 · **By:** owner; the boundary and the look at the
  page by agent.
- **Decision:** Narrows D-014. Narrows D-026. A commit that touches only
  the dashboard (`src/thunderbolt/dashboard/`, `scripts/dashboard.py`,
  `tests/test_dashboard.py`) needs no `pytest`, fast or slow. Look at the
  changed page once, run `ruff` if Python changed, and commit. Good enough is
  enough. A commit that touches anything else follows D-026.
- **Why:** the dashboard is a view: it writes nothing and no model, rating or
  measurement depends on it. On 2026-12-30 a logo change waited about five
  minutes for `uv run pytest --changed -m slow`, mostly a rules-engine test.
- **Rejected:** running `tests/test_dashboard.py` each time: the owner puts
  speed first. It stays in the fast suite, so the next other commit runs it.
- **Cost, stated plainly:** a broken page, or a figure shown wrongly, can be
  committed and found later. A number used for a claim is therefore read
  from its raw file (INV-2), not from the page.
- **Consistency:** INV-5 covers instruments; the dashboard displays their
  results and is not one. INV-9 is about paid runs, and still asks for green
  tests. INV-14: a test that is seen failing is still explained. No conflict.

## D-045 — Live CPU and GPU use on the dashboard

- **Date:** 2026-12-30 · **By:** owner (chose a live display without
  history); sources by agent.
- **Decision:** The dashboard's header shows CPU and GPU use of the machine
  that serves it, read from `iostat` and `ioreg` when the page asks, about
  every two seconds and only while the page is in view. Nothing is stored.
  What cannot be read is shown as a dash, never as zero. Narrows D-010: GPU
  activity can be read on the Mac without sudo or `macmon`.
- **Evidence:** `ioreg -r -d 1 -c IOAccelerator` read 0% idle and 96–99%
  under a loop of matrix products on `mps`; one reading about 2 s after the
  load still said 91% (laptop, 2026-12-30, by hand).
- **Rejected:** `psutil` now: it arrives with the sampler (M2), which should
  then replace the CPU half of `dashboard/machine.py`.
- **Cost, stated plainly:** the field is undocumented by Apple and may change
  with macOS. The page runs two small commands per reading; hide it during a
  benchmark. Power and temperature are still not sampled.
- **Consistency:** D-010's ban on `macmon` stands. D-038: read-only, nothing
  stored. INV-2: the display is not evidence for a claim. No conflict.

## D-044 — Our own attention kernels, for training on the Mac

- **Date:** 2026-12-30 · **By:** owner (agreed in chat to a second
  implementation of attention, told its cost); design by agent.
- **Decision:**
  1. `thunderbolt.metal_attention` computes self-attention forward and
     backward without writing its table to memory. It is switched on by
     `train.Execution(tiled_attention=True)`; the default is PyTorch's.
  2. It is kept under the rule of [OPTIMIZATION.md](OPTIMIZATION.md)
     section 2: at least 3% on the whole training step, at most twice
     PyTorch's error against double precision.
  3. It is for training only. Models are not changed, playing uses
     PyTorch's attention, and so does training on any other machine.
- **Why:** PyTorch's backward pass writes and reads a 90 × 90 table per head
  several times, and memory is what this GPU is short of.
- **Rejected:** changing the model's code (it would also play slower);
  kernels for the weight gradient of linear layers (no gain on the whole
  network); layer norm (about 4% more for another kernel).
- **Cost, stated plainly:** about 200 lines, Metal and its wrapper, that only
  a Mac can test. A PyTorch release with a better backward pass makes them
  dead weight; the benchmark compares the two in a minute.
- **Consistency:** INV-10 asks for one implementation per concept; the owner
  was asked, as AGENTS.md requires, and PyTorch's version is the reference,
  not a variant. INV-4: all six models of EXP-001 train the same way. No
  conflict.

## D-047 — The machine over time, with its cores and memory

- **Date:** 2026-12-30 · **By:** owner (asked for time, memory and every
  core); the rest by agent.
- **Decision:** Narrows D-045. The dashboard's server reads CPU, every core,
  GPU, memory and swap every two seconds for as long as it runs, also while
  no page is open, and holds the last six hours in memory. Nothing is
  written to disk. `psutil` replaces `iostat`; memory comes from `vm_stat`
  because `psutil` leaves out what the compressor holds.
- **Why:** a chart with holes wherever the page was closed cannot answer
  what happened during a training run.
- **Rejected:** writing samples to files: that is the run sampler (M2),
  which belongs in the run record.
- **Cost, stated plainly:** two small commands every two seconds; the server
  itself used 0.23 s of CPU in about 45 s, the commands not counted (laptop,
  2026-12-30, `ps`). Stop the dashboard during a benchmark; hiding the page
  is no longer enough.
- **Consistency:** `psutil` was chosen in D-006 and arrives with its first
  use (INV-10). D-010: no `macmon`. D-038: the server writes nothing. INV-2:
  the charts are not evidence for a claim. No conflict.
