# lessons/

What this project has taught, kept short and honest. Written so that someone
outside the project can read it.

- **One file per lesson** — a problem that was met and what came of it.
- **[COLLABORATION.md](COLLABORATION.md)** — the running story of what owner
  and agent each brought that the other lacked.

## Lessons

| ID | Lesson | Status |
| --- | --- | --- |
| [L-001](L-001-estimate-on-paper-first.md) | Estimate on paper before waiting to measure | partly proven |
| [L-002](L-002-read-the-counter-definition.md) | Read a counter's definition before trusting its name | fact verified |
| [L-003](L-003-reread-the-index-before-appending.md) | Re-read the index right before taking an ID | applied once |
| [L-004](L-004-run-the-tool-where-it-will-be-used.md) | A named tool is a guess until it has run on the target machine | half verified |
| [L-005](L-005-process-ahead-of-evidence.md) | The process is ahead of the evidence | unresolved |
| [L-006](L-006-the-price-list-lacked-the-number-that-mattered.md) | The price list did not contain the number that mattered | prices verified |
| [L-007](L-007-copies-of-a-fact-drift.md) | A fact written in five places goes stale in one | applied once |
| [L-008](L-008-green-tests-are-not-consistent-docs.md) | Ten green tests, thirteen contradictions | verified once |
| [L-009](L-009-size-the-reference-before-promising-to-match-it.md) | Size the reference before promising to match it | unresolved |
| [L-010](L-010-a-guess-anchored-on-the-slow-path.md) | A guess anchored on the slow path was fifty times too low | measured once |
| [L-011](L-011-provenance-read-at-the-end.md) | Provenance read at the end describes the end, not the run | caught once, fix pending |
| [L-012](L-012-the-tree-moved-after-the-catch-up-read.md) | The tree had moved since the catch-up read | caught once, by luck |
| [L-013](L-013-a-count-hides-a-gap.md) | "15 codes" and "codes up to 15" are not the same input | caught by a test |
| [L-014](L-014-two-minutes-against-110-hours.md) | An assumed speed shaped a plan that two minutes could have checked | measured once |
| [L-015](L-015-time-the-whole-job.md) | The fault was assumed from a part; the whole job said otherwise | measured |
| [L-016](L-016-faster-to-train-slower-to-play.md) | A change that trained faster would have played slower | measured, exploratory |
| [L-017](L-017-an-explanation-is-not-a-limit.md) | "What is left cannot be gained" was an explanation, not a measurement | measured, exploratory |
| [L-018](L-018-only-source-was-never-checked.md) | "The only source" was never checked against the machine | applied once |
| [L-019](L-019-a-rested-gpu-is-slow.md) | Timed alone, a part looked twice as slow as it is | measured, exploratory |
| [L-020](L-020-built-was-not-what-was-measured.md) | What was built was not what had been measured | measured |
| [L-021](L-021-tested-where-it-was-easy.md) | The kernel was tested where it was easy | measured |
| [L-022](L-022-a-check-at-step-zero-cannot-see-what-starts-at-zero.md) | A check made at step 0 cannot see a part that starts at zero | caught before any run |

## Writing a lesson

File `L-nnn-short-slug.md`, five short paragraphs and a footer, at most
about 25 lines:

```
# L-nnn — The lesson as one sentence

**Situation.**    Where we were and what we were trying to do.
**Problem.**      What went wrong, or what we had wrong.
**What we did.**  The fix, or "nothing yet".
**Result.**       What came of it, with numbers where there are any.
**Lesson.**       The rule to follow next time.

*date · status · where the evidence is*
```

A surprise — an expectation that proved wrong, or a result outside its
predicted interval (INV-12) — is written as a lesson: the wrong expectation
is the problem. Add the row to the table above in the same change.

## Writing a collaboration scene

A `C-nnn` heading, three to five sentences that tell what happened (what
one side had, what the other said, what changed), then one italic line:
would the agent have done it alone, is it proven, what did it cost.

## Rules

1. **Short.** If it needs more room, the detail belongs in `docs/` and the
   lesson links to it.
2. **No praise.** Say what happened and what it changed.
3. **Unproven until measured.** An idea that changed a plan has only changed
   a plan. Say so until a registered result shows an effect.
4. **Answer the counterfactual:** would the agent have done this alone —
   `no`, `partly` or `yes` — judged against what existed before (commit
   `f8a8908` is the agent's unaided baseline).
5. **Both directions, and the failures:** the agent's corrections of the
   owner, the owner's ideas that could not be delivered, and the agent's
   mistakes are recorded the same way.
6. **Do not rewrite history.** When evidence arrives, update the status and
   add a dated line; a lesson that turns out wrong stays, marked wrong.

## When

In the same session as the event, as part of hand-off (AGENTS.md). No event,
no entry. At every phase gate, update the statuses and the score in
`COLLABORATION.md`, and mark lessons that were never used as `retired`.
Nothing is deleted.
