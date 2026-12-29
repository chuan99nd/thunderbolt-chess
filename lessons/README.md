# lessons/

What this project has taught, kept honestly. Three logs:

| File | What goes in | ID |
| --- | --- | --- |
| [COLLABORATION.md](COLLABORATION.md) | Moments where the owner's input changed what the agent did, where the agent corrected or completed the owner's brief, and where either one's idea cost something or was dropped. The question it answers: *what does owner plus agent produce that the agent alone would not?* | `C-nnn` |
| [SURPRISES.md](SURPRISES.md) | A fact or result that contradicted a stated expectation, and what changed because of it. | `S-nnn` |
| [LESSONS.md](LESSONS.md) | Short, reusable rules distilled from the other two. | `L-nnn` |

Read these before repeating work that was already tried, and when planning a
phase. They are the project's memory of *why*, where `docs/DECISIONS.md` is
its memory of *what*.

## When to write

In the same session as the event, as part of hand-off (AGENTS.md):

- the owner supplied an idea, a constraint or a correction that changed the
  plan or the code → `COLLABORATION.md`;
- the agent corrected a premise in the owner's request, or supplied something
  the brief lacked → `COLLABORATION.md`;
- an expectation written anywhere in the repo turned out wrong, or a result
  fell outside its predicted interval (INV-12) → `SURPRISES.md`;
- either of those yields a rule worth following next time → `LESSONS.md`.

No event, no entry. An empty session adds nothing here.

## Honesty rules

These logs are worthless if they flatter anyone, the owner or the agent.

1. **No praise words.** State what happened and what it changed.
2. **Evidence of "before".** A collaboration entry cites what existed before
   the input — a commit or a file — so the claim "the agent would not have
   done this" can be checked. Commit `f8a8908` is the baseline of what the
   agent produced from the first brief alone.
3. **Answer the counterfactual plainly:** would the agent have done this
   alone? `no`, `partly` or `yes`, with the reason. `yes` entries are still
   recorded when the owner asked first, and say so.
4. **Unproven until measured.** An idea that changed a plan has changed a
   plan. Its value is `unproven` until a registered result shows an effect.
   Most entries start there.
5. **Record what did not work:** ideas from the owner that were dropped or
   could not be delivered, mistakes by the agent, and tensions between two of
   the owner's wishes.
6. **Both directions.** The agent's corrections of the owner are recorded
   with the same rules, including evidence.
7. **State the cost.** Added documents, rules, time, money.
8. **Never rewrite an entry.** When evidence arrives, append a dated status
   line. An idea that turns out worthless stays, marked as such.

## Review

At every phase gate, re-read `COLLABORATION.md` and update each entry's
status from the evidence gathered since, and re-check `LESSONS.md` for rules
that were never used.
