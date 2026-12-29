# Methodology

How experiments are designed, run, analysed and reported here. The stance is
that of an experimental physicist: the apparatus is validated before it is
used, every number has an error bar, and systematic errors are hunted as
seriously as statistical ones.

Numbers in this file marked `UNVERIFIED` are planning assumptions to be
replaced by measurements in Phase 1.

## 1. Experiment lifecycle

1. **Question.** State what decision the result will inform. No decision, no
   experiment.
2. **Plan.** Copy `experiments/_template/` and fill in `plan.md` (INV-3).
   Commit it before any result exists.
3. **Smoke.** Run the whole pipeline at toy scale on the laptop (INV-9).
4. **Run.** Execute exactly the plan. Record provenance (INV-6).
5. **Analyse.** Apply the analysis the plan specified. Anything else is
   labelled post-hoc.
6. **Report.** Fill in `report.md`; list every deviation from the plan.
7. **Register.** Update `experiments/REGISTRY.md` and `docs/STATE.md`.

Two kinds of experiment:

| Kind | Purpose | Plan required | Can support a claim |
| --- | --- | --- | --- |
| Exploratory | find out what is worth testing | short note | no |
| Confirmatory | test a stated hypothesis | full `plan.md` | yes |

## 2. Measuring playing strength

Playing strength is measured only by playing games. Loss, policy accuracy and
similar are proxies (section 6).

### Match protocol

- **Fixed budget tier.** Both sides play at the same tier (INV-4), enforced by
  the arena, not by trust.
- **Paired openings.** Each opening from the frozen suite is played twice with
  colours swapped. This cancels opening and first-move bias and makes the
  *pair* the unit of analysis.
- **Frozen opening suite.** Versioned and hashed, never used in training
  (INV-8). Deterministic players replay identical games, so diversity must
  come from the suite, not from luck.
- **Declared rules.** Repetition, perpetual check/chase and move-limit
  adjudication follow one written ruleset (open question Q-004), identical for
  all players.
- **Seeded.** Every source of randomness has a recorded seed.
- **Complete records.** Every game is stored (moves, result, termination
  reason, budget actually used per move). Aggregates are derived, never typed
  in by hand.

### From results to Elo

With score fraction `s = (W + D/2) / N`:

```
elo_diff = 400 * log10(s / (1 - s))
```

Uncertainty is computed at the **pair level**, because the two games of a
pair are correlated. With pair scores `p_i` in {0, 0.25, 0.5, 0.75, 1} and
`n` pairs:

```
se(s)        = stdev(p_i) / sqrt(n)
se(elo_diff) = se(s) * 400 / (ln(10) * s * (1 - s))      # delta method
```

Report the 95% interval. Cross-check with a bootstrap over pairs; if the two
disagree materially, find out why before reporting either.

- **Two players:** a fixed-size match analysed as above, or a sequential test
  (SPRT) when the plan declares its hypotheses and error rates in advance.
- **Many players:** round-robin, ratings fitted with a Bradley–Terry-type
  model that handles draws, intervals by bootstrap over pairs.
- **Anchors.** Fixed reference opponents (at minimum a uniform-random mover;
  stronger anchors per Q-006) appear in every tournament so ratings from
  different tournaments share a scale.

### How many games

Near a 50% score, for a two-sided test with significance `alpha` and power
`1 - beta`:

```
delta_s = elo_diff * ln(10) / 1600
N_games ≈ ((z_{alpha/2} + z_beta) * sigma_game / delta_s) ** 2
```

With `sigma_game ≈ 0.4` (`UNVERIFIED`; it depends on the draw rate and must be
measured), 5% significance and 80% power:

| Elo difference to detect | Games needed (approx.) |
| --- | --- |
| 50 | 240 |
| 20 | 1,500 |
| 10 | 6,000 |

Small differences are expensive. A plan states the smallest difference it
cares about and the game count that follows; "we played some games" is not a
sample size.

## 3. Instrument validation

Required by INV-5, repeated whenever the instrument changes.

| Instrument | Known-answer test |
| --- | --- |
| Rules engine | perft node counts equal an independent reference engine, from the start position and from tactical test positions |
| FLOP counter | equals a hand calculation on a tiny model, layer by layer |
| Rating pipeline | A-vs-A gives an interval containing 0; simulated players with known Elo gaps are recovered within their intervals at the stated coverage |
| Arena budget enforcement | a player that tries to exceed its tier is caught |
| Benchmark harness | repeated runs of one workload agree within the reported spread |

## 4. Systematic errors to check

Statistical error shrinks with more games; these do not. Each report says
which were checked and how.

- Rules bugs (illegal moves accepted, legal moves missed, wrong game end).
- Colour or first-move bias not cancelled because pairs were broken.
- Opening suite too narrow, or leaked into training data.
- Adjudication rules favouring one playing style.
- Budget accounting that misses work (search overhead, batching, caching).
- Different numerical precision or device between the players compared.
- Evaluation assets used during development until they are "tuned on".
- Training-run variance mistaken for a design difference (section 5).
- Thermal throttling or background load during timing runs (section 7).

## 5. Training variance and selection effects

- A design is not a single trained model. Where budget allows, train at least
  3 seeds per configuration and report the spread. Where it does not, say
  "n = 1 seed" next to the number and treat the result as exploratory.
- **Winner's curse.** The best of many candidates is partly best by luck.
  Re-measure the chosen candidates on fresh games before reporting (INV-8).
- **Multiple comparisons.** When many pairs are compared, state how many and
  correct for it or flag it.
- **No peeking.** Stopping a match when the result looks good inflates error
  rates. Use a fixed game count or a proper sequential test.

## 6. Proxy metrics

Policy accuracy, value error, puzzle solve rate and training loss are cheap
and useful for debugging and early stopping. They are not playing strength.
Decisions are made on Elo; when a proxy is used to choose, its correlation
with Elo in this project is reported with it.

## 7. Measuring compute and speed

Definitions and budget tiers are in [COMPUTE.md](COMPUTE.md); the metrics
recorded and the rule for judging a change are in
[MONITORING.md](MONITORING.md). For any timing measurement:

- state device, precision, batch size, framework version and power state;
- warm up before timing; time many repetitions; report median and spread;
- on the laptop: plugged in, no other heavy process, and note that sustained
  load can throttle;
- measure end to end (what a move actually costs) as well as the isolated
  forward pass.

## 8. Reporting standards

- Every figure is produced by a committed script from raw results; no
  hand-edited plots. Axes are labelled with units, error bars are shown and
  described, and `n` is stated.
- Every table of results names its experiment ID and commit.
- Architecture is explained with a block diagram (Mermaid in Markdown, or a
  scripted figure) plus a table of parameters and FLOPs per block.
- Include concrete examples: positions, the model's move, a short game
  fragment.
- State limitations and what would change the conclusion.
- Write the conclusion as: claim → evidence → uncertainty → decision it
  supports.
