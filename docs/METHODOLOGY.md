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
   Commit it before any result exists. A plan that trains a model says how
   it keeps the loss history and snapshots of section 9.
3. **Smoke.** Run the whole pipeline at toy scale on the laptop (INV-9).
4. **Run.** Execute exactly the plan. Record provenance (INV-6).
5. **Analyse.** Apply the analysis the plan specified. Anything else is
   labelled post-hoc. No verdict on a hypothesis before the assumptions it
   rests on hold ([ASSUMPTIONS.md](ASSUMPTIONS.md), D-041).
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
  adjudication follow one written ruleset (D-020), identical for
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

## 9. Training curves and scaling surveys

Answers one question: **would this model get better if it trained longer,
had more data, were larger, or searched more?** A survey is exploratory
(D-033); what it suggests is confirmed by its own plan.

### Loss history: every training run keeps it

The metrics are those of [MONITORING.md](MONITORING.md) section 3. For the
curve to be readable:

- log against **samples seen and training FLOPs**, not only steps, so that
  runs with other batch sizes or models can be laid over each other;
- evaluate at regular intervals and at every checkpoint of the schedule
  below, per output head, on the frozen validation split **and** on a fixed
  subset of the training data, scored the same way. Their difference is the
  generalization gap;
- record the learning rate beside each point, and the number of passes over
  the unique positions;
- keep the whole history in `metrics.jsonl`, not only the final value.

The probe set and `data/eval/` are not used to decide whether to train
longer: that would be tuning on evaluation assets (INV-8).

### Checkpoint snapshots

Keep checkpoints at exponentially spaced points of one run (1/16, 1/8, 1/4,
1/2 and all of it), with optimizer state so that training can resume. Play
each against the same anchors: one training run gives a curve of Elo
against training compute, and only the matches cost extra.

**Caveat.** Under a decaying learning rate a snapshot is not what a run
planned for that much compute would have produced. A survey either uses a
constant rate after warmup, or says that its snapshots are mid-schedule.

### Search sweep

Play the same weights at 1, 4, 16 and 64 evaluations per move, for players
that have a search. Set against the snapshots, this shows whether compute
buys more in training or at play time. Each point is its own inference
tier: points are read as a curve, not as equal-budget claims (INV-4).

### Reading saturation

Saturation is stated as a number: the fall in validation loss over the last
doubling of samples, beside the spread between seeds (n = 1 is said).

| What the curves show | Likely limit | What would test it |
| --- | --- | --- |
| train and validation both still falling at an undecayed rate | training compute | train longer |
| train falling, validation flat or rising | data | more unique positions, augmentation |
| train and validation flat and close together | model size, or noise in the labels | a larger model on the same data |
| flat only as the learning rate reaches zero | nothing shown | resume from a checkpoint at a higher rate |
| loss falling, Elo flat | the loss has stopped predicting strength | more matches; another target |
| Elo flat against an anchor it always beats or always loses to | the anchor | a closer anchor |

These are diagnoses to test, not conclusions. A loss has a floor that no
model passes: a game's result is not determined by the position, and the
teacher's move is one of several good ones. How high that floor is here is
`UNVERIFIED`.

### Extrapolating

To claim that more compute would help, write the functional form in the
plan, fit it on the smaller points, predict the next doubling, then run it
(INV-12). For loss, `L(x) = L_floor + a * x^(-alpha)` is a first guess. Elo
has a floor and a ceiling: fit a line in `log(compute)` over the middle
part only. Use at least four points, shown on a log axis with intervals.
