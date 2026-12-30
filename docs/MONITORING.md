# Monitoring

What is recorded about every training and inference run, where it is stored,
and how a change is judged against what was expected of it (INV-12).

Monitoring serves three readers, in this order:

1. **The agent closing a loop** — did my change do what I predicted, and did
   it break anything?
2. **The owner deciding** — which candidate, which direction, is the money
   well spent?
3. **A later session auditing** — can this number be trusted and reproduced?

This file is the contract. The implementation is the `monitor` module, the
first instrument built in Phase 1 ([ROADMAP.md](ROADMAP.md)). The tool stack,
the resource-efficiency model, the pre-flight gate and the build order are in
[MONITORING_PLAN.md](MONITORING_PLAN.md).

## 1. Principles

- **Files are the source of truth.** Metrics are written as plain,
  append-only records in the run directory. Dashboards, plots and tables are
  generated from those files and can always be regenerated. Nothing lives
  only in a terminal, a notebook output or a dashboard.
- **Every metric is catalogued.** Name, unit, which direction is better, and
  how it is measured are defined in section 3 before the metric is logged. No
  ad-hoc names.
- **Every number has an uncertainty** appropriate to its kind (section 5).
- **Measure the observer.** Monitoring costs compute. Always-on logging must
  stay under 2% of run time, measured; profiling is on demand only, and
  profiled runs are never used for timing results. Instrumentation that
  cannot stay under that budget is not thinned out: it moves to the debug
  level, which is absent from normal runs (section 9).
- **Fail fast.** A run that has gone wrong stops itself (section 6); on paid
  compute a broken run is money burned.

## 2. Run record

One directory per run, written by one code path for training, matches and
benchmarks alike:

```
runs/<run_id>/
  run.json        provenance (INV-6), the run's factors, status, links to baseline and experiment
  metrics.jsonl   one record per line: name, value, step, wall_time
  events.jsonl    discrete events: eval, checkpoint, saving, resumed, anomaly
  summary.json    headline metrics with uncertainty and n; the comparison input
  profile/        profiler output, only for profiled runs
```

**Factors.** `run.json` lists everything that could explain a difference
between two runs, each as an ID or hash: code commit, model config, training
config, data recipe (with every lot hash and the input encoding version),
seeds, budget tier, search and inference settings, precision and device,
evaluation assets. Two runs are compared by diffing these.

`runs/` is git-ignored and may live on Colab. Therefore `run.json` and
`summary.json` of every registered run are copied into the experiment's
`results/<run_id>/` and committed; `metrics.jsonl` is committed compressed when
small, otherwise referenced by path and SHA-256. `scripts/publish_run.py` does
this; one folder per run means results from several machines merge in git
without a conflict (D-038). A later session must be able to
judge a run without access to the machine that produced it.

## 3. Metric catalog

Levels: **L0** always on, cheap · **L1** periodic (every N steps, or per
evaluation) · **L2** on demand (profiling) · **D** debug build only,
compiled out of every normal run (section 9).

### Training — `train/`

| Metric | Level | Why it is watched |
| --- | --- | --- |
| loss, total and per output head | L0 | learning at all; which head is stuck |
| loss on a fixed training subset, scored like validation; passes over the unique positions | L1 | generalization gap; whether data or compute is the limit ([METHODOLOGY.md](METHODOLOGY.md) section 9) |
| learning rate, gradient norm, update-to-weight ratio | L0 | optimizer health, instability early warning |
| validation loss, policy top-1/top-k accuracy, value error (frozen split) | L1 | generalization; gap to training loss |
| on the frozen probe set: probability mass on legal moves, policy entropy, value calibration | L1 | does it know the rules; is it over- or under-confident |
| weight and activation statistics per block (norms, dead or saturated units) | L1 | where capacity is wasted |
| samples per second; step time split into data, forward, backward, optimizer | L0 | training throughput and its bottleneck |
| device utilization, peak memory | L0 | whether the hardware is being used |
| cumulative training FLOPs | L0 | position on the training budget axis |
| cumulative wall-clock, compute units, VND | L0 | cost against the plan's estimate |
| NaN/Inf count, anomaly events | L0 | fail-fast triggers |

### Inference — `infer/`

Mirrors standard LLM-serving practice, mapped to move selection:

| Metric | Level | Serving analogue |
| --- | --- | --- |
| latency per move: p50, p95, p99 | L0 | latency percentiles |
| cold start: time to first move, model load time | L1 | time to first token |
| time per network evaluation | L0 | time per output token |
| positions per second against batch size | L1 | throughput against concurrency |
| evaluations per move, FLOPs per move, tier compliance | L0 | budget use; violations are errors |
| utilization = achieved FLOP/s ÷ device peak | L1 | gap between theoretical and real |
| roofline position: arithmetic intensity, compute- or memory-bound | L2 | performance model |
| op-level profile: share of time per operation, top hot spots | L2 | hot kernels |
| framework and CPU overhead share (dispatch, data movement) | L2 | launch overhead |
| peak memory | L0 | — |

### Quality after optimization — `quality/`

Any inference optimization (precision, quantization, compilation, pruning,
search changes) must show strength was preserved, against the unoptimized
reference at the same budget tier:

| Metric | Level |
| --- | --- |
| move agreement with the reference; policy divergence; value error change | L1 |
| Elo difference to the reference, with interval | L1 |

### Strength — `strength/`

| Metric | Level |
| --- | --- |
| Elo with interval, against anchors and in round-robin | L1 |
| score by colour, draw rate, game length, termination reasons | L1 |
| illegal-move attempts (must be zero, or the masked rate if masking is used) | L0 |
| strength by game phase; error rate against a reference engine (Q-006) | L1 |

### Rules engine — `rules/`

The engine itself logs nothing in a normal run; its speed is measured from
outside by a benchmark, and its internals only in the debug build.

| Metric | Level | Why it is watched |
| --- | --- | --- |
| perft leaf nodes per second, at a fixed position and depth | L1 (benchmark) | speed of move generation; the primary metric of every rules-engine optimization |
| time per call from Python: legal moves, push and pop | L1 (benchmark) | what a Python caller pays, which the boundary dominates |
| work counters: nodes, generation calls, pseudo-legal moves, legal moves, legality tests, attack tests, makes, captures | D | explain a speed change by the work it removed, for example legality tests per node |
| self-checks run and failed: hash and king squares recomputed from the board after every make and unmake | D | catch a corrupted incremental state at the move that caused it; failures must be zero |

### Resources — `sys/`

Sampled about once a second in every run; what each counter does and does not
mean is in [MONITORING_PLAN.md](MONITORING_PLAN.md) sections 2 and 3.

| Metric | Level |
| --- | --- |
| host CPU per core, memory, swap, memory pressure, disk and network I/O | L0 |
| GPU memory used and peak; on CUDA also GPU busy time, power, temperature | L0 |
| on the Mac: memory-pressure level, thermal warnings, compute share of step time (no GPU counters, D-010) | L0 |
| SM throughput, cache hit rates, memory-bandwidth throughput, tensor-pipe use | L2 |
| bottleneck class and utilization against the measured ceiling | L1 (pre-flight gate) |

### Budget — `budget/`

The budget card of [COMPUTE.md](COMPUTE.md) section 2, as metrics: every
field is logged twice, as the estimate made beforehand and as the measured
value, together with their ratio.

| Metric | Level |
| --- | --- |
| parameters, bytes, FLOPs per evaluation | once per model |
| evaluations per move, sequential steps per move, network FLOPs per move (mean, max), non-network CPU-ms per move | L0, every game |
| samples seen, training FLOPs, tuning overhead | L0 |
| measured ÷ estimated, per field; outside 0.5–2 raises a surprise event | L1 |

### Data — `data/`

Written once per dataset into its manifest; definitions in
[COMPUTE.md](COMPUTE.md) section 8.

| Metric | Level |
| --- | --- |
| size, unique positions, duplicate rate, coverage by phase and opening, outcome balance | once per dataset |
| teacher setting and strength, label noise, leakage against evaluation assets | once per dataset |
| generation CPU-hours; yield on the fixed reference model | once per dataset |

### Context — `system/`, `cost/`

Hardware, power and thermal state, library versions, device and precision;
compute units, VND and hours. Recorded once per run in `run.json`.

## 4. Judging a change

The loop every change goes through, whether it is a new architecture or a
one-line speed-up. This is what lets an agent improve the system without
fooling itself.

1. **Baseline and factor diff.** Name the run the change is compared with;
   the current baseline per tier is listed in [STATE.md](STATE.md). State
   which factors are meant to differ and which are held equal. After the
   run, the compare tool diffs the two factor lists: the actual diff must
   equal the declared one. Any undeclared difference — a different data
   recipe, another seed rule, a newer commit — is a confound, and the result
   cannot be attributed to the change until it is removed.
2. **Predict.** Before measuring, write in the plan: the primary metric and
   the predicted change with its reasoning; the smallest effect that would
   matter; and the **guardrails** — metrics that must not get worse, each
   with a tolerance margin.
3. **Measure.** Baseline and candidate through the same harness. For timing,
   interleave them (A, B, A, B …) so drift and thermal state cancel.
4. **Verdict per metric.** With `d` = candidate − baseline, signed so that
   positive is better, and its 95% interval `[lo, hi]`:

   | Verdict | Condition |
   | --- | --- |
   | improved | `lo > 0` |
   | regressed | `hi < 0` |
   | equivalent | interval lies inside ± the declared margin |
   | inconclusive | anything else; report the interval |

   "No quality loss" is a claim of **equivalence** and needs the interval
   inside the margin. Failing to detect a difference is not evidence of none.
5. **Against the prediction.** `as predicted` if the prediction lies in
   `[lo, hi]`; otherwise `better than predicted` or `worse than predicted`.
6. **Decide.** Accept only if the primary metric improved (or is equivalent,
   for a pure refactor) and every guardrail holds. Otherwise revert, or leave
   the change off by default. The result is registered either way (INV-7).
7. **Learn.** A result outside the predicted interval is a surprise, and a
   surprise is explained before anything is built on it: the model of the
   system was wrong somewhere. It is logged in
   [lessons/](../lessons/README.md) as a lesson. Predictions and outcomes accumulate in the
   registry so calibration over time is visible.

## 5. Uncertainty by kind of metric

| Kind | Source of uncertainty | How it is estimated |
| --- | --- | --- |
| Strength (Elo, score) | game outcomes | pair-level interval ([METHODOLOGY.md](METHODOLOGY.md) section 2) |
| Timing, throughput | system noise, thermal drift | repeated interleaved runs; median and bootstrap interval |
| Training curves, final loss | seed and data order | spread across seeds; with one seed, small differences are not claims |
| Counts (FLOPs, parameters, bytes) | none | exact; any change is real |

## 6. Automatic stops

A run stops itself and writes an `anomaly` event when: a loss is NaN or Inf;
the loss diverges past a set multiple of its running minimum; throughput
falls well below the smoke-test estimate; projected cost exceeds the plan's
estimate by 50%; or a player emits an illegal move. Thresholds are part of
the run config.

## 7. The owner's view

A read-only page served from the checkout (D-038):
`uv run python scripts/dashboard.py`. Built: the model's architecture and
cost, its input, every dataset (how it was made, schema, coverage, labels,
games), the experiment's plan, the machine's CPU, cores, GPU and memory over the last hours (D-047), and panels 3 and 4 below without the
verdicts. The others wait for results to show:

1. **North star** — Elo against FLOPs per move, and against ms per move, with
   intervals, for every model and tier.
2. **Budget** — compute units and VND spent against the cap, with forecast.
3. **Runs** — recent runs, status, headline metrics, verdict against
   prediction.
4. **Training** — overlaid curves for selected runs.
5. **Inference** — latency distribution, throughput against batch size,
   utilization, hot spots.
6. **Calibration** — predicted against observed effect for past changes.
7. **Decisions** — questions awaiting the owner, and the decision index with
   status ([DECISIONS.md](DECISIONS.md)).

When the owner is asked to decide, the dashboard is accompanied by a decision
brief in the format given in [DECISIONS.md](DECISIONS.md).

## 8. Profiling tools

Chosen in D-006 and listed in [MONITORING_PLAN.md](MONITORING_PLAN.md)
section 1: the framework's own profiler first; vendor tools (Nsight Compute
on CUDA, Instruments on Metal) when it cannot explain a gap between FLOPs and
time. Exact metric names are confirmed on the installed tool version
(`ncu --query-metrics`) before use, not taken from memory.

## 9. Debug instrumentation

Some measurements sit inside a hot loop, where even a counter costs more
than the 2% allowed to always-on logging. They are level **D**: built into
a separate debug build and absent from the normal one, so a normal run
pays nothing for them. The rules engine is the first user (D-019):
`THUNDERBOLT_RULES_DEBUG=1`, set before import, loads its debug build.

What is on in each kind of run:

| | Normal run | Debug run | Profiled run |
| --- | --- | --- | --- |
| L0 and L1 metrics | on | on | on |
| automatic stops (section 6) | on | on | on |
| L2 profiler | off | off | on |
| D work counters | off | on | off |
| D self-checks | off | on | off |
| timing usable as a result | yes | no | no |

- **A debug run is never a result.** Its record carries `debug: true` and
  it is exploratory: no timing, throughput or cost number from it is
  reported or compared. The debug build of the rules engine ran perft
  about 9 times slower than the normal one (84.5 against 9.4 million leaf
  nodes per second, median of 5, laptop, 2026-12-29, exploratory).
- **Switch debug on** after any change to the instrumented code (the test
  suite does this for the rules engine); when a known-answer test fails;
  when a game record or a dataset looks wrong; and when a speed change
  needs explaining, by comparing work counts before and after.
- **Leave it off** for benchmarks, matches, data generation and training.
  If a normal run needs a number that only the debug build has, the number
  is taken in a separate debug run on the same inputs.
- **Counters and self-checks share one switch.** A debug run is not timed,
  so the self-checks' cost does not matter there. They are split only if a
  debugging session becomes too slow to use (INV-10).
- **Counts are exact** (section 5): the same input gives the same counts,
  so a changed count is a changed algorithm, not noise.
- **Proof that it is off.** A test asserts that the normal build reports
  every counter as zero, and that the debug build's self-checks all pass.
