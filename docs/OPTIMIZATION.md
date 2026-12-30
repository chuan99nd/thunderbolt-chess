# Making a computation faster without changing it

The procedure for a change that should only save time or memory, and the log
of every such change tried, the failures included. A change that alters what
is computed (precision, batch size, learning rate, another architecture) is
not an optimization: it is an experiment ([METHODOLOGY.md](METHODOLOGY.md)).
The general rules for judging a change are in
[MONITORING.md](MONITORING.md) section 4; this page applies them to speed.

## 1. Procedure

1. **Name the whole job and time that**, not the part to be improved. For
   training: one step of `thunderbolt.train` on real data, loader, legal
   moves and optimizer included.
2. **Write the reference.** The plainest correct version stays in the code,
   is the default, and is what every faster way is compared with.
3. **Say what must not change** and turn each into a check with a number
   (section 2). If a check cannot be written, the change is not ready.
4. **Predict, commit, then measure** (INV-3, INV-12). One change at a time.
5. **Take turns.** Baseline and candidate alternate in short blocks in one
   process; the ratio is taken within each pair of blocks. Nothing else
   heavy runs. Swap is read before and after.
6. **Keep or drop** by the rule below, and write the row in section 4 either
   way.
7. **Measure the chosen setting afresh** against the reference. The best of
   several is partly luck.

## 2. Metric, guardrails and rule for training

Measured by `scripts/bench_training.py`.

| What | Metric | Must be |
| --- | --- | --- |
| speed (primary) | samples per second, candidate ÷ baseline, median over paired blocks, 95% bootstrap interval | lower bound above 1.03 |
| same result, in exact arithmetic | weights after 3 steps in double precision, `tests/test_train.py` | relative difference of the update below 1e-9 |
| same result, on the device | relative error of a batch's gradient in float32 against double precision on the CPU | at most 2 × the reference's own error |
| same work | model version, samples and their order, batch size, optimizer, schedule, FLOPs | equal by construction: only `train.Execution` differs, or the version's code with the test above |
| memory | GPU memory of the variant alone; swap | at most 1.1 × the reference's; swap does not grow by more than 100 MB |

**Utilization** — `3 × FLOPs per evaluation × samples per second` over the
measured ceiling, 5.47 TFLOP/s (A-031) — says how much could be left. It is
reported, not aimed at: 100% is one product of two large matrices, which no
small model is.

3% is the least worth a setting to maintain: about half an hour of EXP-001.
Of settings within 3% of each other, the simplest is kept.

## 3. Candidates and predictions, 2026-12-30

Written before `scripts/bench_training.py` was run. Each is compared with
what was kept before it.

| Step | Candidate | Predicted ratio | Reasoning |
| --- | --- | --- | --- |
| 1 | `micro_batch` 512, 256, 128, 64 against the whole batch | 1.00, 1.25, 1.2, 1.0 | exploratory: steps of 256 ran 28% faster; why is not known. Smaller parts pay more for starting work on the GPU |
| 2 | `prefetch=2` | 1.07 | the loader took 19 ms of 350 and waits for nothing on the GPU; finding legal moves adds a few |
| 3 | `fused=True` | 1.01, dropped | the update touches 0.84 M numbers; the step reads 1,024 samples through six layers |

Not candidates: float16 and bfloat16 change the arithmetic, and gave under
10% in the exploratory table of [COMPUTE.md](COMPUTE.md) section 4.
`torch.compile` was 25% slower there.

## 4. Log

| Date | Change | Predicted | Measured ratio [95%] | Guardrails | Verdict | Run |
| --- | --- | --- | --- | --- | --- | --- |
