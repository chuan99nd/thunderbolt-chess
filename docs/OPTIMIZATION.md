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
8. **Do not trust a part timed alone.** The GPU raises its clock only under
   steady load: the same product ran at 2.2 TFLOP/s on a rested GPU and 4.3
   after three seconds of training. To learn what a part costs, take it out
   of the whole job and see what is saved (section 7, L-019).
9. **Before writing that nothing is left**, split the largest part, forward
   and backward apart, and compare each piece with the best rate seen on
   this machine for that kind of work. A piece far below it stays open
   (L-017).

## 2. Metric, guardrails and rule for training

Measured by `scripts/bench_training.py`.

| What | Metric | Must be |
| --- | --- | --- |
| speed (primary) | samples per second, candidate ÷ baseline, median over paired blocks, 95% bootstrap interval | lower bound above 1.03 |
| same result, in exact arithmetic | weights after 3 steps in double precision, `tests/test_train.py` | relative difference of the update below 1e-9 |
| same result, on the device | relative error of a batch's gradient in float32 against double precision on the CPU | at most 2 × the reference's own error, at fresh weights **and at trained ones** (added 2026-12-30, section 9) |
| same work | model version, samples and their order, batch size, optimizer, schedule, FLOPs | equal by construction: only `train.Execution` differs, or the version's code with the test above |
| playing | time per evaluation, when the change touches a model's code (added 2026-12-30, after `baddbmm` passed every other check) | not slower on CPU or GPU, for one position and for 64 |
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

| 4 | `tiled_attention=1` (D-044), beside 256 per pass | 1.16 | 1.17–1.19 on the network's passes alone (section 6); loader and optimizer are not sped up |
| 5 | linear layers that move less memory, under the same `tiled_attention` setting: query, key and value as one product that the attention kernel reads where it lies, and weights read in memory order | 1.045 | 1.053–1.057 on the network's passes alone (section 8). Judged as one change: they add no setting, and the second alone gave 1.02 |
| 6 | the correction of step 5 below, against the version before step 5 | 1.05 | step 5 as built gave 1.034: autograd's backward pass read the transposed copy against its order. The exploratory version had its own backward pass |

Not candidates: float16 and bfloat16 change the arithmetic, and gave under
10% in the exploratory table of [COMPUTE.md](COMPUTE.md) section 4.
`torch.compile` was 25% slower there.

## 4. Log

| Date | Change | Predicted | Measured ratio [95%] | Guardrails | Verdict | Run |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-30 | 512 samples per pass | 1.00 | 0.986 [0.983, 0.992] | hold | dropped | `20261230T063600447955-benchmark-fffed24` |
| 2026-12-30 | **256 samples per pass** | 1.25 | 1.256 [1.238, 1.271] | hold; memory 5.4 → 2.2 GB | **kept** | `20261230T063600447955-benchmark-fffed24` |
| 2026-12-30 | 128 samples per pass | 1.2 | 1.212 [1.204, 1.227] | hold | dropped: slower than 256 | `20261230T063600447955-benchmark-fffed24` |
| 2026-12-30 | 64 samples per pass | 1.0 | 1.106 [1.101, 1.118] | hold | dropped: slower than 256 | `20261230T063600447955-benchmark-fffed24` |
| 2026-12-30 | batches prepared by a second thread | 1.07 | 1.003 [0.999, 1.012] | hold | dropped, code removed | `20261230T063745060548-benchmark-fffed24` |
| 2026-12-30 | the optimizer's update as one kernel (`fused`) | 1.01 | 1.004 [0.997, 1.023] | hold | dropped, code removed | `20261230T063745060548-benchmark-fffed24` |
| 2026-12-30 | attention by `baddbmm` in place of PyTorch's own | 1.04, from timing attention alone | 1.041 [1.039, 1.044] | gradient holds; **playing is slower**: 10% (CPU) and 15% (GPU) for one position, 65% and 29% for 64 | dropped | exploratory, scratch script, no record |
| 2026-12-30 | 256 per pass against the plain step, afresh | — | **1.272 [1.261, 1.300]** | hold; gradient error 2.1e-7 against 2.5e-7 plain | confirmed | `20261230T064220464628-benchmark-3ef6f68` |
| 2026-12-30 | **own attention kernels** (`tiled_attention`, D-044) | 1.16 | 1.153 [1.147, 1.155] | hold; gradient error 1.9e-7; memory 2.2 → 1.1 GB; playing untouched | **kept**, as predicted | `20261230T071856920717-benchmark-9359744` |
| 2026-12-30 | both against the plain step, afresh | — | **1.472 [1.469, 1.480]** | hold | confirmed | `20261230T071740518155-benchmark-9359744` |
| 2026-12-30 | linear layers forward by `addmm` | — | 1.018 on the network's passes | gradient holds | dropped | exploratory, no record |
| 2026-12-30 | own kernel for the weight gradient of linear layers | — | 1.001 on the network's passes | gradient holds | dropped | exploratory, no record |
| 2026-12-30 | linear layers that move less memory (step 5), as first built | 1.045 | 1.034 [1.033, 1.036] | hold; gradient error 2.0e-7; memory 1.1 GB | below the prediction, explained and corrected in step 6. Five pairs of separate processes, measured first, gave 1.033 [1.015, 1.051]: too wide to decide | `20261230T074811304532-benchmark-126733d` |
| 2026-12-30 | **the same with its own backward pass** (step 6), against the version before step 5 | 1.05 | 1.055 [1.053, 1.056] | hold; gradient error 2.0e-7 (below); memory 1.1 GB; playing untouched | **kept**, as predicted | `20261230T075144764813-benchmark-6892935` |
| 2026-12-30 | everything kept, against the plain step, afresh | — | **1.553 [1.549, 1.557]** | hold | confirmed | `20261230T075248451276-benchmark-6892935` |

The ratio of a row is against what was kept before it. Runs are on the
laptop, 12 to 24 blocks of 3 or 4 steps, about a minute each: they say
nothing about hours of heat (A-037).

## 5. Where it stands

About 4,750 samples per second in two runs, 45% of the ceiling, from 3,068
and 29.3%. The loader waits 1% of a step, so the step is bound by the
GPU.

*The rest of this section was written before the attention kernels; section
7 has the later split.* What is left is mostly not matrix products. Timed alone (exploratory, 256 per
pass, per 1,024 samples): attention 27 ms a layer, of which 13 are the
90 × 90 table — scaling, softmax and two products; feed-forward 12;
the two norms 4. Six layers of these add up to about 260 ms of a step of 266.
Passing over large tables moves memory and counts no FLOPs, so utilization
stays low however well the products run. *Corrected 2026-12-30:* this page
first said that going further means changing the model or the precision.
That was wrong; section 6 shows a way that changes neither.

Why 256 is faster than 512 is **not known**. The linear layers gain most
(5.2 → 3.5 ms), the attention table hardly; a cache that holds the smaller
arrays would do that (`UNVERIFIED`). So the best size is a property of this
model on this machine: another width, GPU or PyTorch version needs step 1
again.

**One reading not explained.** Run `20261230T075248451276-benchmark-6892935` recorded a gradient error of 1.2e-4 for all three variants, the
plain one included, so the double-precision reference was off and not the
variants. Recomputed 29 times, in 20 processes, the reference was the same to
the last bit and the errors were 2.5e-7 (plain) and 2.0e-7 (kept). The cause
is unknown. The script now computes the reference twice and stops if the two
differ.

**A GPU gradient is not repeatable to the last bit**, PyTorch's own included:
36 repeats of one batch gave 36 results, some 1e-7 apart. Two trainings with
the same seed are therefore near, not equal.

## 6. Second round, exploratory, 2026-12-30

Scratch scripts, no run records; the network's forward and backward passes
only, 256 per pass, ratios against what is kept above. Gradient errors are
against double precision, where the kept version has 2.1e-7.

**What the time goes to.** Attention's forward pass takes 1.4 ms per 1,024
samples, forward and backward together 16.6. PyTorch's forward kernel never
writes the 90 × 90 table to memory; its backward pass is made of separate
operations that write and read it, about 1 ms each time.

| Tried | Ratio | Finding |
| --- | --- | --- |
| passes of 192, 320, 384 | 1.005, 0.981, 0.825 | 256 stays |
| `torch.compile` | 0.970 | no |
| query, key and value as one product | 1.00–1.02 | under 3% |
| own backward pass from PyTorch's operations | 0.97–0.99 | still writes the table |
| own Metal kernel, one row of the table per thread | 0.90 | reads each number too often |
| **own Metal kernels in tiles of 8 × 8, forward and backward, no table in memory** | **1.17–1.19** | gradient error 1.9e-7; attention 16.6 → 9.8 ms |
| the same, and layer norm as one kernel each way | 1.22 | gradient error 1.9e-7 |
| the same, and 64 of 1,024 samples on the CPU | 1.25 | 3% for a second device and thread; with 128 samples only 1.06 |

The tiled kernels keep each row's softmax maximum and sum, and the output,
from the forward pass; every tile of the backward pass then recomputes its
part of the table. It does nearly twice the products and is faster, because
products are cheap here and memory is not.

The owner agreed to the attention kernels the same day (D-044). The
milliseconds of single parts above come from short bursts and may be too
high (section 1, step 8); the ratios are of the whole network.

## 7. Linear layers, exploratory, 2026-12-30

What the network's passes save when a part is left out, with the attention
kernels on, out of 235 ms per 1,024 samples:

| Left out | Saves, ms |
| --- | --- |
| linear layers: forward | 43 |
| linear layers: gradient of the input | 38 |
| linear layers: gradient of the weights | 38 |
| linear layers: gradient of the biases | 9 |
| linear layers, all of it | 121 |
| layer norms | 20 |
| GELU | 13 |

Linear layers are half of what is left, and run at about 3.6 TFLOP/s, 66% of
the ceiling, biases included. PyTorch's weight gradient alone reaches 4.3 on
a busy GPU, more than our kernel for it (3.8), which had looked twice as fast
when timed on a rested one. Two attempts gained under 3%.

Open: the forward pass is the slowest of the three products. If all three
ran at 4.3 the step would gain roughly a tenth; no way to get there is known.

## 8. Linear layers again, exploratory, 2026-12-30

Products timed on a GPU kept busy, in TFLOP/s, for 23,040 rows (256 samples):

| Product | 128 → 128 | 128 → 256 | 256 → 128 | 128 → 384 |
| --- | --- | --- | --- | --- |
| forward, `F.linear` | 3.4 | 3.8 | 4.0 | 4.0 |
| the same without bias | 3.8 | 4.2 | 4.3 | 4.3 |
| the same, weight transposed beforehand | 4.3 | 4.7 | 4.8 | 4.9 |
| gradient of the input | 4.3 | 4.8 | 4.7 | 5.0 |
| gradient of the weights | 3.9 | 4.3 | 4.3 | 4.6 |
| the same and of the biases | 3.3 | 3.4 | 3.8 | 3.6 |

So the forward product, the slowest in section 7, loses its time in two
places: it reads the weight against its order in memory, and adds the bias in
a pass of its own. Wider products run faster, which favours one product for
query, key and value.

On the network's passes, against the attention kernels of D-044:

| Tried | Ratio | Finding |
| --- | --- | --- |
| `PYTORCH_MPS_PREFER_METAL=1` | 0.33 | no |
| `PYTORCH_MPS_FAST_MATH=1` | 1.00–1.02 | nothing |
| weights read in order, by `addmm` | 1.019 | |
| query, key, value as one product | 1.031–1.036 | |
| **both** | **1.053–1.057** | step 5 above |
| both, own kernels for forward and weight gradients | 1.070–1.085 | about 3% more |
| both, own kernels, GELU inside the products | 1.141 | |
| the same, and layer norm as one kernel each way | 1.167 | |

The projection as one product was not put into the model's code: playing one
position on the CPU would take 11% longer (1.108 [1.102, 1.116]), though the
GPU would gain 5–11%. It is put in while training only.

A kernel of 32 × 32 blocks ran ten times slower until its loops were unrolled
by a pragma: the arrays of tiles had gone to memory. A kernel that is
unexpectedly slow is checked for that first.

## 9. A defect of the attention kernels, found by a tuning run, 2026-12-30

Run `20261230T092608186741-train-a6aa2a9` (EXP-001 tuning, plain arm, peak
rate 0.01) stopped at step 200: its loss was not a number. Replayed, the
first bad step was 157. Its losses were normal, and its gradient was finite
with PyTorch's layers (norm 0.58) and not with ours.

**Cause.** A board has 90 points, so the last tile of 8 has 6 empty places.
They score 0. Where every real score of a row is under −88, the exponential
of 0 minus the row's maximum overflows in the backward pass, and infinity
times the empty key's zero is not a number. The forward pass excludes the
empty places and was right.

**Correction.** A score less its row's maximum is held at 0 or below, which
is where every real one lies.

**What it did to earlier results: nothing.** The overflow gives a gradient
that is not a number, never a wrong one that looks right, and every other run
stayed finite.

**Why the tests missed it.** They used fresh weights and scores spread around
zero. Relative gradient errors at trained weights, one batch of 1,024
(exploratory, no record):

| Weights | Ours | PyTorch's on the GPU |
| --- | --- | --- |
| the failed step, corrected | 2.3e-6 | 5.3e-5 |
| plain, rate 0.003, 3,000 steps | 1.5e-6 | 2.1e-6 |
| mirrored, rate 0.003, 3,000 steps | 1.9e-6 | 2.5e-6 |
| plain, rate 0.001, 3,000 steps | 2.0e-6 | 2.2e-6 |
| plain, rate 0.0003, 3,000 steps | 2.2e-6 | 1.6e-6 |

Errors are ten times those at fresh weights for both, since scores grow with
training. `tests/test_metal_attention.py` now has rows far below zero.
