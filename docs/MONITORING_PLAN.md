# Monitoring plan

How the contract in [MONITORING.md](MONITORING.md) will be built: the tool
stack (D-006), the resource-efficiency model, the pre-flight gate that runs
before long or costly runs, and the build order. **Step M1 is built**
(`src/thunderbolt/monitor.py`), and part of M7; the rest is not. A later session continues
from section 7 in order; it does not re-open the choices unless a fact below turns out wrong.

Facts are from primary documentation read on 2026-12-29 (section 8). Anything
not confirmed on our own machines is tagged `UNVERIFIED`.

## 1. Stack

| Layer | Choice | Why |
| --- | --- | --- |
| Source of truth | our run record: `run.json`, `metrics.jsonl`, `events.jsonl`, `summary.json` | plain files an agent can read from a terminal, diff, commit, and copy from Colab to the laptop |
| Reading and comparing | a small CLI in `scripts/` over those files (list, show, compare, verdict) | no database, no server; JSON out for agents, tables for people |
| Host metrics | `psutil` | CPU per core, memory, swap, disk and network I/O on both macOS and Linux |
| NVIDIA metrics | NVML through `nvidia-ml-py`; `torch.cuda` peak-memory counters | the official low-overhead counters; no root needed |
| Apple metrics | built-in commands only: `sysctl` memory-pressure level, `pmset -g therm`, `torch.mps` memory counters | no third-party tool on the laptop (D-010); power and temperature are therefore not sampled on the Mac; GPU busy time can be read from `ioreg` (D-045) |
| Op-level profiling | `torch.profiler` | per-operator CPU and CUDA time, memory, Chrome-trace export |
| GPU hardware counters | Nsight Compute (`ncu`), CUDA only, on demand | the only source of SM, cache and memory-bandwidth counters |
| Rules-engine internals | the debug build of the C core: work counters and self-checks, off by default ([MONITORING.md](MONITORING.md) section 9) | compiled out of normal runs, so they cost nothing there; the counts say which work a speed-up removed |
| Owner's dashboard | a small local web server over the run files (D-038); `matplotlib` for report figures | curves and shapes can be explored; nothing is stored in it |
| Live curves (optional) | TensorBoard, as a second sink of the same writer | mature, offline, built into Colab; copying a run folder is the import |

The framework is PyTorch (D-015): one code base on CUDA and on the Apple
GPU, and the richest profiling tools.

**Considered and not chosen:**

- *Trackio* — local-first, SQLite, and the best agent-facing CLI of the
  trackers reviewed. But it is beta ("DB schema may change"), and no
  documented way was found to merge a store written on Colab into a local
  one. Since our own files are the source of truth, its main advantage is
  already covered. Revisit when it is stable.
- *MLflow* — capable, with built-in system metrics, but needs a server and a
  database, and its file store is being deprecated. Too heavy for one laptop.
- *Weights & Biases* — hosted; run data would leave the machine.
- *Aim* — maintenance status unclear.
- *macmon* — reads Apple GPU activity, power and temperature without sudo,
  but is a third-party tool on a private macOS interface. The owner decided
  against installing it (D-010); GPU activity alone is in `ioreg` (D-045).
- *DCGM* — has exactly the SM and memory-bandwidth fields wanted, but needs a
  root host engine and conflicts with Nsight tools. Not available to us.

## 2. What the counters do and do not say

These shaped the plan and are easy to get wrong:

- **"GPU utilization" is not efficiency.** NVML's `utilization.gpu` is the
  share of time during which at least one kernel was running. One small
  kernel on a few SMs can read 100%. It detects an idle GPU; it cannot show
  a well-used one.
- **`utilization.memory` is not memory used or bandwidth achieved.** It is
  the share of time device memory was being read or written.
- **SM activity, occupancy, cache hit rates and memory bandwidth come only
  from a profiler** (Nsight Compute). They are per-kernel, need kernel replay,
  and are therefore on-demand measurements, never always-on.
- **`torch.profiler` does not see the Apple GPU.** Its activities are CPU,
  CUDA and a few others; MPS is not among them. On the Mac it shows
  operator time on the CPU side only. GPU-side timing needs
  `torch.mps.profiler` signposts viewed in Instruments, which needs full
  Xcode — not installed on the laptop (checked: `xctrace` absent). Q-009.
- **`with_flops` in the profiler is an estimate** for matrix multiply and 2D
  convolution only. It is not our FLOP counter.
- **The Mac has no GPU-activity counter in this stack** (D-010). GPU use
  there is inferred from the step-time split and from how throughput scales
  with batch size; throttling from `pmset -g therm` and throughput drift.

## 3. Resource-efficiency model

For each resource: is it the bottleneck, and is it being used well? "Cheap"
signals are always on; "deep" signals are taken on demand in the pre-flight
gate or during optimization work.

| Resource | Cheap signal | Deep signal | Where it bites here | Usual remedy |
| --- | --- | --- | --- | --- |
| Host CPU | per-core use; share of step time spent waiting for data | `torch.profiler` CPU view; a sampling profiler | data loading; search and move generation; Python overhead | pre-encode data as tensors; more workers; vectorize |
| CPU caches (L1, L2) | positions per second as the working set grows | hardware counters, where available | rules engine and search tree on the laptop | compact board encoding; arrays over pointers |
| System memory | RSS, swap, memory pressure | allocation trace | 24 GB shared by CPU and GPU on the Mac | smaller batch; memory-map the dataset |
| Storage and network I/O | read rate; data-wait share | — | datasets on mounted cloud storage | copy data to local disk first |
| Host-to-device transfer | time in the copy step | `torch.profiler` | every batch | pinned memory; move once per batch, not per sample |
| GPU busy time | CUDA: NVML `utilization.gpu`. Mac: compute share of the step-time split; `ioreg` device utilization, live on the dashboard only (D-045) | — | a starved GPU | fix the input pipeline first |
| GPU SMs | — | `ncu`: SM throughput, active warps | batches too small to fill the GPU | larger batch; fewer, bigger kernels |
| Tensor cores / precision | configured precision | `ncu`: tensor pipe throughput | mixed precision not actually engaged | enable and verify the precision the GPU accelerates |
| GPU caches and memory bandwidth | NVML `utilization.memory` (coarse) | `ncu`: L1/TEX and L2 hit rate, DRAM throughput | wide activations, many elementwise passes | fuse operations; lower precision; smaller activations |
| GPU memory capacity | peak allocated and reserved against total | allocator summary | batch size ceiling | raise batch to the throughput knee |
| Kernel launch and framework overhead | steps per second flat as batch shrinks | `torch.profiler`: kernel count, CPU time between kernels, sync points | small models, which is what this lab trains | compile the model; remove `.item()`-style syncs from the hot loop |
| Power and heat | CUDA: NVML power and temperature. Mac: `pmset -g therm`; throughput drift over repeated blocks | — | throttling on the laptop | plugged in; note the state in the run record |

**The summary number** is utilization against a measured ceiling:

```
utilization = achieved FLOP/s / ceiling FLOP/s of the device at that precision
```

Ceilings are measured, not taken from spec sheets: a large matrix multiply
for the compute ceiling and a large copy for the memory-bandwidth ceiling, on
each device, recorded in [COMPUTE.md](COMPUTE.md). Together with the model's
FLOPs and bytes moved per step they place a workload on a roofline: bound by
compute, by memory bandwidth, or by neither — in which case the loss is
overhead or starvation.

## 4. Pre-flight efficiency gate

Run before any job estimated above 1 hour or above 10 compute units.
Shorter runs skip it. It answers two questions before the money is spent:
*is the hardware being used well?* and *what will this run cost in VND and
in hours?* The gate itself is capped at about 10 minutes and at 10% of the
run it protects (provisional).

Sessions whose whole purpose is measurement — the gate, step M9, comparing
runtimes for Q-007 — are not gated. They are planned, capped and logged in
the ledger like any paid session.

Steps, on the target hardware with the real model and data:

1. **Environment.** Device, precision, compile settings, library versions;
   which counters are readable here (NVML and `ncu` on CUDA; built-ins on the Mac).
2. **Batch sweep.** Throughput and peak memory across batch sizes; pick the
   knee of the curve.
3. **Step-time split** at that batch: data wait, transfer, forward, backward,
   optimizer, logging — with device synchronization so the split is real.
4. **Sampler summary.** GPU busy time, memory headroom, CPU saturation, swap,
   power and temperature.
5. **Profile** about 20 steps: top operators, kernel count, CPU overhead
   share, sync points.
6. **Hardware counters** (CUDA, if `ncu` works): SM throughput, DRAM
   throughput and cache hit rates for the three hottest kernels.
7. **Classify the bottleneck:** input-bound, overhead-bound,
   memory-bandwidth-bound, compute-bound, or capacity-bound; report
   utilization against the ceiling.
8. **Project.** Samples per second → hours, compute units, VND and finish
   time, for this runtime and for each alternative measured.

**Go when** (provisional starting values, to be calibrated in Phase 1):

| Check | Threshold |
| --- | --- |
| data wait | ≤ 5% of step time |
| GPU busy time (CUDA); compute share of step time (Mac) | ≥ 90% |
| logging and monitoring | ≤ 2% of step time |
| memory | no swap, no memory pressure; batch at the throughput knee |
| hot loop | no avoidable synchronization points |
| projected cost and duration | within the plan's estimate and deadline |

A compute-bound job at high utilization passes: it is limited by the
hardware, which is the goal. Otherwise fix the largest bottleneck and run
the gate again; each fix is a change under INV-12, with a prediction. The
gate's output (`preflight.json` and a short `preflight.md`) is committed in
the experiment's `results/`, with the go/no-go.

## 5. Money against time

Both matter (D-007). Every plan states a budget in VND **and** a deadline in
wall-clock hours. The gate's projection gives cost and duration per runtime:

- choose the **cheapest runtime that meets the deadline**;
- a faster, dearer GPU is right when it is cheaper *per sample*, or when the
  deadline cannot otherwise be met — then the plan states the extra cost;
- optimization effort stops when the saving it can still buy is smaller than
  the time it costs: an optimization must pay for itself within the runs
  that remain (the rules engine is exempt by D-021, paused by D-042);
- owner waiting time counts: a run split over sessions records wall-clock
  from first start to last finish, not only compute hours.

## 6. Model quality and what is kept

- **Probe set.** One frozen, hashed set of positions (INV-8) on which every
  checkpoint is scored identically: policy accuracy, value error, value
  calibration, policy entropy, probability mass on legal moves. Cheap, so it
  runs at every evaluation.
- **Strength.** Elo matches at milestones only (they are expensive), at
  log-spaced training steps, so that strength-against-training-compute
  curves exist for every model.
- **Checkpoints.** Keep the latest, the best on the probe set, and the
  milestones; delete the rest. Those kept after the run are registered in
  the model store (D-024, [models/README.md](../models/README.md)), whose
  manifest holds step, size, SHA-256 and the run's record. On Colab working
  checkpoints are copied to persistent storage at every save, since a
  runtime can vanish.
- **What reaches git.** `run.json`, `summary.json`, the gate output and
  compressed metrics when small, and model manifests. Never checkpoints
  (INV-7 applies to the manifest, which is committed).

## 7. Build order

Each step lands with its test (INV-10) and is used by the next. M1–M8 are
Phase 1 and run on the laptop at no cost. M9 waits for the first Colab
session, whenever that is, and is not part of the Phase 1 gate.

| Step | Deliverable | Acceptance test |
| --- | --- | --- |
| M1 (built) | run-record writer, provenance and factor capture | round trip; factors complete; refuses a dirty tree unless exploratory; overhead under 2% on a tight loop, taken as four metrics on every 1 ms step |
| M2 | system sampler: `psutil`, NVML on CUDA, macOS built-ins on the Mac, each optional | fake back-ends; "unavailable" is never recorded as zero |
| M3 | change verdict (pure functions), factor diff, and the compare CLI | known-answer cases for improved, regressed, equivalent, inconclusive; an undeclared factor difference is reported as a confound |
| M4 | step-time split timer | synthetic delays recovered within tolerance |
| M5 | ceiling microbenchmarks, on the laptop | repeat runs agree within the reported spread; values recorded in COMPUTE.md |
| M6 | pre-flight gate script | a deliberately slow loader is classed input-bound; a tiny batch overhead-bound |
| M7 (in part) | dashboard server: model, plan, runs and curves built; strength, budget, inference and calibration panels not | serves what the run files hold; every panel from fixture runs |
| M8 | optional TensorBoard sink | same values in both sinks |
| M9 | first Colab session: check `ncu`, `perf`, NVML; measure that runtime's ceilings | availability and ceilings recorded in COMPUTE.md, `UNVERIFIED` tags cleared |

Dependencies arrive with the step that needs them: `psutil` (M2),
`nvidia-ml-py` (M2, Linux only), `torch` (M4), `matplotlib` (M7),
`tensorboard` (M8). No step needs `macmon` or Xcode (D-010, Q-009).

## 8. Sources

Read 2026-12-29.

| Claim | Source |
| --- | --- |
| meaning of `utilization.gpu` and `utilization.memory` | <https://docs.nvidia.com/deploy/nvml-api/structnvmlUtilization__t.html> |
| SM, cache, DRAM and tensor-pipe metrics; replay and overhead; root or non-admin profiling needed | <https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html> |
| DCGM profiling fields, root requirement, conflict with Nsight | <https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html> |
| `ncu` reported working on a Colab T4 (one community report, `UNVERIFIED`) | <https://github.com/aryansahrawat16/gpu-kernels> |
| profiler activities, `with_flops` scope (PyTorch 2.16) | <https://docs.pytorch.org/docs/2.16/profiler.html> |
| `torch.mps` memory counters and signpost profiler | <https://docs.pytorch.org/docs/2.16/mps.html> |
| macmon: what it would have provided (considered, not installed) | <https://github.com/vladkens/macmon> |
| Trackio storage, CLI, beta status | <https://huggingface.co/docs/trackio/index> |
| MLflow back-end stores and system metrics | <https://mlflow.org/docs/latest/ml/tracking/system-metrics/> |
| TensorBoard offline, event files | <https://github.com/tensorflow/tensorboard> |
