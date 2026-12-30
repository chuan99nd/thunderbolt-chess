# EXP-001 — efficiency gate, 2026-12-30: go

The gate of [MONITORING_PLAN.md](../../../../docs/MONITORING_PLAN.md) section
4, for six trainings of about an hour and a half on the laptop. Numbers are
in `preflight.json`, taken from four tuning runs of 11 minutes that had the
machine to themselves: the real model, data and training loop. No probe of
its own was needed.

| Check | Threshold | Found | |
| --- | --- | --- | --- |
| data wait | ≤ 5% of step time | 1.2%, 1.3% at most | pass |
| compute share of step time | ≥ 90% | 98% (exploratory split: passes 218.0 of 221.4 ms) | pass |
| logging | ≤ 2% of step time | one read of the device every 50 steps; a logged sample costs microseconds (`tests/test_monitor.py`) | pass |
| memory | no swap; batch at the knee | 1.1 GB; swap 324 MB before and after; 256 per pass is the knee ([OPTIMIZATION.md](../../../../docs/OPTIMIZATION.md) section 4) | pass |
| hot loop | no avoidable synchronization | none between reports | pass |
| projected cost | within plan and deadline | 1.54 h per run, 9.3 h for six, 0 VND; the plan says about 10 h with tuning | pass |

- **Scoring** 100,000 fixed positions every 500 steps takes 6% of the time.
  It is a measurement the plan asks for (section 7 expected 7%), not
  logging, and is in the projection.
- **Bottleneck:** the GPU. The step uses 45% of its measured ceiling; what
  is left is in OPTIMIZATION.md sections 5 to 8.
- **Heat:** 73 minutes without a pause, no thermal warning, and the last run
  was as fast as the first (4,825 samples per second against 4,812). Hours
  of it are still to be seen (A-037).
- **After these runs** a defect of the attention kernels was corrected
  (OPTIMIZATION.md section 9). Speed was measured again: 4,805 samples per
  second, run `20261230T100209443779-benchmark-0ec7af0`.
