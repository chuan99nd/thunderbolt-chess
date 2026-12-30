# L-019 — Timed alone, a part looked twice as slow as it is

**Situation.** Linear layers looked far from the GPU's ceiling: their weight
gradient ran at 1.8–2.9 TFLOP/s when timed alone, against 5.5.

**Problem.** A kernel of our own did it in half the time, and the whole
network did not get faster at all.

**What we did.** Took each part out of the network and measured what was
saved, then timed the same product on a rested GPU and right after training.

**Result.** 2.2 TFLOP/s rested, 4.3 after three seconds of training: the GPU
raises its clock only under steady load. PyTorch's product was the faster
one. The kernel was dropped.

**Lesson.** A speed belongs to the state it was measured in. Find what a part
costs by leaving it out of the real job, and time parts only on a busy GPU.

*2026-12-30 · measured, exploratory · [OPTIMIZATION.md](../docs/OPTIMIZATION.md) section 7*
