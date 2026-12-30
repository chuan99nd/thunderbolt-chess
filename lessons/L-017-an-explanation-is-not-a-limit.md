# L-017 — "What is left cannot be gained" was an explanation, not a measurement

**Situation.** After the first round of speed-ups, training used 37% of the
GPU. The agent wrote that going further meant changing the model or the
precision.

**Problem.** Attention had been timed forward and backward as one number.
Other ways to write it from PyTorch's operations took as long, and the agent
read that as a limit of the machine. It was a limit of those operations. The
sentence carried no `UNVERIFIED`.

**What we did.** The owner said there was more to gain. Timed apart, the
forward pass took 1.4 ms and both together 16.6; the backward pass wrote a
large table to memory again and again, which the forward pass never did.

**Result.** Kernels that never write the table make the network's passes
17–19% faster with the same gradient (exploratory).

**Lesson.** Before saying nothing is left, split the largest part until each
piece can be compared with the best rate seen on the machine for that kind
of work. A piece far below it is a question, not a limit.

*2026-12-30 · measured, exploratory · [OPTIMIZATION.md](../docs/OPTIMIZATION.md) section 6*
