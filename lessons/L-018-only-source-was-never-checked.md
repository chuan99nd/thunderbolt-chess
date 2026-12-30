# L-018 — "The only source" was never checked against the machine

**Situation.** The monitoring plan called `macmon` the only way to see Apple
GPU activity without sudo. The owner declined to install it, so D-010
accepted that GPU use on the Mac would not be sampled.

**Problem.** The claim was the agent's, and it carried no `UNVERIFIED`. The
owner decided with a cost in front of them that was partly wrong.

**What we did.** When the owner asked to watch the GPU, the agent ran the
system's own `ioreg` before answering, idle and under load.

**Result.** It read 0% idle and 96–99% under load, with nothing installed.
D-045 narrows D-010, and the dashboard shows it live.

**Lesson.** "The only way" is a claim about everything else. Try what the
machine already has before telling the owner what a refusal costs.

*2026-12-30 · applied once · D-010, D-045*
