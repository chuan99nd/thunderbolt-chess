# notebooks/

Colab launchers only. A notebook here does four things and nothing else:

1. check out this repo at a **specific commit**;
2. install the environment;
3. call a script from `scripts/` with a committed config;
4. copy results and checkpoints to persistent storage.

## Rules

- **No logic in notebooks.** Anything worth keeping is code in
  `src/thunderbolt/` with a test. A notebook that cannot be replaced by three
  shell commands is doing too much.
- **Commit notebooks with outputs cleared.**
- **Before starting a paid runtime**, the rules in
  [docs/COMPUTE.md](../docs/COMPUTE.md) section 5 apply: pre-flight checklist
  done, cost estimated, checkpointing on, ledger row afterwards.
- **Stop the runtime** when the job ends.
