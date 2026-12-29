# Thunderbolt Chess

A laboratory for neural xiangqi (Chinese chess) players, built to learn
rigorous ML experimentation and hardware-aware optimization.

**Goal:** the most playing strength (Elo) per unit of compute, under an
explicit compute and money budget — with every claim backed by evidence.

## Start here

| You are | Read |
| --- | --- |
| an AI agent | [AGENTS.md](AGENTS.md), then [docs/STATE.md](docs/STATE.md) |
| a human wanting the big picture | [docs/VISION.md](docs/VISION.md), [docs/ROADMAP.md](docs/ROADMAP.md) |
| looking for results | [experiments/REGISTRY.md](experiments/REGISTRY.md), [reports/](reports/README.md) |
| looking for what was learned | [lessons/](lessons/README.md) |

## Setup

```bash
uv sync
uv run pytest
```

## Status

See [docs/STATE.md](docs/STATE.md). It is the single source of truth for what
is done and what is next.
