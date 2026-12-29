# Decisions

Append-only log of design choices. Never edit a past entry; supersede it with
a new one that references it. Keep entries short: what, why, what was
rejected, what would make us revisit.

Status values: `accepted`, `provisional` (in force, revisit at the stated
point), `superseded by D-nnn`.

---

## D-001 — Repo operating model

- **Date:** 2026-12-29 · **Status:** accepted · **By:** agent, at owner's request
- **Decision:** `AGENTS.md` is the single canonical agent guide (`CLAUDE.md`
  imports it). Durable context lives in `docs/`; `docs/STATE.md` is the
  catch-up entry point; each folder has a `README.md` with its local rules.
  Stable IDs (`INV`, `D`, `Q`, `EXP`, `R`) are used for cross-references and
  checked by `tests/test_repo_integrity.py`.
- **Why:** sessions are stateless; an agent must be able to resume correctly
  from the repo alone, with one source of truth per fact.
- **Rejected:** per-tool instruction files with duplicated content (drift); a
  session journal (duplicates git history).

## D-002 — Reference inference hardware

- **Date:** 2026-12-29 · **Status:** provisional, confirm in Phase 2 · **By:**
  agent (owner delegated the choice)
- **Decision:** the local MacBook Pro (M4 Pro, 24 GB) is the primary reference
  device for wall-clock measurements. One Colab GPU type, chosen in Phase 2,
  is the secondary reference.
- **Why:** always available, free, and the same physical machine across the
  whole project, so timings stay comparable. Apple Silicon and an NVIDIA GPU
  together cover both optimization targets the owner wants to learn.
- **Rejected:** RTX 40/50 as primary — not owned, and not known to be on
  Colab's menu (`UNVERIFIED`, Q-007).
- **Revisit if:** the owner gets steady access to an RTX card.

## D-003 — Tooling baseline

- **Date:** 2026-12-29 · **Status:** accepted · **By:** agent
- **Decision:** Python 3.12, `uv` for environments, `pytest`, `ruff`. A single
  package `thunderbolt` under `src/`. No ML framework is installed yet.
- **Why:** minimal and standard. The framework is a design decision (Q-005)
  and should not be made by a scaffold.
