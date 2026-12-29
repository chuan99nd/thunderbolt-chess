# rules/

The xiangqi rules engine: legal moves, check, game end, perft. It is the
ground truth for everything else, so it imports nothing from the package
and is tested against an independent engine (INV-5). Decisions: D-019
(design), D-020 (game-end rules), D-021 (optimization without a stopping
rule).

## Layout

| File | Contents |
| --- | --- |
| `core.c` | all the logic: board, tables, move generation, make and unmake, adjudication, perft |
| `__init__.py` | builds and loads the core; the `Position` class |
| `_build/` | compiled cores, git-ignored, one per source hash |

## Conventions

- Squares are `rank * 9 + file`, 0–89; rank 0 is Red's back rank, file 0 is
  file `a`. A move is the integer `from * 90 + to`.
- Positions and move text use the notation fixed in
  [docs/GLOSSARY.md](../../../docs/GLOSSARY.md).
- `Position.push` refuses an illegal move; inside the core, `make` trusts
  its caller.

## Building

The core is compiled on first import with `$CC` (default `cc`) and cached
under a hash of source, flags, compiler and machine. Set
`THUNDERBOLT_BUILD_DIR` to keep the cache on persistent storage, for
example on Colab. There is no fallback: without a C compiler the import
fails.

## Debugging

`THUNDERBOLT_RULES_DEBUG=1`, set before import, loads the debug build: work
counters (`debug_counters()`) and a consistency check after every make and
unmake. When to use it, and why its timings are never results, is in
[docs/MONITORING.md](../../../docs/MONITORING.md) section 9.

## Changing the core

Every change re-runs the reference tests (INV-5): `uv run pytest`, then
`uv run pytest -m slow`. A speed change also needs a baseline, a
prediction and a measurement (INV-12).

## Known limitations

- Perpetual chase is not implemented; such games are scored as draws
  (D-020).
- A game is limited to 960 plies; `push` raises beyond that.
- The Python boundary costs about 1 µs per call, more than the work
  behind it. Loops that must be fast belong in the core.
