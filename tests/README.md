# tests/

Tests are how this project knows its instruments tell the truth. `uv run
pytest` must be green before every commit, except one of the dashboard alone
(D-046), and before every paid run (INV-9).

## Kinds of test

| Kind | Example | Notes |
| --- | --- | --- |
| Repo integrity | `test_repo_integrity.py` | links resolve, IDs exist, registry matches folders |
| Known-answer | perft counts, hand-computed FLOPs, Elo of a known score | the oracle comes from outside the code under test |
| Statistical | A/A test, recovery of simulated ratings | fixed seeds; assert on intervals, not on point values |
| Equivalence | fast path equals slow reference path | required for every optimization |
| Smoke | full pipeline at toy scale | must finish in seconds |

## Rules

- **The oracle must be independent.** A test whose expected value was produced
  by the code it tests proves nothing. Record where each reference value came
  from.
- **Fast by default.** The default suite runs in well under a minute. Mark
  anything slower with `@pytest.mark.slow`. Every run lists the tests that
  took over a second, so a creeping one is seen.
- **Seed everything.** A flaky test is a bug, in the test or in the code.
- **Test names state the fact checked**, for example
  `test_perft_start_position_depth_3`.
- One test file per package module, named `test_<module>.py`.
- Fixtures shared between files live in `conftest.py`.

**When a test fails,** stop, explain it to the owner and ask; never edit a
test to make it pass (INV-14).

## Which tests to run

Long tests are run for what changed, not for everything (D-026).

| When | Command | Runs |
| --- | --- | --- |
| while working | `uv run pytest --changed` | fast tests the uncommitted changes can reach |
| before a commit of the dashboard alone | nothing: look at the page (D-046) | — |
| before a commit | `uv run pytest` | every fast test |
| before a commit | `uv run pytest --changed -m slow` | slow tests of the changed parts only |
| several commits back | `uv run pytest --changed-since REF` | the same, for everything that differs from `REF` |
| before a paid run, at a phase gate | `uv run pytest -m slow` | every slow test |

`--changed` follows the imports in the source (`changed.py`): a module
selects the tests that import it, directly or through another module; a
file that is not Python stands for its package, so `core.c` selects every
user of `rules`; documents and data select the integrity tests; a change it
cannot place — `pyproject.toml`, `uv.lock`, `conftest.py`, a deleted
module — selects everything. It prints what it chose, and a line
`NO TEST REACHES <file>` for a changed file that nothing tests.

It cannot see a dependency that is not an import: a data file read at run
time, an environment variable, a program started by path from a file whose
name the test does not mention. That is why the whole fast suite still
runs before a commit, and why a test that is not fast must be marked slow.
