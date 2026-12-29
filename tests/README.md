# tests/

Tests are how this project knows its instruments tell the truth. `uv run
pytest` must be green before every commit and before every paid run (INV-9).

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
  anything slower with `@pytest.mark.slow` and say how to run it.
- **Seed everything.** A flaky test is a bug, in the test or in the code.
- **Test names state the fact checked**, for example
  `test_perft_start_position_depth_3`.
- One test file per package module, named `test_<module>.py`.
