"""Tests for the run-record writer, monitoring step M1."""

import math
import subprocess
import time
from pathlib import Path

import pytest

from thunderbolt import monitor

FACTORS = dict.fromkeys(monitor.FACTORS)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A small git repository with one clean commit."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "code.py").write_text("x = 1\n")
    for command in (
        ["git", "init", "-q"],
        ["git", "add", "."],
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "one"],
    ):
        subprocess.run(command, cwd=root, check=True)
    return root


def test_record_round_trips(repo: Path, tmp_path: Path) -> None:
    factors = {**FACTORS, "seeds": [1, 2], "data_recipe": "REC-001@abc"}
    config = {"depth": 5, "nested": {"lr": 0.1}}
    with monitor.start_run(
        tmp_path / "runs",
        "benchmark",
        config=config,
        factors=factors,
        repo=repo,
        baseline="earlier-run",
        experiment="EXP-001",
    ) as run:
        run.log("rules/perft_nodes_per_second", 8.4e7, step=0)
        run.log("train/loss", math.nan, step=1)
        run.event("checkpoint", step=1, path="a.pt")
        run.summarize("rules/perft_nodes_per_second", 8.4e7, n=5, interval=(8.3e7, 8.5e7))
        run.summarize("budget/parameters", 1000, n=1, interval=None)
    record = monitor.read_run(run.directory)

    assert record.run["run_id"] == run.run_id == run.directory.name
    assert record.run["status"] == "completed"
    assert record.run["finished"] >= record.run["started"]
    assert record.run["config"] == config
    assert record.run["baseline"] == "earlier-run"
    assert record.run["experiment"] == "EXP-001"
    assert not record.run["exploratory"] and not record.run["debug"]
    assert [(m["name"], m["step"]) for m in record.metrics] == [
        ("rules/perft_nodes_per_second", 0),
        ("train/loss", 1),
    ]
    assert record.metrics[0]["value"] == 8.4e7
    assert math.isnan(record.metrics[1]["value"])
    assert record.events[0]["event"] == "checkpoint" and record.events[0]["path"] == "a.pt"
    assert record.summary["rules/perft_nodes_per_second"] == {
        "value": 8.4e7,
        "n": 5,
        "interval": [8.3e7, 8.5e7],
    }
    assert record.summary["budget/parameters"]["interval"] is None


def test_provenance_is_complete(repo: Path, tmp_path: Path) -> None:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    with monitor.start_run(
        tmp_path / "runs", "train", config={}, factors=FACTORS, repo=repo
    ) as run:
        pass
    record = monitor.read_run(run.directory).run
    assert record["git"] == {"commit": commit, "dirty": False}
    assert set(record["factors"]) == {"code", *monitor.FACTORS}
    assert record["factors"]["code"] == commit
    assert record["hardware"]["cpu_count"] >= 1 and record["hardware"]["memory_bytes"] > 0
    assert record["hardware"]["machine"] and record["hardware"]["cpu"]
    assert record["versions"]["python"] and "pytest" in record["versions"]


@pytest.mark.parametrize(
    "factors",
    [
        {name: None for name in monitor.FACTORS if name != "seeds"},
        {**FACTORS, "optimizer": "adam"},
    ],
)
def test_every_factor_must_be_named(repo: Path, tmp_path: Path, factors: dict) -> None:
    with pytest.raises(ValueError, match="factors incomplete"):
        monitor.start_run(tmp_path / "runs", "train", config={}, factors=factors, repo=repo)
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("change", ["edit", "untracked"])
def test_dirty_tree_is_refused_unless_exploratory(repo: Path, tmp_path: Path, change: str) -> None:
    (repo / ("code.py" if change == "edit" else "new.py")).write_text("x = 2\n")
    with pytest.raises(monitor.DirtyTreeError):
        monitor.start_run(tmp_path / "runs", "train", config={}, factors=FACTORS, repo=repo)
    with monitor.start_run(
        tmp_path / "runs", "train", config={}, factors=FACTORS, repo=repo, exploratory=True
    ) as run:
        pass
    record = monitor.read_run(run.directory).run
    assert record["exploratory"] and record["git"]["dirty"]


def test_debug_run_is_always_exploratory(repo: Path, tmp_path: Path) -> None:
    with monitor.start_run(
        tmp_path / "runs", "benchmark", config={}, factors=FACTORS, repo=repo, debug=True
    ) as run:
        pass
    record = monitor.read_run(run.directory).run
    assert record["debug"] and record["exploratory"]


def test_failure_is_recorded(repo: Path, tmp_path: Path) -> None:
    with (
        pytest.raises(ZeroDivisionError),
        monitor.start_run(tmp_path / "runs", "train", config={}, factors=FACTORS, repo=repo) as run,
    ):
        run.log("train/loss", 1.0, step=0)
        1 / 0  # noqa: B018
    record = monitor.read_run(run.directory)
    assert record.run["status"] == "failed"
    assert record.events[-1]["event"] == "anomaly"
    assert len(record.metrics) == 1


def test_a_killed_run_can_still_be_read(repo: Path, tmp_path: Path) -> None:
    run = monitor.start_run(tmp_path / "runs", "train", config={}, factors=FACTORS, repo=repo)
    run.event("eval", step=0)
    record = monitor.read_run(run.directory)
    assert record.run["status"] == "running" and record.summary == {}
    assert record.events[0]["event"] == "eval"
    run.finish()


def test_uncatalogued_names_are_refused(repo: Path, tmp_path: Path) -> None:
    with monitor.start_run(
        tmp_path / "runs", "train", config={}, factors=FACTORS, repo=repo
    ) as run:
        with pytest.raises(ValueError):
            run.log("loss", 1.0, step=0)
        with pytest.raises(ValueError):
            run.summarize("misc/thing", 1.0, n=1, interval=None)
    with pytest.raises(ValueError):
        monitor.start_run(tmp_path / "runs", "tuning", config={}, factors=FACTORS, repo=repo)


def test_logging_costs_under_two_percent_of_a_one_millisecond_step(
    repo: Path, tmp_path: Path
) -> None:
    """The always-on budget of MONITORING.md: four metrics on every 1 ms step.

    The cost of a call is timed directly, as the fastest of five batches, so
    the test does not depend on how steady an unrelated workload runs.
    """
    calls, per_call = 20_000, math.inf
    with monitor.start_run(
        tmp_path / "runs", "train", config={}, factors=FACTORS, repo=repo
    ) as run:
        for _ in range(5):
            start = time.perf_counter()
            for step in range(calls):
                run.log("train/loss", 0.5, step)
            per_call = min(per_call, (time.perf_counter() - start) / calls)
    assert 4 * per_call < 0.02 * 1e-3, f"{per_call * 1e6:.2f} µs per call"
    assert len(monitor.read_run(run.directory).metrics) == 5 * calls
