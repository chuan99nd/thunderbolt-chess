"""Tests for the run-record writer, monitoring step M1."""

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import pytest

from thunderbolt import monitor

FACTORS = dict.fromkeys(monitor.FACTORS)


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


@pytest.fixture
def lab(repo: Path) -> Path:
    """The small repository with one experiment folder, committed."""
    folder = repo / "experiments" / "EXP-001-toy"
    folder.mkdir(parents=True)
    (folder / "plan.md").write_text("plan\n")
    commit(repo, "plan")
    return repo


def commit(repo: Path, message: str) -> None:
    name = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", *name, "commit", "-qm", message], cwd=repo, check=True)


def finished_run(repo: Path, runs: Path, **more: object) -> Path:
    factors = dict.fromkeys(monitor.FACTORS)
    options = {"experiment": "EXP-001", "factors": factors, "config": {}, "repo": repo} | more
    with monitor.start_run(runs, "train", **options) as run:
        run.log("train/loss", 2.5, step=1)
        run.summarize("train/loss", 2.5, n=1, interval=None)
    return run.directory


def test_a_published_run_reads_back_and_is_final(lab: Path, tmp_path: Path) -> None:
    run = finished_run(lab, tmp_path / "runs")
    target = monitor.publish(run, lab)
    assert target == lab / "experiments" / "EXP-001-toy" / "results" / run.name
    assert monitor.read_run(target) == monitor.read_run(run)
    assert monitor.publish(run, lab) == target  # again, and nothing changes
    (run / "summary.json").write_text("{}")
    with pytest.raises(FileExistsError, match="never edited"):
        monitor.publish(run, lab)


def test_results_of_two_machines_merge_without_a_conflict(lab: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    subprocess.run(["git", "clone", "-q", str(lab), str(other)], check=True)
    names = set()
    for machine in (lab, other):
        run = finished_run(machine, tmp_path / f"runs-{machine.name}")
        monitor.publish(run, machine)
        commit(machine, "results")
        names.add(run.name)
    pull = ["-c", "user.name=t", "-c", "user.email=t@example.com", "pull", "-q", "--no-rebase"]
    subprocess.run(["git", *pull, "--no-edit"], cwd=other, check=True)
    results = other / "experiments" / "EXP-001-toy" / "results"
    assert {path.name for path in results.iterdir()} == names and len(names) == 2


def test_what_is_not_a_result_is_not_published(lab: Path, tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    with pytest.raises(ValueError, match="names no experiment"):
        monitor.publish(finished_run(lab, runs, experiment=None), lab)
    with pytest.raises(ValueError, match="0 experiment folders"):
        monitor.publish(finished_run(lab, runs, experiment="EXP-009"), lab)
    with pytest.raises(ValueError, match="debug run"):
        monitor.publish(finished_run(lab, runs, debug=True), lab)
    options = {"config": {}, "factors": dict.fromkeys(monitor.FACTORS), "repo": lab}
    run = monitor.start_run(runs, "train", experiment="EXP-001", **options)
    with pytest.raises(ValueError, match="still marked running"):
        monitor.publish(run.directory, lab)
    run.finish()


def test_metrics_too_large_for_git_are_left_out_by_hash(
    lab: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(monitor, "_PUBLISH_BYTES", 10)
    run = finished_run(lab, tmp_path / "runs")
    target = monitor.publish(run, lab)
    left = json.loads((target / "metrics.elsewhere.json").read_text())
    assert left["sha256"] == hashlib.sha256((run / "metrics.jsonl").read_bytes()).hexdigest()
    assert monitor.read_metrics(target) == []


def test_a_run_being_written_is_read_up_to_its_last_whole_line(repo: Path, tmp_path: Path) -> None:
    run = finished_run(repo, tmp_path / "runs")
    with (run / "metrics.jsonl").open("a") as handle:
        handle.write('{"name": "train/lo')
    assert len(monitor.read_metrics(run)) == 1


def test_a_killed_run_goes_on_under_its_own_id(repo: Path, tmp_path: Path) -> None:
    start = {"config": {"betas": (0.9, 0.999)}, "factors": FACTORS, "repo": repo}
    run = monitor.start_run(tmp_path / "runs", "train", **start)
    for step, value in ((1, 3.0), (2, 2.0), (3, 1.0)):
        run.log("train/loss", value, step)
    run.event("saving", step=2)
    with (run.directory / "metrics.jsonl").open("a") as handle:
        handle.write('{"name": "train/lo')  # killed while writing

    again = monitor.resume_run(run.directory, **start, step=2)
    assert again.run_id == run.run_id
    again.log("train/loss", 1.5, 3)
    again.log("train/loss", 1.2, 4)
    again.finish()

    record = monitor.read_run(run.directory)
    # step 3 was done twice: the later one counts, and the file holds both
    assert [(m["step"], m["value"]) for m in record.metrics] == [(1, 3), (2, 2), (3, 1.5), (4, 1.2)]
    assert len((run.directory / "metrics.jsonl").read_text().splitlines()) == 5
    assert [e["event"] for e in record.events] == ["saving", "resumed"]
    assert record.run["status"] == "completed"
    with pytest.raises(ValueError, match="nothing to resume"):
        monitor.resume_run(run.directory, **start, step=4)


@pytest.mark.parametrize("change", ["config", "factors", "commit", "tree"])
def test_a_run_goes_on_only_as_what_it_was(repo: Path, tmp_path: Path, change: str) -> None:
    start = {"config": {"rate": 1}, "factors": FACTORS, "repo": repo}
    run = monitor.start_run(tmp_path / "runs", "train", **start)
    if change == "config":
        start["config"] = {"rate": 2}
    elif change == "factors":
        start["factors"] = FACTORS | {"seeds": [2]}
    else:
        (repo / "new.txt").write_text("x")
        if change == "commit":
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-qm", "new"], cwd=repo, check=True)
    with pytest.raises(monitor.DirtyTreeError if change == "tree" else ValueError):
        monitor.resume_run(run.directory, **start, step=0)
    assert monitor.read_run(run.directory).run["status"] == "running"
