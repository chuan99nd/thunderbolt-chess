"""Run records: the one code path that writes what a run measured (INV-12).

A run is a directory holding ``run.json`` (provenance and factors),
``metrics.jsonl``, ``events.jsonl`` and ``summary.json``. The contract is
docs/MONITORING.md section 2.
"""

from __future__ import annotations

import gzip
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from types import TracebackType
from typing import Any

from thunderbolt.hashing import file_sha256

REPO = Path(__file__).resolve().parents[2]

KINDS = ("train", "match", "benchmark")

# Everything that could explain a difference between two runs. A run names
# every one of them; ``None`` says the factor does not apply to it. The code
# commit is the remaining factor and is captured, not supplied.
FACTORS = (
    "model_config",
    "training_config",
    "data_recipe",
    "seeds",
    "budget_tier",
    "inference_settings",
    "precision_and_device",
    "evaluation_assets",
)

# Metric names start with the catalog section they belong to.
NAMESPACES = ("train", "infer", "quality", "strength", "rules", "sys", "budget", "data")

_FLUSH_SECONDS = 1.0

# Compressed metrics above this stay out of git; their hash goes in instead.
_PUBLISH_BYTES = 5_000_000


class DirtyTreeError(RuntimeError):
    """A run that is meant to count was started from uncommitted code."""


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def head(repo: Path = REPO) -> str:
    """The commit that is checked out."""
    return _git(repo, "rev-parse", "HEAD")


def _cpu_name() -> str:
    if sys.platform == "darwin":
        done = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        )
        return done.stdout.strip()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def _hardware() -> dict[str, Any]:
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "cpu": _cpu_name(),
        "cpu_count": os.cpu_count(),
        "memory_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
    }


def _versions() -> dict[str, str]:
    packages = {d.metadata["Name"]: d.version for d in metadata.distributions()}
    return {"python": platform.python_version(), **dict(sorted(packages.items()))}


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


class Run:
    """An open run record. Use as a context manager so the status is always written."""

    def __init__(self, directory: Path, record: dict[str, Any], mode: str = "w") -> None:
        self.directory = directory
        self._record = record
        self._summary: dict[str, dict[str, Any]] = {}
        self._metrics = (directory / "metrics.jsonl").open(mode)
        self._events = (directory / "events.jsonl").open(mode)
        self._flushed = time.time()
        _write_json(directory / "run.json", record)

    @property
    def run_id(self) -> str:
        return self._record["run_id"]

    def log(self, name: str, value: float, step: int) -> None:
        """Append one metric sample. Cheap enough for every step of a hot loop."""
        if name.partition("/")[0] not in NAMESPACES:
            raise ValueError(f"metric {name!r} is not in a catalogued namespace {NAMESPACES}")
        now = time.time()
        record = {"name": name, "value": value, "step": step, "wall_time": now}
        self._metrics.write(json.dumps(record) + "\n")
        # A runtime can vanish; lose at most a second of samples.
        if now - self._flushed > _FLUSH_SECONDS:
            self._metrics.flush()
            self._flushed = now

    def event(self, kind: str, **data: Any) -> None:
        """Record a discrete event: an evaluation, a checkpoint, an anomaly.

        The samples logged before it are on disk when this returns.
        """
        self._metrics.flush()
        self._events.write(json.dumps({"event": kind, "wall_time": time.time(), **data}) + "\n")
        self._events.flush()

    def summarize(
        self, name: str, value: float, *, n: int, interval: tuple[float, float] | None
    ) -> None:
        """Set a headline number. ``interval`` is its 95% interval; None only for exact counts."""
        if name.partition("/")[0] not in NAMESPACES:
            raise ValueError(f"metric {name!r} is not in a catalogued namespace {NAMESPACES}")
        self._summary[name] = {"value": value, "n": n, "interval": interval}

    def finish(self, status: str = "completed") -> None:
        self._metrics.close()
        self._events.close()
        self._record["status"] = status
        self._record["finished"] = datetime.now(UTC).isoformat()
        _write_json(self.directory / "summary.json", self._summary)
        _write_json(self.directory / "run.json", self._record)

    def __enter__(self) -> Run:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc is not None:
            self.event("anomaly", error=repr(exc))
        self.finish("failed" if exc is not None else "completed")


def start_run(
    runs_dir: Path,
    kind: str,
    *,
    config: dict[str, Any],
    factors: dict[str, Any],
    exploratory: bool = False,
    debug: bool = False,
    baseline: str | None = None,
    experiment: str | None = None,
    repo: Path = REPO,
) -> Run:
    """Open a run record under ``runs_dir``.

    ``config`` is the fully resolved configuration. ``factors`` gives every
    name in :data:`FACTORS` as an ID, a hash or None. A run from uncommitted
    code is refused unless it is exploratory; a debug run always is
    (docs/MONITORING.md section 9).
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    if set(factors) != set(FACTORS):
        missing, unknown = set(FACTORS) - set(factors), set(factors) - set(FACTORS)
        raise ValueError(
            f"factors incomplete: missing {sorted(missing)}, unknown {sorted(unknown)}"
        )
    exploratory = exploratory or debug
    commit = head(repo)
    dirty = bool(_git(repo, "status", "--porcelain"))
    if dirty and not exploratory:
        raise DirtyTreeError("uncommitted changes: commit them, or start an exploratory run")
    started = datetime.now(UTC)
    run_id = f"{started:%Y%m%dT%H%M%S%f}-{kind}-{commit[:7]}"
    directory = Path(runs_dir) / run_id
    directory.mkdir(parents=True)
    record = {
        "run_id": run_id,
        "kind": kind,
        "status": "running",
        "exploratory": exploratory,
        "debug": debug,
        "started": started.isoformat(),
        "finished": None,
        "experiment": experiment,
        "baseline": baseline,
        "git": {"commit": commit, "dirty": dirty},
        "factors": {"code": commit, **{name: factors[name] for name in FACTORS}},
        "config": config,
        "hardware": _hardware(),
        "versions": _versions(),
    }
    return Run(directory, record)


def resume_run(
    directory: Path,
    *,
    config: dict[str, Any],
    factors: dict[str, Any],
    step: int,
    repo: Path = REPO,
) -> Run:
    """Reopens a run that was interrupted, to go on from ``step``.

    Only the same work may go on under one ID: the code, the libraries, the
    configuration and the factors must be those it was started with. The
    record stays append-only: samples of steps that are done again stand
    after the first ones, and :func:`read_metrics` leaves those out.
    """
    directory = Path(directory)
    record = json.loads((directory / "run.json").read_text())
    if record["status"] == "completed":
        raise ValueError(f"{record['run_id']} is completed: there is nothing to resume")
    commit = head(repo)
    if _git(repo, "status", "--porcelain") and not record["exploratory"]:
        raise DirtyTreeError("uncommitted changes: the run was started from committed code")
    now = {"config": config, "factors": {"code": commit, **factors}, "versions": _versions()}
    changed = [name for name, value in json.loads(json.dumps(now)).items() if value != record[name]]
    if changed:
        raise ValueError(f"{record['run_id']} was started with other {', '.join(changed)}")
    for name in ("metrics.jsonl", "events.jsonl"):  # a kill can leave half a line, no record
        with (directory / name).open("r+b") as handle:
            handle.truncate(handle.read().rfind(b"\n") + 1)
    run = Run(directory, record | {"status": "running", "finished": None}, "a")
    run.event("resumed", step=step)
    return run


@dataclass(frozen=True)
class RunRecord:
    """A run as read back from disk."""

    run: dict[str, Any]
    metrics: list[dict[str, Any]]
    events: list[dict[str, Any]]
    summary: dict[str, dict[str, Any]]


def publish(run_dir: Path, repo: Path = REPO) -> Path:
    """Copies a finished run's record into its experiment's ``results/``, to be committed.

    Every run gets a folder named by its run ID, which no other run shares,
    so results published on different machines merge in git without a
    conflict. What is published is final (INV-7): publishing the same run
    again changes nothing, and a record that differs is refused.
    Checkpoints stay behind; the model store is their place.
    """
    run_dir = Path(run_dir)
    record = json.loads((run_dir / "run.json").read_text())
    if record["status"] == "running" or record["debug"]:
        state = "a debug run" if record["debug"] else "still marked running"
        raise ValueError(f"{record['run_id']} is {state}: it is not a result")
    if record["experiment"] is None:
        raise ValueError(f"{record['run_id']} names no experiment, so it has no results folder")
    folders = list((repo / "experiments").glob(f"{record['experiment'][:7]}-*"))
    if len(folders) != 1:
        raise ValueError(f"{len(folders)} experiment folders match {record['experiment']!r}")

    files = {n: (run_dir / n).read_bytes() for n in ("run.json", "summary.json", "events.jsonl")}
    # no timestamp inside, so the same metrics always give the same bytes
    packed = gzip.compress((run_dir / "metrics.jsonl").read_bytes(), mtime=0)
    if len(packed) <= _PUBLISH_BYTES:
        files["metrics.jsonl.gz"] = packed
    else:
        metrics = run_dir / "metrics.jsonl"
        left = {"path": str(metrics), "bytes": metrics.stat().st_size}
        left["sha256"] = file_sha256(metrics)
        files["metrics.elsewhere.json"] = (json.dumps(left, indent=2) + "\n").encode()

    # a match keeps every game it played: they are its raw result (D-025)
    for path in sorted((run_dir / "games").glob("*")):
        files[f"games/{path.name}"] = path.read_bytes()

    target = folders[0] / "results" / record["run_id"]
    if target.exists():
        found = {
            path.relative_to(target).as_posix(): path.read_bytes()
            for path in target.rglob("*")
            if path.is_file()
        }
        if found != files:
            raise FileExistsError(f"{target} holds a different record; results are never edited")
        return target
    partial = target.with_name(f".partial-{target.name}")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    for name, content in files.items():
        (partial / name).parent.mkdir(exist_ok=True)
        (partial / name).write_bytes(content)
    partial.rename(target)
    return target


def read_metrics(directory: Path) -> list[dict[str, Any]]:
    """The metric samples of a run, live or published; empty if they were left out of git.

    A run that was resumed did the steps after its last save twice. What it
    logged of them before it stopped is left out here, and stays in the file.
    """
    packed = Path(directory) / "metrics.jsonl.gz"
    if packed.exists():
        text = gzip.decompress(packed.read_bytes()).decode()
    elif (Path(directory) / "metrics.elsewhere.json").exists():
        return []
    else:
        text = (Path(directory) / "metrics.jsonl").read_text()
    samples = _records(text)
    for event in _records((Path(directory) / "events.jsonl").read_text()):
        if event["event"] == "resumed":
            samples = [
                sample
                for sample in samples
                if sample["step"] <= event["step"] or sample["wall_time"] > event["wall_time"]
            ]
    return samples


def _records(text: str) -> list[dict[str, Any]]:
    # A run still being written may end in half a line.
    return [json.loads(line) for line in text.split("\n")[:-1]]


def read_run(directory: Path) -> RunRecord:
    directory = Path(directory)
    summary_path = directory / "summary.json"
    return RunRecord(
        run=json.loads((directory / "run.json").read_text()),
        metrics=read_metrics(directory),
        events=_records((directory / "events.jsonl").read_text()),
        # A run that was killed has no summary; its status still says "running".
        summary=json.loads(summary_path.read_text()) if summary_path.exists() else {},
    )
