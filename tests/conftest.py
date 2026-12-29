"""Shared fixtures, and ``--changed``: run only the tests a change can affect (D-026)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

import changed
from thunderbolt.rules import Position, move_from_text


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("thunderbolt")
    group.addoption(
        "--changed",
        action="store_true",
        help="run only tests that uncommitted changes can affect",
    )
    group.addoption(
        "--changed-since",
        metavar="REF",
        help="like --changed, for everything that differs from the git revision REF",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    base = config.getoption("--changed-since") or ("HEAD" if config.getoption("--changed") else "")
    if not base:
        return
    files = changed.changed_files(base)
    selected, uncovered = changed.select(files)
    lines = [f"--changed: {len(files)} files differ from {base}"]
    if selected is None:
        lines.append("--changed: a change that cannot be placed; running every test")
    else:
        lines.append(f"--changed: running {', '.join(sorted(selected)) or 'nothing'}")
        keep = [
            item for item in items if item.path.relative_to(changed.ROOT).as_posix() in selected
        ]
        config.hook.pytest_deselected(items=[item for item in items if item not in keep])
        items[:] = keep
    lines += [f"--changed: NO TEST REACHES {path}" for path in uncovered]
    config.stash[_REPORT] = lines


_REPORT = pytest.StashKey[list[str]]()


def pytest_report_collectionfinish(config: pytest.Config) -> list[str]:
    return config.stash.get(_REPORT, [])


def after(*moves: str) -> Position:
    """The position the moves lead to from the opening array."""
    position = Position()
    for move in moves:
        position.push(move_from_text(move))
    return position


def add_version(root: Path, ref: str = "toy/1.0.0") -> Path:
    """Writes a model version with one line of code, as models/README.md lays it out."""
    name, number = ref.split("/")
    directory = root / "models" / name / number
    directory.mkdir(parents=True)
    (directory / "metadata.yaml").write_text(f"name: {name}\nversion: {number}\nbase: null\n")
    (directory / "model.py").write_text("LAYERS = 1\n")
    return directory


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A small git repository with one clean commit."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "code.py").write_text("x = 1\n")
    add_version(root)
    for command in (
        ["git", "init", "-q"],
        ["git", "add", "."],
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "one"],
    ):
        subprocess.run(command, cwd=root, check=True)
    return root
