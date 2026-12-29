"""Which test files a change can affect, read from the imports in the source (D-026).

Used by ``pytest --changed``. The answer errs towards running more: a file
this module cannot place selects every test.
"""

from __future__ import annotations

import ast
import subprocess
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INTEGRITY = "tests/test_repo_integrity.py"

# Folders of text and data that only the integrity tests read.
_CONTENT = ("docs", "data", "experiments", "lessons", "reports", "models", "notebooks")


def _module_files(root: Path, name: str) -> list[str]:
    """The files importing ``name`` loads: the module, and every package above it."""
    parts, found = name.split("."), []
    base = root / "src" if parts[0] == "thunderbolt" else root / "tests"
    for depth in range(1, len(parts) + 1):
        stem = base.joinpath(*parts[:depth])
        for candidate in (stem.with_suffix(".py"), stem / "__init__.py"):
            if candidate.is_file():
                found.append(candidate.relative_to(root).as_posix())
    return found


def _imports(root: Path, path: str) -> set[str]:
    """Files of this repo that ``path`` imports directly."""
    package = Path(path).with_suffix("").parts
    package = package[1:-1] if package[0] == "src" else ()
    found: set[str] = set()
    for node in ast.walk(ast.parse((root / path).read_text())):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            above = package[: len(package) - node.level + 1] if node.level else ()
            module = ".".join([*above, *([node.module] if node.module else [])])
            # ``from package import name`` may name a submodule
            names = [module, *(f"{module}.{alias.name}" for alias in node.names)]
        else:
            continue
        for name in names:
            found.update(_module_files(root, name))
    return found


def _closure(root: Path, path: str) -> set[str]:
    seen, queue = {path}, [path]
    while queue:
        for found in _imports(root, queue.pop()) - seen:
            seen.add(found)
            queue.append(found)
    return seen


def changed_files(base: str, root: Path = ROOT) -> list[str]:
    """Files that differ from ``base``, uncommitted and untracked ones included."""

    def git(*args: str) -> list[str]:
        done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
        return done.stdout.splitlines()

    return sorted(
        {*git("diff", "--name-only", base), *git("ls-files", "--others", "--exclude-standard")}
    )


def select(changed: Iterable[str], root: Path = ROOT) -> tuple[set[str] | None, list[str]]:
    """The test files to run for ``changed``, or None for all of them.

    Also returns the changed files no test reaches, so that a quiet run is
    not mistaken for a passing one.
    """
    tests = sorted(p.relative_to(root).as_posix() for p in (root / "tests").glob("test_*.py"))
    reach = {test: _closure(root, test) for test in tests}
    text = {test: (root / test).read_text() for test in tests}
    selected: set[str] = set()
    uncovered = []
    for path in changed:
        parts = Path(path).parts
        selected.add(INTEGRITY)
        if path.endswith(".md"):
            continue
        if parts[0] == "models" and len(parts) == 4:
            # a model version is imported by path: its users are the loader's (D-037)
            loader = "src/thunderbolt/models.py"
            selected |= {test for test in tests if loader in reach[test]}
            continue
        if parts[0] in _CONTENT:
            continue
        if parts[:2] == ("src", "thunderbolt"):
            target = root / path
            if target.suffix != ".py":  # a C source, say: it is its package
                target = target.parent / "__init__.py"
            if not target.is_file():  # deleted: what imported it is no longer known
                return None, []
            target = target.relative_to(root).as_posix()
            users = {test for test in tests if target in reach[test]}
        elif (
            parts[0] in ("tests", "scripts") and path.endswith(".py") and parts[-1] != "conftest.py"
        ):
            # helpers and scripts are also run as programs, by file name
            users = {test for test in tests if path in reach[test] or parts[-1] in text[test]}
        else:  # the project file, the lock file, conftest, anything unplaced
            return None, []
        if not users:
            uncovered.append(path)
        selected |= users
    return selected, uncovered
