"""The selection behind ``pytest --changed``, on a small made-up repository."""

from pathlib import Path

import pytest

import changed

FILES = {
    "src/thunderbolt/__init__.py": "",
    "src/thunderbolt/rules/__init__.py": "",
    "src/thunderbolt/rules/core.c": "",
    "src/thunderbolt/monitor.py": "",
    "src/thunderbolt/data/__init__.py": "",
    "src/thunderbolt/data/lots.py": "from thunderbolt.rules import Position\n",
    "src/thunderbolt/data/generate.py": "from .lots import GamesWriter\nfrom .. import monitor\n",
    "src/thunderbolt/orphan.py": "",
    "src/thunderbolt/models.py": "",
    "scripts/generate.py": "",
    "scripts/untested.py": "",
    "tests/helper.py": "",
    "tests/engine.py": "",
    "tests/test_rules.py": "import thunderbolt.rules\n",
    "tests/test_lots.py": "import helper\nfrom thunderbolt.data import lots\n",
    "tests/test_generate.py": (
        "from thunderbolt.data.generate import x\nRUN = ['engine.py', 'scripts/generate.py']\n"
    ),
    "tests/test_monitor.py": "from thunderbolt import monitor\n",
    "tests/test_models.py": "from thunderbolt import models\n",
    "tests/test_repo_integrity.py": "",
}
RULES, LOTS, GENERATE, MONITOR, MODELS, INTEGRITY = (
    f"tests/test_{name}.py"
    for name in ("rules", "lots", "generate", "monitor", "models", "repo_integrity")
)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    for name, text in FILES.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    return tmp_path


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        # a module reaches the tests that import it, directly or through another module
        ("src/thunderbolt/data/lots.py", {LOTS, GENERATE}),
        ("src/thunderbolt/data/generate.py", {GENERATE}),
        ("src/thunderbolt/monitor.py", {MONITOR, GENERATE}),  # by a relative import
        ("src/thunderbolt/rules/__init__.py", {RULES, LOTS, GENERATE}),
        # a file that is not Python stands for its package
        ("src/thunderbolt/rules/core.c", {RULES, LOTS, GENERATE}),
        # importing a module runs the packages above it
        ("src/thunderbolt/data/__init__.py", {LOTS, GENERATE}),
        ("src/thunderbolt/__init__.py", {RULES, LOTS, GENERATE, MONITOR, MODELS}),
        # a model version is loaded by path, through the loader
        ("models/toy/1.0.0/model.py", {MODELS}),
        ("models/toy/1.0.0/metadata.yaml", {MODELS}),
        # a test file is its own test; a helper reaches its importers
        ("tests/test_rules.py", {RULES}),
        ("tests/helper.py", {LOTS}),
        # a program a test starts by file name
        ("tests/engine.py", {GENERATE}),
        ("scripts/generate.py", {GENERATE}),
        # text and data are read by the integrity tests only
        ("docs/STATE.md", set()),
        ("src/thunderbolt/rules/README.md", set()),
        ("data/manifests/lots/LOT-001-x.yaml", set()),
    ],
)
def test_a_change_selects_the_tests_that_reach_it(
    root: Path, path: str, expected: set[str]
) -> None:
    assert changed.select([path], root) == (expected | {INTEGRITY}, [])


@pytest.mark.parametrize(
    "path",
    ["pyproject.toml", "uv.lock", "tests/conftest.py", "src/thunderbolt/deleted.py", "Makefile"],
)
def test_a_change_that_cannot_be_placed_selects_everything(root: Path, path: str) -> None:
    assert changed.select([path], root) == (None, [])


@pytest.mark.parametrize("path", ["src/thunderbolt/orphan.py", "scripts/untested.py"])
def test_a_change_no_test_reaches_is_reported(root: Path, path: str) -> None:
    assert changed.select([path], root) == ({INTEGRITY}, [path])


def test_several_changes_add_up_and_no_change_selects_nothing(root: Path) -> None:
    selected, uncovered = changed.select(["tests/test_rules.py", "tests/helper.py"], root)
    assert (selected, uncovered) == ({RULES, LOTS, INTEGRITY}, [])
    assert changed.select([], root) == (set(), [])


def test_changed_files_are_the_edited_and_the_untracked(repo: Path) -> None:
    (repo / "code.py").write_text("x = 2\n")
    (repo / "new.py").write_text("")
    assert changed.changed_files("HEAD", repo) == ["code.py", "new.py"]
