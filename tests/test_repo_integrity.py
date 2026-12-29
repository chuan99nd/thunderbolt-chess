"""Mechanical checks that keep the repo navigable for agents.

These enforce the conventions of AGENTS.md so they cannot drift silently:
links resolve, referenced IDs exist, and the experiment registry matches the
experiment folders.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "runs", "node_modules", ".pytest_cache", ".ruff_cache"}

LINK = re.compile(r"\]\(([^)\s]+)\)")
EXP_DIR = re.compile(r"^(EXP-\d{3})-[a-z0-9-]+$")


def markdown_files() -> list[Path]:
    return [p for p in ROOT.rglob("*.md") if not SKIP_DIRS.intersection(p.relative_to(ROOT).parts)]


def read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_core_files_exist():
    required = [
        "AGENTS.md",
        "CLAUDE.md",
        "docs/VISION.md",
        "docs/INVARIANTS.md",
        "docs/STATE.md",
        "docs/METHODOLOGY.md",
        "docs/COMPUTE.md",
        "docs/ROADMAP.md",
        "docs/DECISIONS.md",
        "docs/OPEN_QUESTIONS.md",
        "docs/GLOSSARY.md",
        "experiments/REGISTRY.md",
        "experiments/_template/plan.md",
        "experiments/_template/report.md",
    ]
    missing = [f for f in required if not (ROOT / f).is_file()]
    assert not missing, f"missing core files: {missing}"


def test_claude_md_imports_the_canonical_guide():
    assert "@AGENTS.md" in read("CLAUDE.md")


def test_entry_documents_stay_short():
    # Files every session reads in full must stay cheap to read.
    limits = {"AGENTS.md": 150, "docs/STATE.md": 80}
    too_long = {f: n for f, limit in limits.items() if (n := len(read(f).splitlines())) > limit}
    assert not too_long, f"over the line limit: {too_long}"


def test_every_working_folder_has_a_readme():
    folders = ["experiments", "reports", "data", "notebooks", "scripts", "tests", "src/thunderbolt"]
    missing = [f for f in folders if not (ROOT / f / "README.md").is_file()]
    assert not missing, f"folders without README.md: {missing}"


def test_relative_markdown_links_resolve():
    broken = []
    for md in markdown_files():
        for target in LINK.findall(md.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path = target.split("#", 1)[0]
            if not (md.parent / path).exists():
                broken.append(f"{md.relative_to(ROOT)} -> {target}")
    assert not broken, f"broken links: {broken}"


def test_referenced_ids_are_defined():
    defined = (
        set(re.findall(r"^## (INV-\d+)\b", read("docs/INVARIANTS.md"), re.M))
        | set(re.findall(r"^## (D-\d{3})\b", read("docs/DECISIONS.md"), re.M))
        | set(re.findall(r"^\| (Q-\d{3}) \|", read("docs/OPEN_QUESTIONS.md"), re.M))
    )
    reference = re.compile(r"\b(INV-\d+|D-\d{3}|Q-\d{3})\b")
    undefined = sorted(
        {
            f"{md.relative_to(ROOT)}: {ref}"
            for md in markdown_files()
            for ref in reference.findall(md.read_text(encoding="utf-8"))
            if ref not in defined
        }
    )
    assert not undefined, f"references to undefined IDs: {undefined}"


def test_experiment_folders_match_registry():
    folders = {}
    for p in (ROOT / "experiments").iterdir():
        if not p.is_dir() or p.name.startswith("_"):
            continue
        match = EXP_DIR.match(p.name)
        assert match, f"experiment folder not named EXP-nnn-slug: {p.name}"
        assert match[1] not in folders, f"duplicate experiment number: {match[1]}"
        assert (p / "plan.md").is_file(), f"{p.name} has no plan.md (INV-3)"
        folders[match[1]] = p.name

    registered = set(re.findall(r"^\| (EXP-\d{3}) \|", read("experiments/REGISTRY.md"), re.M))
    assert set(folders) == registered, (
        f"registry and folders disagree: only in folders {sorted(set(folders) - registered)}, "
        f"only in registry {sorted(registered - set(folders))}"
    )
