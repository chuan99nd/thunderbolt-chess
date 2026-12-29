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
        "docs/MONITORING.md",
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
    folders = [
        "experiments",
        "reports",
        "lessons",
        "data",
        "notebooks",
        "scripts",
        "tests",
        "src/thunderbolt",
    ]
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


def test_decision_log_is_coherent():
    # INV-13: the index is what gets checked before a decision is recorded,
    # so it must match the entries exactly.
    text = read("docs/DECISIONS.md")
    index = dict(re.findall(r"^\| (D-\d{3}) \|.*\| ([^|]+?) \|$", text, re.M))
    entries = dict(re.findall(r"^## (D-\d{3}) .*?\n(.*?)(?=^## |\Z)", text, re.M | re.S))
    assert set(index) == set(entries), (
        f"index and entries disagree: {sorted(set(index) ^ set(entries))}"
    )

    problems = []
    for decision, full_status in index.items():
        # "; narrowed by D-nnn" sends the reader of the index to the later entry.
        status, _, narrowed_by = full_status.partition("; narrowed by ")
        if narrowed_by and f"Narrows {decision}" not in entries.get(narrowed_by, ""):
            problems.append(f"{narrowed_by} does not state 'Narrows {decision}'")
        superseded = re.fullmatch(r"superseded by (D-\d{3})", status)
        if superseded:
            if superseded[1] not in entries:
                problems.append(f"{decision}: superseded by unknown {superseded[1]}")
            elif f"Supersedes {decision}" not in entries[superseded[1]]:
                problems.append(f"{superseded[1]} does not state 'Supersedes {decision}'")
        elif status not in {"accepted", "provisional"}:
            problems.append(f"{decision}: invalid status '{status}'")
        if "**Consistency:**" not in entries[decision]:
            problems.append(f"{decision}: no Consistency line")
    assert not problems, f"decision log problems: {problems}"


def test_data_manifests_are_consistent():
    # D-012: lot and recipe IDs are unique, and a recipe only names lots that exist.
    manifests = ROOT / "data" / "manifests"
    lots = [p.name for p in (manifests / "lots").glob("*")] if (manifests / "lots").is_dir() else []
    recipes = list((manifests / "recipes").glob("*")) if (manifests / "recipes").is_dir() else []

    lot_ids = [m[1] for name in lots if (m := re.match(r"(LOT-\d{3})-[a-z0-9-]+\.yaml$", name))]
    assert len(lot_ids) == len(lots), f"lot manifests not named LOT-nnn-slug.yaml: {lots}"
    assert len(set(lot_ids)) == len(lot_ids), f"duplicate lot numbers: {lot_ids}"

    recipe_ids = []
    for recipe in recipes:
        match = re.match(r"(REC-\d{3})-[a-z0-9-]+\.yaml$", recipe.name)
        assert match, f"recipe manifest not named REC-nnn-slug.yaml: {recipe.name}"
        recipe_ids.append(match[1])
        unknown = set(re.findall(r"LOT-\d{3}", recipe.read_text(encoding="utf-8"))) - set(lot_ids)
        assert not unknown, f"{recipe.name} names lots with no manifest: {sorted(unknown)}"
    assert len(set(recipe_ids)) == len(recipe_ids), f"duplicate recipe numbers: {recipe_ids}"


def test_lessons_index_matches_files():
    # D-013: one file per lesson, each listed once in the index.
    lessons = ROOT / "lessons"
    files = {
        m[1]
        for p in lessons.glob("L-*.md")
        if (m := re.match(r"(L-\d{3})-[a-z0-9-]+\.md$", p.name))
    }
    assert len(files) == len(list(lessons.glob("L-*.md"))), (
        "lesson files must be named L-nnn-slug.md"
    )
    indexed = re.findall(r"^\| \[(L-\d{3})\]", read("lessons/README.md"), re.M)
    assert sorted(indexed) == sorted(files), (
        f"lessons index and files disagree: {sorted(set(indexed) ^ files)}"
    )
