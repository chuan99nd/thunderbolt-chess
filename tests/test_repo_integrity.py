"""Mechanical checks that keep the repo navigable for agents.

These enforce the conventions of AGENTS.md so they cannot drift silently:
links resolve, referenced IDs exist, and the experiment registry matches the
experiment folders.
"""

import re
import subprocess
from pathlib import Path

import yaml

from thunderbolt import model_store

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
        "docs/HYPOTHESES.md",
        "docs/ASSUMPTIONS.md",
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
        "models",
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
        | set(re.findall(r"^\| (H-\d{3}) \|", read("docs/HYPOTHESES.md"), re.M))
        | set(re.findall(r"^\| (A-\d{3})\b", read("docs/ASSUMPTIONS.md"), re.M))
    )
    reference = re.compile(r"\b(INV-\d+|[DQHA]-\d{3})\b")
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
        status, *narrowed_by = full_status.split("; narrowed by ")
        for later in narrowed_by:
            if f"Narrows {decision}" not in entries.get(later, ""):
                problems.append(f"{later} does not state 'Narrows {decision}'")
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


def test_hypotheses_cover_predictions_and_experiments_and_rest_on_assumptions():
    # D-040, D-041. It cannot see a prediction that lacks the label.
    text = read("docs/HYPOTHESES.md")
    cell = r" ([^|]+) \|"
    rows = re.findall(rf"^\| (H-\d{{3}}) \|{cell * 4}$", text, re.M)
    ids = [row[0] for row in rows]
    assert ids and len(set(ids)) == len(ids), f"duplicate hypothesis IDs: {ids}"
    argued = set(re.findall(r"H-\d{3}", " ".join(re.findall(r"^- \*\*(.+?)\*\*", text, re.M))))
    assert argued == set(ids), f"no argument, or no row: {sorted(argued ^ set(ids))}"
    unfounded = [row[0] for row in rows if not re.search(r"A-\d{3}", row[3])]
    assert not unfounded, f"hypotheses that rest on no assumption: {unfounded}"

    # The label opens a list item; the entry-format text only quotes it.
    entries = re.findall(
        r"^## (D-\d{3}) .*?\n(.*?)(?=^## |\Z)", read("docs/DECISIONS.md"), re.M | re.S
    )
    label = re.compile(r"^- \*\*Prediction \(INV-12\)", re.M)
    predicting = {decision for decision, body in entries if label.search(body)}
    # D-041 predicts how checks of assumptions come out, not a hypothesis.
    missing = predicting - {"D-041"} - set(re.findall(r"D-\d{3}", " ".join(r[2] for r in rows)))
    assert not missing, f"predictions not indexed: {sorted(missing)}"

    experiments = set(re.findall(r"^\| (EXP-\d{3}) \|", read("experiments/REGISTRY.md"), re.M))
    testing = set(re.findall(r"EXP-\d{3}", " ".join(row[4] for row in rows)))
    assert experiments == testing, f"experiments not matched: {sorted(experiments ^ testing)}"


def test_assumptions_have_a_check_and_verdicts_have_evidence():
    # D-041: a verdict without evidence, or a row without a criterion, is not one.
    text = read("docs/ASSUMPTIONS.md")
    rows = re.findall(
        r"^\| (A-\d{3})(?: †)? \| ([^|]*) \| ([^|]*) \| ([^|]*) \|([^|]*)\|$", text, re.M
    )
    ids = [row[0] for row in rows]
    assert ids == list(dict.fromkeys(ids)), f"duplicate assumption IDs: {ids}"
    assert len(ids) == len(re.findall(r"^\| A-\d{3}", text, re.M)), "a row is not in the format"
    conflicts = set(re.findall(r"^\| \d{4}-\d\d-\d\d \| (A-\d{3}) \|", text, re.M))
    problems = []
    for assumption, statement, check, state, evidence in rows:
        if not statement.strip() or not check.strip():
            problems.append(f"{assumption}: no statement or no check")
        if state not in {"`untested`", "`holds`", "`fails`", "`inconclusive`"}:
            problems.append(f"{assumption}: unknown state {state}")
        elif state != "`untested`" and not evidence.strip():
            problems.append(f"{assumption}: a verdict without evidence")
        if state == "`fails`" and assumption not in conflicts:
            problems.append(f"{assumption}: fails, with no row under Conflicts")
    assert not problems, f"assumption problems: {problems}"


def test_data_manifests_are_consistent():
    # D-012: lot and recipe IDs are unique, and a recipe only names lots that exist.
    manifests = ROOT / "data" / "manifests"
    lots = [p.name for p in (manifests / "lots").glob("*")] if (manifests / "lots").is_dir() else []
    recipes = list((manifests / "recipes").glob("*")) if (manifests / "recipes").is_dir() else []

    lot_ids = [m[1] for name in lots if (m := re.match(r"(LOT-\d{3})-[a-z0-9-]+\.yaml$", name))]
    assert len(lot_ids) == len(lots), f"lot manifests not named LOT-nnn-slug.yaml: {lots}"
    assert len(set(lot_ids)) == len(lot_ids), f"duplicate lot numbers: {lot_ids}"

    # D-028: lots store original data only; those from LOT-003 on must say so.
    for name in lots:
        manifest = yaml.safe_load((manifests / "lots" / name).read_text(encoding="utf-8"))
        if name >= "LOT-003" or "augmentation" in manifest:
            assert manifest.get("augmentation") == [], f"{name}: augmentation must be []"

    recipe_ids = []
    for recipe in recipes:
        match = re.match(r"(REC-\d{3})-[a-z0-9-]+\.yaml$", recipe.name)
        assert match, f"recipe manifest not named REC-nnn-slug.yaml: {recipe.name}"
        recipe_ids.append(match[1])
        unknown = set(re.findall(r"LOT-\d{3}", recipe.read_text(encoding="utf-8"))) - set(lot_ids)
        assert not unknown, f"{recipe.name} names lots with no manifest: {sorted(unknown)}"
    assert len(set(recipe_ids)) == len(recipe_ids), f"duplicate recipe numbers: {recipe_ids}"


def test_model_manifests_are_named_and_never_rewritten():
    # D-024: one manifest per model number, and a manifest in git is final.
    names = [p.name for p in (ROOT / "models" / "manifests").glob("*")]
    ids = [m[1] for name in names if (m := re.match(r"(MDL-\d{3})-[a-z0-9-]+\.yaml$", name))]
    assert len(ids) == len(names), f"model manifests not named MDL-nnn-slug.yaml: {names}"
    assert len(set(ids)) == len(ids), f"duplicate model numbers: {ids}"
    log = ["git", "log", "--no-renames", "--diff-filter=MD", "--format=", "--name-only"]
    rewritten = subprocess.run(
        [*log, "--", "models/manifests"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    assert not rewritten, f"model manifests edited or deleted after commit: {rewritten}"


def test_published_results_are_never_rewritten():
    # INV-7: a mistake is fixed by a new run and an erratum.
    log = ["git", "log", "--no-renames", "--diff-filter=MD", "--format=", "--name-only"]
    rewritten = subprocess.run(
        [*log, "--", "experiments/*/results/*"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert not rewritten, f"results edited or deleted after commit: {rewritten}"


def test_model_versions_are_laid_out_and_frozen_by_their_weights():
    # D-037: models/<name>/<MAJOR.MINOR.PATCH>/ with metadata and a README;
    # a version that has registered weights still has the code they were trained with.
    models = ROOT / "models"
    required = {"name", "version", "base", "summary", "changes", "expected", "decisions"}
    required |= {"interface", "hyperparameters", "inputs", "outputs", "budget"}
    problems, versions = [], {}
    for name in sorted(p for p in models.iterdir() if p.is_dir()):
        if name.name in ("manifests", "weights"):
            continue
        for folder in sorted(p for p in name.iterdir() if p.is_dir()):
            ref = f"{name.name}/{folder.name}"
            if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*/\d+\.\d+\.\d+", ref):
                problems.append(f"{ref}: not <name>/<MAJOR.MINOR.PATCH>")
                continue
            if not (folder / "README.md").is_file() or not (folder / "metadata.yaml").is_file():
                problems.append(f"{ref}: needs README.md and metadata.yaml")
                continue
            versions[ref] = yaml.safe_load((folder / "metadata.yaml").read_text())
            if missing := required - set(versions[ref]):
                problems.append(f"{ref}: metadata lacks {sorted(missing)}")
    for ref, metadata in versions.items():
        if f"{metadata.get('name')}/{metadata.get('version')}" != ref:
            problems.append(f"{ref}: metadata names another version")
        base = metadata.get("base")
        if base is not None and (base == ref or base not in versions):
            problems.append(f"{ref}: base {base!r} is not another version")
    for path in sorted((models / "manifests").glob("MDL-*.yaml")):
        manifest = yaml.safe_load(path.read_text())
        found = model_store.version(manifest["model"], ROOT)["code_hash"]
        if found != manifest["model_code_hash"]:
            problems.append(f"{manifest['model']}: code edited after {manifest['id']}")
    assert not problems, f"model version problems: {problems}"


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
