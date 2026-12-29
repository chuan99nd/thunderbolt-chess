"""The model store: registration, immutability and checking on load."""

import hashlib
import subprocess
from pathlib import Path

import pytest
import yaml

from conftest import add_version
from thunderbolt import model_store, monitor

WEIGHTS = b"\x00\x01weights" * 1000


@pytest.fixture
def run_dir(repo: Path, tmp_path: Path) -> Path:
    """A finished training run with one checkpoint beside it."""
    factors = dict.fromkeys(monitor.FACTORS) | {"data_recipe": "REC-001@abc", "seeds": [7]}
    config = {"layers": 2}
    with monitor.start_run(
        tmp_path / "runs", "train", config=config, factors=factors, repo=repo
    ) as run:
        run.summarize("budget/parameters", 1234, n=1, interval=None)
    (run.directory / "final.pt").write_bytes(WEIGHTS)
    return run.directory


@pytest.fixture
def store(tmp_path: Path) -> Path:
    return tmp_path / "store"


def register(run_dir: Path, repo: Path, store: Path, slug: str = "tiny", **more: object) -> dict:
    files = [run_dir / "final.pt"]
    return model_store.register(
        run_dir, files, slug, model="toy/1.0.0", repo=repo, store=store, **more
    )


def test_a_registered_model_carries_its_run_and_loads_back(
    run_dir: Path, repo: Path, store: Path
) -> None:
    manifest = register(run_dir, repo, store, step=500, notes="first")
    model = model_store.load("MDL-001", repo=repo, store=store)

    assert manifest["id"] == "MDL-001-tiny"
    assert model.manifest == manifest == model_store.find("MDL-001-tiny", repo)
    assert manifest == yaml.safe_load((repo / "models/manifests/MDL-001-tiny.yaml").read_text())
    assert (model.directory / "final.pt").read_bytes() == WEIGHTS
    # the hash is that of the bytes, computed here without the code under test
    sha = hashlib.sha256(WEIGHTS).hexdigest()
    assert manifest["files"] == [{"name": "final.pt", "bytes": len(WEIGHTS), "sha256": sha}]
    assert manifest["content_hash"] == hashlib.sha256(f"final.pt:{sha}\n".encode()).hexdigest()
    assert model.ref == f"MDL-001@{manifest['content_hash'][:12]}"
    # lineage: the run's own record, not a retelling of it
    assert manifest["run"] == monitor.read_run(run_dir).run
    assert manifest["run"]["factors"]["data_recipe"] == "REC-001@abc"
    assert manifest["summary"]["budget/parameters"]["value"] == 1234
    assert (manifest["model"], manifest["family"]) == ("toy/1.0.0", "toy")
    assert (manifest["step"], manifest["parent"]) == (500, None)
    # one line per code file, name and hash, computed here without the code under test
    code = hashlib.sha256(b"LAYERS = 1\n").hexdigest()
    assert manifest["model_code_hash"] == hashlib.sha256(f"model.py:{code}\n".encode()).hexdigest()


def test_numbers_are_taken_in_order_and_a_parent_is_resolved(
    run_dir: Path, repo: Path, store: Path
) -> None:
    register(run_dir, repo, store)
    child = register(run_dir, repo, store, slug="tiny-int8", parent="MDL-001")
    assert child["id"] == "MDL-002-tiny-int8"
    assert child["parent"] == "MDL-001-tiny"
    assert [m["id"] for m in model_store.manifests(repo)] == ["MDL-001-tiny", "MDL-002-tiny-int8"]
    with pytest.raises(KeyError):
        register(run_dir, repo, store, parent="MDL-009")


def test_a_number_taken_in_another_checkout_is_not_reused(
    run_dir: Path, repo: Path, store: Path, tmp_path: Path
) -> None:
    # the store is shared; the other checkout's manifest has not reached this one
    other = tmp_path / "other-checkout"
    add_version(other)
    register(run_dir, other, store)
    assert register(run_dir, repo, store)["id"] == "MDL-002-tiny"


def test_registered_files_cannot_be_written(run_dir: Path, repo: Path, store: Path) -> None:
    register(run_dir, repo, store)
    model = model_store.load("MDL-001", repo=repo, store=store)
    with pytest.raises(PermissionError):
        (model.directory / "final.pt").write_bytes(b"other")
    with pytest.raises(PermissionError):
        (model.directory / "extra.pt").write_bytes(b"more")


@pytest.mark.parametrize("damage", ["edit", "extra", "missing"])
def test_files_that_differ_from_the_manifest_are_refused(
    run_dir: Path, repo: Path, store: Path, damage: str
) -> None:
    register(run_dir, repo, store)
    directory = store / "MDL-001-tiny"
    directory.chmod(0o755)
    if damage == "edit":
        (directory / "final.pt").chmod(0o644)
        (directory / "final.pt").write_bytes(WEIGHTS[:-1] + b"!")  # same size
    elif damage == "extra":
        (directory / "extra.pt").write_bytes(b"")
    else:
        directory.rename(store / "elsewhere")
    with pytest.raises(model_store.StoreError):
        model_store.load("MDL-001", repo=repo, store=store)


@pytest.mark.parametrize("state", ["running", "failed", "debug"])
def test_only_a_finished_run_yields_a_model(
    repo: Path, tmp_path: Path, store: Path, state: str
) -> None:
    factors = dict.fromkeys(monitor.FACTORS)
    run = monitor.start_run(
        tmp_path / "runs", "train", config={}, factors=factors, repo=repo, debug=state == "debug"
    )
    if state != "running":
        run.finish("failed" if state == "failed" else "completed")
    (run.directory / "final.pt").write_bytes(WEIGHTS)
    with pytest.raises(ValueError, match="only a completed"):
        register(run.directory, repo, store)
    assert not list(store.glob("*")) and not model_store.manifests(repo)


def test_bad_names_and_file_lists_are_refused(run_dir: Path, repo: Path, store: Path) -> None:
    with pytest.raises(ValueError, match="slug"):
        register(run_dir, repo, store, slug="Tiny_Model")
    for files in ([], [run_dir / "final.pt", run_dir / "final.pt"]):
        with pytest.raises(ValueError, match="at least one file"):
            model_store.register(run_dir, files, "tiny", model="toy/1.0.0", repo=repo, store=store)


def test_the_store_is_shared_by_every_worktree(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(model_store.STORE_ENV, raising=False)
    worktree = tmp_path / "worktree"
    subprocess.run(["git", "worktree", "add", "-q", str(worktree)], cwd=repo, check=True)
    expected = repo.resolve() / "models" / "weights"
    assert model_store.store_dir(repo).resolve() == expected
    assert model_store.store_dir(worktree).resolve() == expected
    monkeypatch.setenv(model_store.STORE_ENV, str(tmp_path / "drive"))
    assert model_store.store_dir(worktree) == tmp_path / "drive"


def test_a_version_with_weights_is_frozen(run_dir: Path, repo: Path, store: Path) -> None:
    register(run_dir, repo, store)
    code = repo / "models/toy/1.0.0/model.py"
    # its README and metadata may still gain notes
    (code.with_name("README.md")).write_text("measured later\n")
    model_store.load("MDL-001", repo=repo, store=store)
    code.write_text("LAYERS = 2\n")
    with pytest.raises(model_store.StoreError, match="frozen"):
        model_store.load("MDL-001", repo=repo, store=store)
    # the next version is a new folder, and the old weights stay with the old one
    code.write_text("LAYERS = 1\n")
    add_version(repo, "toy/1.1.0").joinpath("model.py").write_text("LAYERS = 2\n")
    model_store.load("MDL-001", repo=repo, store=store)
    assert (
        model_store.version("toy/1.1.0", repo)["code_hash"]
        != (model_store.version("toy/1.0.0", repo)["code_hash"])
    )


def test_weights_need_a_version_that_exists_and_has_code(
    run_dir: Path, repo: Path, store: Path
) -> None:
    files = [run_dir / "final.pt"]
    with pytest.raises(KeyError, match="no model version toy/9.0.0"):
        model_store.register(run_dir, files, "tiny", model="toy/9.0.0", repo=repo, store=store)
    with pytest.raises(ValueError, match="<name>/<MAJOR.MINOR.PATCH>"):
        model_store.register(run_dir, files, "tiny", model="toy", repo=repo, store=store)
    add_version(repo, "toy/2.0.0").joinpath("model.py").unlink()
    assert model_store.version("toy/2.0.0", repo)["code_hash"] is None
    with pytest.raises(ValueError, match="has no code"):
        model_store.register(run_dir, files, "tiny", model="toy/2.0.0", repo=repo, store=store)
    assert not list(store.glob("*")) and not model_store.manifests(repo)
