"""Model versions and the model store (D-024, D-037).

A version is the folder ``models/<name>/<version>/``: the code that builds
a network, with its metadata and README, in git. A registered model is one
training of a version: a directory of files under the store, which git
ignores, and a manifest under ``models/manifests/``, which git tracks. The
manifest names the version, the hash of its code, the run that produced
the model and the hash of every file, so that weights are only ever loaded
beside the code they were trained with. The contract is models/README.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from thunderbolt.hashing import describe_files, file_sha256

REPO = Path(__file__).resolve().parents[2]

# Point this at persistent storage where the repo's own folder does not last (Colab).
STORE_ENV = "THUNDERBOLT_MODEL_STORE"

_MANIFESTS = Path("models") / "manifests"
_NAME = re.compile(r"(MDL-\d{3})-[a-z0-9]+(?:-[a-z0-9]+)*")
_SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_VERSION = re.compile(r"([a-z0-9]+(?:-[a-z0-9]+)*)/(\d+\.\d+\.\d+)")


class StoreError(RuntimeError):
    """A model's files are missing, or are not the files its manifest describes."""


@dataclass(frozen=True)
class Model:
    """A registered model whose files have just been checked against its manifest."""

    manifest: dict[str, Any]
    directory: Path

    @property
    def ref(self) -> str:
        """ID and content hash: what a run records as the model it used."""
        return f"{self.manifest['id'][:7]}@{self.manifest['content_hash'][:12]}"


def version(ref: str, repo: Path = REPO) -> dict[str, Any]:
    """The metadata of the model version ``<name>/<MAJOR.MINOR.PATCH>``, with ``code_hash``.

    ``code_hash`` covers the version's ``*.py`` files and is None while it
    has none. Once weights are registered it must not change again.
    """
    if not _VERSION.fullmatch(ref):
        raise ValueError(f"a model version is <name>/<MAJOR.MINOR.PATCH>, not {ref!r}")
    directory = repo / "models" / ref
    if not (directory / "metadata.yaml").is_file():
        raise KeyError(f"no model version {ref}: {directory / 'metadata.yaml'} is missing")
    metadata = yaml.safe_load((directory / "metadata.yaml").read_text())
    if f"{metadata['name']}/{metadata['version']}" != ref:
        raise ValueError(f"{directory / 'metadata.yaml'} does not describe {ref}")
    digest = hashlib.sha256()
    code = sorted(directory.glob("*.py"))
    for path in code:
        digest.update(f"{path.name}:{file_sha256(path)}\n".encode())
    return metadata | {"code_hash": digest.hexdigest() if code else None}


def store_dir(repo: Path = REPO) -> Path:
    """Where the files live: one place for every worktree of this repository."""
    if override := os.environ.get(STORE_ENV):
        return Path(override)
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return Path(common).parent / "models" / "weights"


def manifests(repo: Path = REPO) -> list[dict[str, Any]]:
    """Every manifest this checkout knows, in ID order."""
    paths = sorted((repo / _MANIFESTS).glob("MDL-*.yaml"))
    return [yaml.safe_load(path.read_text()) for path in paths]


def find(model: str, repo: Path = REPO) -> dict[str, Any]:
    """The manifest named by ``MDL-nnn`` or by the full ``MDL-nnn-slug``."""
    matches = [m for m in manifests(repo) if model in (m["id"], m["id"][:7])]
    if len(matches) != 1:
        raise KeyError(f"{len(matches)} manifests match {model!r} under {repo / _MANIFESTS}")
    return matches[0]


def load(model: str, *, repo: Path = REPO, store: Path | None = None) -> Model:
    """Finds a model and checks its files, and its version's code, against the manifest."""
    manifest = find(model, repo)
    if version(manifest["model"], repo)["code_hash"] != manifest["model_code_hash"]:
        raise StoreError(
            f"the code of {manifest['model']} has changed since {manifest['id']} was "
            "registered; a version with weights is frozen (models/README.md)"
        )
    directory = (store or store_dir(repo)) / manifest["id"]
    if not directory.is_dir():
        raise StoreError(f"{manifest['id']} has a manifest but no files at {directory}")
    found = describe_files(directory)
    if found["content_hash"] != manifest["content_hash"]:
        raise StoreError(f"{directory} does not hold the files its manifest describes")
    return Model(manifest, directory)


def _next_number(repo: Path, store: Path) -> int:
    # The store is shared, so a number taken in another worktree shows there
    # before its manifest reaches this one.
    names = [path.name for path in (repo / _MANIFESTS).glob("MDL-*")]
    names += [path.name for path in store.glob("MDL-*")]
    return 1 + max((int(name[4:7]) for name in names if _NAME.match(name)), default=0)


def register(
    run_dir: Path,
    files: list[Path],
    slug: str,
    *,
    model: str,
    step: int | None = None,
    parent: str | None = None,
    notes: str = "",
    repo: Path = REPO,
    store: Path | None = None,
) -> dict[str, Any]:
    """Copies ``files`` into the store as the next model and writes its manifest.

    ``model`` is the version these are weights of, ``<name>/<version>``;
    registering freezes its code. ``run_dir`` is the record of the run that
    made the files; it must have finished, because a registered model never
    changes. ``parent`` names the model this one was derived from, if any.
    The manifest is returned and still has to be committed.
    """
    code_hash = version(model, repo)["code_hash"]
    if code_hash is None:
        raise ValueError(f"{model} has no code: weights cannot be registered for it")
    if not _SLUG.fullmatch(slug):
        raise ValueError(f"slug must be lower-case words joined by hyphens, not {slug!r}")
    if not files or len({path.name for path in files}) != len(files):
        raise ValueError("give at least one file, each with a different name")
    run = json.loads((Path(run_dir) / "run.json").read_text())
    if run["status"] != "completed" or run["debug"]:
        raise ValueError(
            f"run {run['run_id']} is {run['status']}{' (debug)' if run['debug'] else ''}: "
            "only a completed, non-debug run yields a model"
        )
    if parent is not None:
        parent = find(parent, repo)["id"]
    store = store or store_dir(repo)
    store.mkdir(parents=True, exist_ok=True)
    name = f"MDL-{_next_number(repo, store):03d}-{slug}"

    partial = store / f".partial-{name}-{os.getpid()}"
    partial.mkdir()
    for path in files:
        shutil.copyfile(path, partial / path.name)
        (partial / path.name).chmod(0o444)
    described = describe_files(partial)
    partial.rename(store / name)  # atomic: the final name never holds half a model
    (store / name).chmod(0o555)

    summary_path = Path(run_dir) / "summary.json"
    manifest = {
        "id": name,
        "model": model,
        "model_code_hash": code_hash,
        "family": model.split("/")[0],
        "step": step,
        "parent": parent,
        "notes": notes,
        "registered": datetime.now(UTC).isoformat(timespec="seconds"),
        "run": run,
        "summary": json.loads(summary_path.read_text()) if summary_path.exists() else {},
        **described,
    }
    path = repo / _MANIFESTS / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        yaml.safe_dump(manifest, handle, sort_keys=False, width=100)
    return manifest
