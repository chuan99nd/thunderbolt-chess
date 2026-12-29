"""File hashes for manifests: what makes an immutable thing checkable."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

_CHUNK = 1 << 20


def file_sha256(path: Path) -> str:
    """SHA-256 of a file, read in pieces so its size does not matter."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def describe_files(directory: Path) -> dict[str, Any]:
    """Size and SHA-256 of every file in a directory, and one hash over all of them."""
    files, combined = [], hashlib.sha256()
    for path in sorted(directory.iterdir()):
        digest = file_sha256(path)
        files.append({"name": path.name, "bytes": path.stat().st_size, "sha256": digest})
        combined.update(f"{path.name}:{digest}\n".encode())
    return {"files": files, "content_hash": combined.hexdigest()}
