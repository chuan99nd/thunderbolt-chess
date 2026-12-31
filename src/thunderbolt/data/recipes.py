"""Recipes: the immutable description of a training set, and the reader that follows it.

A recipe names lots by ID and hash, a frozen split by game, and the
augmentation applied while reading (data/README.md, D-012, D-029). Two
models saw the same data if and only if their runs cite the same recipe
reference.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from thunderbolt.data import augment
from thunderbolt.data.lots import GamesLot
from thunderbolt.hashing import describe_files

DATA = Path(__file__).resolve().parents[3] / "data"

_NAME = re.compile(r"REC-\d{3}-[a-z0-9]+(?:-[a-z0-9]+)*")
_FIELDS = {"id", "lots", "split", "augmentation", "notes"}


def recipe_hash(recipe: Mapping[str, Any]) -> str:
    """One hash over everything a recipe says, its notes included."""
    content = {key: value for key, value in recipe.items() if key != "recipe_hash"}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def _lot_manifest(data_dir: Path, lot: str) -> dict[str, Any]:
    return yaml.safe_load((data_dir / "manifests" / "lots" / f"{lot}.yaml").read_text())


def write_recipe(spec: Mapping[str, Any], data_dir: Path = DATA) -> dict[str, Any]:
    """Registers a recipe: checks it, pins every lot's hash, and writes the manifest.

    ``spec`` holds ``id``, ``lots`` (each ``id`` and ``weight``, the share
    of samples drawn from it), ``split`` (``validation_every``: every
    n-th game of each lot is held out), ``augmentation`` (each ``method``
    and ``share``) and ``notes``.
    """
    if set(spec) != _FIELDS:
        raise ValueError(f"a recipe has exactly the fields {sorted(_FIELDS)}")
    if not _NAME.fullmatch(spec["id"]):
        raise ValueError(f"not a recipe ID: {spec['id']!r}")
    if spec["split"]["validation_every"] < 2:
        raise ValueError("validation_every must be at least 2")
    augment.draw(np.random.default_rng(0), 0, spec["augmentation"])  # refuses a bad list
    lots = [
        {
            "id": lot["id"],
            "content_hash": _lot_manifest(data_dir, lot["id"])["content_hash"],
            "weight": float(lot["weight"]),
        }
        for lot in spec["lots"]
    ]
    if not lots or any(lot["weight"] <= 0 for lot in lots):
        raise ValueError("a recipe draws from at least one lot, each with a positive weight")
    recipe = {
        "id": spec["id"],
        "lots": lots,
        "split": {"unit": "game", "validation_every": int(spec["split"]["validation_every"])},
        "sampling": {"unit": "position", "replacement": True},
        "augmentation": [
            {"method": entry["method"], "share": float(entry["share"])}
            for entry in spec["augmentation"]
        ],
        "notes": spec["notes"],
    }
    recipe["recipe_hash"] = recipe_hash(recipe)
    path = data_dir / "manifests" / "recipes" / f"{recipe['id']}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        yaml.safe_dump(recipe, handle, sort_keys=False, width=100)
    return recipe


class Recipe:
    """A registered recipe, opened for reading after its hashes have been checked."""

    def __init__(self, name: str, data_dir: Path = DATA, *, check_files: bool = True) -> None:
        (path,) = (data_dir / "manifests" / "recipes").glob(f"{name}*.yaml")
        self.manifest = yaml.safe_load(path.read_text())
        if recipe_hash(self.manifest) != self.manifest["recipe_hash"]:
            raise ValueError(f"{path} was edited after it was registered")
        self._lots, self._train, self._validation = [], [], []
        every = self.manifest["split"]["validation_every"]
        for entry in self.manifest["lots"]:
            directory = data_dir / "lots" / entry["id"]
            pinned = entry["content_hash"]
            if _lot_manifest(data_dir, entry["id"])["content_hash"] != pinned or (
                check_files and describe_files(directory)["content_hash"] != pinned
            ):
                raise ValueError(f"{entry['id']} is not the lot this recipe was registered on")
            lot = GamesLot(directory)
            # the game each stored move belongs to decides which side of the split it is on
            held_out = np.repeat(np.arange(len(lot)) % every == 0, lot.games["plies"])
            self._lots.append(lot)
            self._train.append(np.flatnonzero(~held_out))
            self._validation.append(np.flatnonzero(held_out))
        weights = np.array([entry["weight"] for entry in self.manifest["lots"]])
        self._weights = weights / weights.sum()

    @property
    def ref(self) -> str:
        """ID and hash: what a run records as its data."""
        return f"{self.manifest['id'][:7]}@{self.manifest['recipe_hash'][:12]}"

    def batches(
        self,
        split: str,
        batch_size: int,
        seed: int,
        *,
        augmented: bool = True,
        reply: bool = False,
    ) -> Iterator[dict[str, np.ndarray]]:
        """Endless batches of positions, each with the move played from it.

        A batch holds ``lot``, ``game`` and ``ply`` (where each sample came
        from), ``board``, ``turn``, ``rule`` (plies since a capture),
        ``move``, ``outcome`` (the game's result) and the lots' per-ply
        labels. ``train`` batches are augmented as the recipe says unless
        ``augmented`` is false; ``validation`` batches never are. The
        positions drawn depend on the seed alone, so two recipes that differ
        only in augmentation read the same positions in the same order.

        With ``reply`` a batch also holds ``reply_move``, the move played
        next in the same game, or 65535 where the game ended with ``move``.
        Everything else in it is the same with and without.
        """
        pools = {"train": self._train, "validation": self._validation}[split]
        if any(len(pool) == 0 for pool in pools):
            raise ValueError(f"a lot has no {split} positions")
        positions = np.random.default_rng([seed, 0])
        choices = np.random.default_rng([seed, 1])
        names = sorted(set.intersection(*(set(lot.ply_columns) for lot in self._lots)))
        while True:
            source = positions.choice(len(self._lots), batch_size, p=self._weights)
            parts = []
            for number, (lot, pool) in enumerate(zip(self._lots, pools, strict=True)):
                index = np.sort(
                    pool[positions.integers(0, len(pool), int((source == number).sum()))]
                )
                game, ply = lot.locate(index)
                board, turn, rule = lot.boards(game, ply)
                part = {
                    "lot": np.full(len(index), number, np.uint8),
                    "game": game,
                    "ply": ply,
                    "board": board,
                    "turn": turn,
                    "rule": rule,
                    "move": np.array(lot.moves[index]),
                    "outcome": lot.games["outcome"][game],
                } | {name: np.array(lot.ply_columns[name][index]) for name in names}
                if reply:
                    following = lot.moves[np.minimum(index + 1, len(lot.moves) - 1)]
                    last = ply + 1 == lot.games["plies"][game]
                    part["reply_move"] = np.where(last, augment.NO_MOVE, following)
                parts.append(part)
            order = positions.permutation(batch_size)
            batch = {key: np.concatenate([part[key] for part in parts])[order] for key in parts[0]}
            if split == "train" and augmented:
                augment.apply(
                    augment.draw(choices, batch_size, self.manifest["augmentation"]),
                    batch["board"],
                    batch["turn"],
                    [batch[name] for name in batch if name.endswith("move")],
                    batch["outcome"],
                )
            yield batch
