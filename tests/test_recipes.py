"""Recipes: hashes that pin the data, a split by game, and augmentation while reading."""

import hashlib
import random
from itertools import islice
from pathlib import Path

import numpy as np
import pytest
import yaml

from thunderbolt.data import augment, recipes
from thunderbolt.data.lots import GamesLot, GamesWriter
from thunderbolt.hashing import describe_files
from thunderbolt.rules import Outcome, Position

PLAIN = {
    "id": "REC-001-toy-plain",
    "lots": [{"id": "LOT-001-toy", "weight": 1}],
    "split": {"validation_every": 4},
    "augmentation": [],
    "notes": "the baseline",
}
MIRRORED = PLAIN | {
    "id": "REC-002-toy-mirror-half",
    "augmentation": [{"method": "mirror-lr", "share": 0.5}],
}


def write_lot(data: Path, name: str, games: int, seed: int) -> None:
    rng = random.Random(seed)
    with GamesWriter(data / "lots" / name, {"value": "<i2", "cand_move": "(2,)<u2"}) as writer:
        for _ in range(games):
            position, line = Position(), []
            while len(line) < 30 and position.outcome()[0] == Outcome.ONGOING:
                line.append(rng.choice(position.legal_moves()))
                position.push(line[-1])
            ply = {"value": list(range(len(line))), "cand_move": [[m, 65535] for m in line]}
            writer.add(line, Outcome.DRAW, 15, ply=ply)
    manifest = {"id": name, **describe_files(data / "lots" / name)}
    path = data / "manifests" / "lots" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(manifest))


@pytest.fixture
def data(tmp_path: Path) -> Path:
    write_lot(tmp_path, "LOT-001-toy", games=40, seed=1)
    write_lot(tmp_path, "LOT-002-toy", games=40, seed=2)
    return tmp_path


def test_a_recipe_pins_its_lots_and_reads_back(data: Path) -> None:
    written = recipes.write_recipe(MIRRORED, data)
    lot_hash = describe_files(data / "lots" / "LOT-001-toy")["content_hash"]
    assert written["lots"] == [{"id": "LOT-001-toy", "content_hash": lot_hash, "weight": 1.0}]
    assert written["split"] == {"unit": "game", "validation_every": 4}
    assert written["augmentation"] == [{"method": "mirror-lr", "share": 0.5}]
    recipe = recipes.Recipe("REC-002", data)
    assert recipe.manifest == written
    assert recipe.ref == f"REC-002@{written['recipe_hash'][:12]}"
    with pytest.raises(FileExistsError):
        recipes.write_recipe(MIRRORED, data)


def test_any_difference_is_a_different_hash(data: Path) -> None:
    base = recipes.write_recipe(PLAIN, data)
    assert recipes.recipe_hash(base) == base["recipe_hash"]
    changes = [
        {"augmentation": [{"method": "mirror-lr", "share": 0.5}]},
        {"augmentation": [{"method": "mirror-lr", "share": 0.25}]},
        {"split": {"unit": "game", "validation_every": 5}},
        {"lots": [base["lots"][0] | {"weight": 2.0}]},
        {"lots": [base["lots"][0] | {"content_hash": "0" * 64}]},
        {"notes": "another note"},
    ]
    hashes = {recipes.recipe_hash(base | change) for change in changes} | {base["recipe_hash"]}
    assert len(hashes) == 7


@pytest.mark.parametrize(
    "change",
    [
        {"id": "rec-1"},
        {"lots": []},
        {"lots": [{"id": "LOT-001-toy", "weight": 0}]},
        {"split": {"validation_every": 1}},
        {"augmentation": [{"method": "rotate-90", "share": 0.5}]},
        {"augmentation": [{"method": "mirror-lr", "share": 2}]},
        {"filters": ["endgames"]},
    ],
)
def test_a_bad_recipe_is_refused(data: Path, change: dict) -> None:
    with pytest.raises(ValueError):
        recipes.write_recipe(PLAIN | change, data)
    assert not (data / "manifests" / "recipes").exists() or not list(
        (data / "manifests" / "recipes").iterdir()
    )


def test_an_edited_recipe_or_a_changed_lot_is_refused(data: Path) -> None:
    recipes.write_recipe(PLAIN, data)
    path = data / "manifests" / "recipes" / "REC-001-toy-plain.yaml"
    original = path.read_text()
    path.write_text(original.replace("validation_every: 4", "validation_every: 5"))
    with pytest.raises(ValueError, match="edited"):
        recipes.Recipe("REC-001", data)
    path.write_text(original)
    recipes.Recipe("REC-001", data)

    moves = data / "lots" / "LOT-001-toy" / "ply.value.bin"
    moves.write_bytes(moves.read_bytes()[:-2] + b"\x07\x07")
    with pytest.raises(ValueError, match="not the lot"):
        recipes.Recipe("REC-001", data)
    recipes.Recipe("REC-001", data, check_files=False)  # the cheap check alone misses it


def test_the_split_is_by_game_and_the_same_every_time(data: Path) -> None:
    recipes.write_recipe(PLAIN, data)
    recipe = recipes.Recipe("REC-001", data)
    train = next(recipe.batches("train", 2000, seed=1))
    validation = next(recipe.batches("validation", 2000, seed=1))
    assert (train["game"] % 4 != 0).all() and (validation["game"] % 4 == 0).all()
    assert len(set(train["game"])) == 30 and len(set(validation["game"])) == 10


def test_a_batch_is_what_the_lot_holds(data: Path) -> None:
    recipes.write_recipe(PLAIN, data)
    batch = next(recipes.Recipe("REC-001", data).batches("train", 200, seed=5))
    lot = GamesLot(data / "lots" / "LOT-001-toy")
    for i in range(200):
        game, ply = int(batch["game"][i]), int(batch["ply"][i])
        position = lot.position(game, ply)  # the slow path, replayed under the rules
        assert [position.piece_at(square) for square in range(90)] == list(batch["board"][i])
        assert batch["turn"][i] == position.turn
        assert batch["move"][i] == lot.game_moves(game)[ply]
        assert batch["move"][i] in position.legal_moves()
        assert batch["value"][i] == ply and batch["outcome"][i] == Outcome.DRAW
        assert list(batch["cand_move"][i]) == [batch["move"][i], 65535]
    assert set(batch) == {
        "lot", "game", "ply", "board", "turn", "rule", "move", "outcome", "value", "cand_move",
    }  # fmt: skip


def test_two_arms_read_the_same_positions_and_differ_only_by_the_augmentation(data: Path) -> None:
    recipes.write_recipe(PLAIN, data)
    recipes.write_recipe(MIRRORED, data)
    plain = recipes.Recipe("REC-001", data).batches("train", 4000, seed=3)
    mirrored = recipes.Recipe("REC-002", data).batches("train", 4000, seed=3)
    shares = []
    for _ in range(3):  # the arms stay in step batch after batch
        a, b = next(plain), next(mirrored)
        for key in ("lot", "game", "ply", "turn", "rule", "value", "outcome"):
            assert (a[key] == b[key]).all()
        changed = (a["move"] != b["move"]) | (a["board"] != b["board"]).any(axis=1)
        image = augment.boards("mirror-lr", a["board"][changed], a["turn"][changed])[0]
        assert (b["board"][changed] == image).all()
        assert (b["move"][changed] == augment.moves("mirror-lr", a["move"][changed])).all()
        assert (b["cand_move"][changed][:, 0] == b["move"][changed]).all()
        shares.append(changed.mean())
    # half are mirrored; a few boards are their own mirror image with a move on the centre file
    assert np.mean(shares) == pytest.approx(0.5, abs=0.03)


def test_validation_is_never_augmented_and_batches_follow_the_seed(data: Path) -> None:
    recipes.write_recipe(PLAIN, data)
    recipes.write_recipe(MIRRORED | {"augmentation": [{"method": "mirror-lr", "share": 1}]}, data)
    plain, mirrored = recipes.Recipe("REC-001", data), recipes.Recipe("REC-002", data)
    a, b = (
        next(plain.batches("validation", 500, seed=3)),
        next(mirrored.batches("validation", 500, seed=3)),
    )
    assert all((a[key] == b[key]).all() for key in a)
    again = next(plain.batches("validation", 500, seed=3))
    other = next(plain.batches("validation", 500, seed=4))
    assert all((a[key] == again[key]).all() for key in a)
    assert not (a["game"] == other["game"]).all()


def test_training_positions_can_be_read_as_stored(data: Path) -> None:
    recipes.write_recipe(PLAIN, data)
    recipes.write_recipe(MIRRORED | {"augmentation": [{"method": "mirror-lr", "share": 1}]}, data)
    plain, mirrored = recipes.Recipe("REC-001", data), recipes.Recipe("REC-002", data)
    stored = next(plain.batches("train", 500, seed=3))
    as_stored = next(mirrored.batches("train", 500, seed=3, augmented=False))
    assert all((stored[key] == as_stored[key]).all() for key in stored)
    assert not (stored["board"] == next(mirrored.batches("train", 500, seed=3))["board"]).all()


def test_lots_are_drawn_by_weight(data: Path) -> None:
    lots = [{"id": "LOT-001-toy", "weight": 3}, {"id": "LOT-002-toy", "weight": 1}]
    recipes.write_recipe(PLAIN | {"lots": lots}, data)
    batch = next(recipes.Recipe("REC-001", data).batches("train", 20_000, seed=1))
    assert (batch["lot"] == 0).mean() == pytest.approx(0.75, abs=0.01)  # standard error 0.3%
    lot = GamesLot(data / "lots" / "LOT-002-toy")
    second = np.flatnonzero(batch["lot"] == 1)[:50]
    for i in second:
        assert batch["move"][i] == lot.game_moves(int(batch["game"][i]))[int(batch["ply"][i])]


def test_the_reply_is_the_next_move_of_the_same_game(data: Path) -> None:
    recipes.write_recipe(PLAIN, data)
    recipe = recipes.Recipe("REC-001", data)
    lot = GamesLot(data / "lots" / "LOT-001-toy")
    for split in ("train", "validation"):
        batch = next(recipe.batches(split, 1000, seed=5, reply=True))
        ended = 0
        for i in range(1000):
            line, ply = lot.game_moves(int(batch["game"][i])), int(batch["ply"][i])
            ended += ply + 1 == len(line)
            assert batch["reply_move"][i] == (65535 if ply + 1 == len(line) else line[ply + 1])
        assert 0 < ended < 1000
        assert batch["reply_move"].dtype == batch["move"].dtype


def test_the_reply_is_mirrored_with_its_board(data: Path) -> None:
    recipes.write_recipe(PLAIN, data)
    recipes.write_recipe(MIRRORED, data)
    a = next(recipes.Recipe("REC-001", data).batches("train", 4000, seed=3, reply=True))
    b = next(recipes.Recipe("REC-002", data).batches("train", 4000, seed=3, reply=True))
    changed = (a["move"] != b["move"]) | (a["board"] != b["board"]).any(axis=1)
    ended = a["reply_move"] == 65535
    assert (changed & ended).any() and (changed & ~ended).any()
    assert ((b["reply_move"] == 65535) == ended).all()
    origin, target = np.divmod(a["reply_move"][changed & ~ended].astype(int), 90)
    image = (origin + 8 - 2 * (origin % 9)) * 90 + target + 8 - 2 * (target % 9)
    assert (b["reply_move"][changed & ~ended] == image).all()
    symmetric = (a["board"] == augment.boards("mirror-lr", a["board"], a["turn"])[0]).all(axis=1)
    as_stored = ~changed & ~symmetric
    assert (b["reply_move"][as_stored] == a["reply_move"][as_stored]).all()


@pytest.mark.parametrize("reply", [False, True])
@pytest.mark.parametrize(
    ("name", "split", "expected"),
    [
        ("REC-001", "train", "d34cb31bace3287d0fe07a18bfe632b445e6e66cee81df86864e3fbab3c66bd3"),
        ("REC-002", "train", "86693bf8d485479d78076655f9e512e164f96cc4a38ae6895c1b03a0452281ac"),
        (
            "REC-001",
            "validation",
            "20bbf2b834d67a6b21036e69bf63446650149551328c6fbd9cda692de8003295",
        ),
        (
            "REC-002",
            "validation",
            "20bbf2b834d67a6b21036e69bf63446650149551328c6fbd9cda692de8003295",
        ),
    ],
)
def test_the_registered_recipes_still_read_what_exp_001_was_trained_on(
    name: str, split: str, expected: str, reply: bool
) -> None:
    # the hashes were computed at commit 91908d2, before a batch could hold replies
    found = hashlib.sha256()
    for batch in islice(recipes.Recipe(name).batches(split, 512, seed=1, reply=reply), 3):
        assert ("reply_move" in batch) == reply
        for key in sorted(set(batch) - {"reply_move"}):
            values = batch[key]
            found.update(f"{key} {values.dtype.str} {values.shape}".encode())
            found.update(values.tobytes())
    assert found.hexdigest() == expected
