"""The model interface, and every built version against it."""

import numpy as np
import pytest
import torch

from conftest import after
from thunderbolt import models
from thunderbolt.rules import Outcome, Position, move_from_text

CONTROL = "board-transformer/1.0.0"


@pytest.fixture(scope="module")
def version() -> models.Version:
    return models.load(CONTROL)


def test_the_mover_always_sees_its_own_pieces_at_the_bottom() -> None:
    # Red has moved a cannon; Black, to move, sees its own untouched army in
    # Red's starting place, and the moved cannon turned to the far side.
    view = models.mover_view(*models.arrays(after("h2e2")))[0]
    start = models.arrays(Position())[0][0]
    assert view[:45].tolist() == start[:45].tolist()
    assert view[89 - (2 * 9 + 4)] == 6 + 8  # e2, half a turn away, an enemy cannon


def test_moves_go_into_the_view_and_back() -> None:
    position = after("h2e2")
    legal = np.array(position.legal_moves(), np.uint16)
    turn = np.full(len(legal), position.turn)
    seen = models.mover_moves(legal, turn)
    # Black's h9g7 is, turned half a circle, Red's b0c2
    assert seen[legal.tolist().index(move_from_text("h9g7"))] == move_from_text("b0c2")
    assert models.mover_moves(seen, turn).tolist() == legal.tolist()
    # every move starts from one of the mover's own pieces, as the network sees it
    view = models.mover_view(*models.arrays(position))[0]
    assert all(1 <= view[move // 90] <= 7 for move in seen)


def test_results_are_those_of_the_side_to_move() -> None:
    outcomes = np.array([Outcome.RED_WINS, Outcome.RED_WINS, Outcome.BLACK_WINS, Outcome.DRAW])
    turn = np.array([0, 1, 1, 1])
    win, draw, loss = models.Result.WIN, models.Result.DRAW, models.Result.LOSS
    assert models.mover_result(outcomes, turn).tolist() == [win, loss, win, draw]
    with pytest.raises(ValueError, match="unfinished"):
        models.mover_result(np.array([Outcome.ONGOING]), np.array([0]))


def test_the_seed_alone_fixes_the_first_weights(version) -> None:
    torch.manual_seed(5)
    state = torch.get_rng_state()
    first, again, other = (version.build(seed=s).state_dict() for s in (1, 1, 2))
    assert all(torch.equal(first[name], again[name]) for name in first)
    assert not torch.equal(first["policy.origin.weight"], other["policy.origin.weight"])
    assert torch.equal(torch.get_rng_state(), state)  # the global generator is left alone


def test_a_version_that_does_not_fit_is_refused(repo, version) -> None:
    folder = repo / "models" / "toy" / "1.0.0"
    metadata = folder / "metadata.yaml"
    metadata.write_text(metadata.read_text() + "interface: 0\n")
    with pytest.raises(ValueError, match="needs interface 0"):
        models.load("toy/1.0.0", repo)
    (folder / "model.py").unlink()
    with pytest.raises(ValueError, match="no code"):
        models.load("toy/1.0.0", repo)
    with pytest.raises(ValueError, match="no hyperparameters"):
        version.build(0, depth=3)
