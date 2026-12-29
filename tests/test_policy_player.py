"""A network at the arena's table: legal, in the right view, and counted."""

import numpy as np
import pytest
import torch

from conftest import after
from thunderbolt import arena, model_store, models
from thunderbolt.policy_player import PolicyPlayer
from thunderbolt.rules import Position, move_from_text

CONTROL = "board-transformer/1.0.0"


class Fixed(torch.nn.Module):
    """Gives the same table of logits for every position."""

    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.table = table

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.table[None], torch.zeros(1, 3)


@pytest.fixture(scope="module")
def version() -> models.Version:
    return models.load(CONTROL)


def table(**logits: float) -> torch.Tensor:
    found = torch.zeros(90, 90)
    for move, value in logits.items():
        found[divmod(move_from_text(move), 90)] = value
    return found


def test_the_best_legal_move_is_played_in_the_players_own_view(version) -> None:
    # e0e9 is illegal and rated highest; b0c2 is the best that may be played.
    # Black sees the board turned round, so for Black the same entry is h9g7.
    player = PolicyPlayer(version, Fixed(table(e0e9=9.0, b0c2=5.0, h0g2=4.0)))
    assert player.move(Position(), ())[0] == move_from_text("b0c2")
    assert player.move(after("h2e2"), ())[0] == move_from_text("h9g7")


def test_one_move_costs_one_evaluation_of_the_counted_size(version) -> None:
    player = PolicyPlayer(version, version.build(0))
    _, spent = player.move(Position(), ())
    assert spent == arena.Spent(1, 174_413_568)


def test_temperature_draws_from_the_policy_over_legal_moves(version) -> None:
    # two moves e^2 apart and 42 at zero; at temperature 2 the gap is e^1
    player = PolicyPlayer(version, Fixed(table(e0e9=50.0, b0c2=2.0)), temperature=2.0, seed=4)
    start = Position()
    assert len(start.legal_moves()) == 44
    drawn = [player.move(start, ())[0] for _ in range(4000)]
    share = np.mean(np.array(drawn) == move_from_text("b0c2"))
    expected = np.e / (np.e + 43)
    assert abs(share - expected) < 4 * np.sqrt(expected * (1 - expected) / 4000)
    assert set(drawn) <= set(start.legal_moves()) and len(set(drawn)) > 30


def test_a_network_that_answers_nan_stops_the_game(version) -> None:
    with pytest.raises(ValueError, match="not numbers"):
        PolicyPlayer(version, Fixed(torch.full((90, 90), torch.nan))).move(Position(), ())


def test_registered_weights_play_a_whole_match(version, tmp_path) -> None:
    # the weights read back are the ones saved, and no move is a foul
    network = version.build(7)
    torch.save(network.state_dict(), tmp_path / "final.pt")
    manifest = {"id": "MDL-001-toy", "model": CONTROL, "content_hash": "0" * 64}
    player = arena.ADAPTERS["board-transformer"](model_store.Model(manifest, tmp_path), {})
    direct = PolicyPlayer(version, network)
    position = after("h2e2", "h9g7")
    assert player.move(position, ()) == direct.move(position, ())
    games = arena.play_match([player, arena.RandomPlayer(1)], [()], max_plies=60)
    assert len(games) == 2 and all(game.moves for game in games)
