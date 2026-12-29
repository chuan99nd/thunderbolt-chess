"""The arena: pairing, the rules it applies, fouls, and the record it keeps."""

import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from thunderbolt import arena, model_store, monitor
from thunderbolt.arena import Foul, Limits, Spent
from thunderbolt.data.lots import ADJUDICATED, GamesLot
from thunderbolt.rules import Outcome, Position, Reason, move_to_text

FAKE = [sys.executable, str(Path(__file__).with_name("fake_engine.py"))]


class Scripted:
    """Plays the legal move the position's hash picks, and counts what it is asked."""

    def __init__(self, name: str = "scripted", spent: Spent = Spent(1, 100.0)) -> None:  # noqa: B008
        self.identity, self.spent = name, spent
        self.games, self.seen = 0, []

    def new_game(self) -> None:
        self.games += 1

    def move(self, position: Position, history: Sequence[int]) -> tuple[int, Spent]:
        self.seen.append((position.fen(), tuple(history)))
        moves = sorted(position.legal_moves())
        return moves[position.key % len(moves)], self.spent

    def close(self) -> None:
        pass


def replay(moves: Sequence[int]) -> Position:
    position = Position()
    for move in moves:
        position.push(move)
    return position


OPENINGS = arena.random_openings(count=6, plies=4, seed=3)


def test_random_openings_are_distinct_legal_and_fixed_by_the_seed() -> None:
    assert len(set(OPENINGS)) == 6 and all(len(line) == 4 for line in OPENINGS)
    assert arena.random_openings(6, 4, seed=3) == OPENINGS
    assert arena.random_openings(6, 4, seed=4) != OPENINGS
    for line in OPENINGS:
        replay(line)  # push refuses an illegal move


def test_every_opening_is_played_twice_with_colours_swapped() -> None:
    players = [Scripted("a"), Scripted("b"), Scripted("c")]
    games = arena.play_match(players, OPENINGS[:2], max_plies=12)
    assert [(g.red, g.black, g.opening) for g in games] == [
        (0, 1, 0), (1, 0, 0), (0, 1, 1), (1, 0, 1),
        (0, 2, 0), (2, 0, 0), (0, 2, 1), (2, 0, 1),
        (1, 2, 0), (2, 1, 0), (1, 2, 1), (2, 1, 1),
    ]  # fmt: skip
    assert [p.games for p in players] == [8, 8, 8]
    for g in games:
        assert tuple(g.moves[:4]) == OPENINGS[g.opening] and g.opening_plies == 4


def test_a_player_sees_the_position_and_every_move_before_it() -> None:
    red, black = Scripted("red"), Scripted("black")
    moves, *_ = arena.play_game(red, black, OPENINGS[0], max_plies=10)
    asked = sorted(red.seen + black.seen, key=lambda seen: len(seen[1]))
    assert [history for _, history in asked] == [tuple(moves[:n]) for n in range(4, 10)]
    assert all(fen == replay(history).fen() for fen, history in asked)
    assert [len(history) % 2 for _, history in red.seen] == [0, 0, 0]


def test_the_result_is_the_one_the_rules_give() -> None:
    # played to the end: the scripted player blunders its way to a real result
    games = arena.play_match([Scripted("a"), Scripted("b")], OPENINGS, max_plies=900)
    reasons = set()
    for g in games:
        assert replay(g.moves).outcome() == (g.outcome, g.reason)
        assert replay(g.moves[:-1]).outcome()[0] == Outcome.ONGOING
        reasons.add(g.reason)
    assert g.outcome != Outcome.ONGOING and ADJUDICATED not in reasons
    assert Reason.CHECKMATE in reasons or Reason.STALEMATE in reasons


def test_a_long_game_is_adjudicated_drawn() -> None:
    moves, outcome, reason, costs = arena.play_game(
        Scripted(), Scripted(), OPENINGS[0], max_plies=20
    )
    assert (len(moves), outcome, reason, len(costs)) == (20, Outcome.DRAW, ADJUDICATED, 16)
    assert replay(moves).outcome()[0] == Outcome.ONGOING


def test_a_player_against_its_copy_scores_exactly_half_in_every_pair() -> None:
    # A/A: both games of a pair are the same game, so the pair cannot favour a side
    games = arena.play_match([Scripted("a"), Scripted("a")], OPENINGS, max_plies=200)
    for first, second in zip(games[::2], games[1::2], strict=True):
        assert first.moves == second.moves
    assert arena.pair_scores(games, 0, 1) == [0.5] * 6


def test_scores_follow_the_result_and_the_colour() -> None:
    def game(red: int, outcome: Outcome, opening: int = 0) -> arena.Game:
        return arena.Game(red, 1 - red, opening, 0, [], outcome, 0, [], [], [])

    assert [game(0, o).score(0) for o in (Outcome.RED_WINS, Outcome.BLACK_WINS, Outcome.DRAW)] == [
        1.0,
        0.0,
        0.5,
    ]
    assert game(1, Outcome.RED_WINS).score(0) == 0.0 and game(1, Outcome.RED_WINS).score(1) == 1.0
    games = [
        game(0, Outcome.RED_WINS), game(1, Outcome.BLACK_WINS),  # player 0 wins both: 1
        game(0, Outcome.RED_WINS, 1), game(1, Outcome.RED_WINS, 1),  # one each: 0.5
        game(0, Outcome.DRAW, 2), game(1, Outcome.RED_WINS, 2),  # draw and loss: 0.25
    ]  # fmt: skip
    assert arena.pair_scores(games, 0, 1) == [1.0, 0.5, 0.25]
    assert arena.pair_scores(games, 1, 0) == [0.0, 0.5, 0.75]
    with pytest.raises(ValueError, match="pairs"):
        arena.pair_scores(games[:3], 0, 1)


class Cheat(Scripted):
    """Moves a piece that is not there once it has moved honestly twice."""

    def move(self, position: Position, history: Sequence[int]) -> tuple[int, Spent]:
        move, spent = super().move(position, history)
        illegal = next(m for m in range(8100) if m not in position.legal_moves())
        return (illegal if len(self.seen) > 2 else move), spent


class Vandal(Scripted):
    """Leaves the position it was handed in a mess."""

    def move(self, position: Position, history: Sequence[int]) -> tuple[int, Spent]:
        answer = super().move(position, history)
        for _ in range(3):
            position.push(position.legal_moves()[0])
        return answer


def test_an_illegal_move_stops_the_match() -> None:
    with pytest.raises(Foul, match="cheat, ply 8"):
        arena.play_game(Cheat("cheat"), Scripted(), OPENINGS[0])


@pytest.mark.parametrize(
    ("limits", "caught"),
    [
        (Limits(evaluations=5, flops=600.0), False),
        (Limits(evaluations=4), True),
        (Limits(flops=499.0), True),
    ],
)
def test_a_move_over_its_budget_stops_the_match(limits: Limits, caught: bool) -> None:
    heavy = Scripted("heavy", Spent(evaluations=5, flops=500.0))
    if caught:
        with pytest.raises(Foul, match="heavy spent .* over the cap"):
            arena.play_game(Scripted(), heavy, OPENINGS[0], limits=limits, max_plies=10)
    else:
        arena.play_game(Scripted(), heavy, OPENINGS[0], limits=limits, max_plies=10)


def test_a_player_cannot_disturb_the_game() -> None:
    honest = arena.play_game(Scripted(), Scripted(), OPENINGS[0], max_plies=30)
    vandal = arena.play_game(Vandal(), Vandal(), OPENINGS[0], max_plies=30)
    assert honest[:3] == vandal[:3]


def test_games_are_stored_with_what_every_move_cost(tmp_path: Path) -> None:
    players = [Scripted("a", Spent(2, 50.0)), Scripted("b", Spent(3, 70.0))]
    games = arena.play_match(players, OPENINGS[:2], max_plies=10)
    arena.write_games(games, tmp_path / "games")
    lot = GamesLot(tmp_path / "games")

    assert len(lot) == 4
    for index, g in enumerate(games):
        assert list(lot.game_moves(index)) == g.moves
        assert (lot.games["outcome"][index], lot.games["reason"][index]) == (g.outcome, g.reason)
    assert list(lot.game_columns["red"]) == [0, 1, 0, 1]
    assert list(lot.game_columns["black"]) == [1, 0, 1, 0]
    assert list(lot.game_columns["opening"]) == [0, 0, 1, 1]
    # game 0: four opening plies cost nothing, then a (red) and b alternate
    assert list(lot.ply_columns["evaluations"][:10]) == [0, 0, 0, 0, 2, 3, 2, 3, 2, 3]
    assert list(lot.ply_columns["flops"][10:20]) == [0, 0, 0, 0, 70, 50, 70, 50, 70, 50]
    ms = np.asarray(lot.ply_columns["ms"][:10])
    assert (ms[:4] == 0).all() and (ms[4:] > 0).all()


def test_the_random_player_is_legal_and_fixed_by_its_seed() -> None:
    def game(seed: int) -> list[int]:
        players = arena.RandomPlayer(seed), arena.RandomPlayer(seed + 1)
        return arena.play_game(*players, OPENINGS[0], max_plies=60)[0]

    assert game(1) == game(1) != game(2)


def test_an_engine_plays_through_the_driver() -> None:
    player = arena.build_player({"kind": "uci", "command": FAKE, "nodes": 10})
    try:
        assert player.identity == "uci:Fake 1:nodes=10:"
        moves, *_ = arena.play_game(player, Scripted(), OPENINGS[0], max_plies=12)
    finally:
        player.close()
    for ply in range(4, 12, 2):  # the fake engine's stated rule, computed here
        position = replay(moves[:ply])
        legal = sorted(position.legal_moves())
        assert moves[ply] == legal[position.key % len(legal)]


@pytest.fixture
def stored_model(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setenv(model_store.STORE_ENV, str(tmp_path / "store"))
    factors = dict.fromkeys(monitor.FACTORS)
    with monitor.start_run(
        tmp_path / "runs", "train", config={}, factors=factors, repo=repo
    ) as run:
        pass
    (run.directory / "weights.bin").write_bytes(b"w")
    return model_store.register(
        run.directory, [run.directory / "weights.bin"], "toy", model="toy/1.0.0", repo=repo
    )


def test_a_stored_model_becomes_a_player_through_its_family(
    repo: Path, stored_model: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = {"kind": "model", "model": "MDL-001", "settings": {"simulations": 8}}
    with pytest.raises(ValueError, match="no player adapter for family 'toy'"):
        arena.build_player(spec, repo)

    def adapter(model: model_store.Model, settings: dict) -> Scripted:
        assert (model.directory / "weights.bin").read_bytes() == b"w"
        return Scripted(f"toy:simulations={settings['simulations']}")

    monkeypatch.setitem(arena.ADAPTERS, "toy", adapter)
    player = arena.build_player(spec, repo)
    assert player.identity == f"MDL-001@{stored_model['content_hash'][:12]}:toy:simulations=8"
    with pytest.raises(ValueError, match="unknown kind"):
        arena.build_player({"kind": "oracle"})


def test_a_match_writes_a_run_record_and_its_games(repo: Path, tmp_path: Path) -> None:
    config = {
        "players": [{"kind": "random", "seed": 1}, {"kind": "random", "seed": 2}],
        "openings": {"count": 3, "plies": 4, "seed": 9},
        "max_plies": 40,
        "limits": {"evaluations": 10},
        "experiment": "EXP-001",
    }
    run, games = arena.run_match(config, tmp_path / "runs", repo=repo)
    record = monitor.read_run(run.directory)

    assert (record.run["kind"], record.run["status"]) == ("match", "completed")
    assert record.run["experiment"] == "EXP-001" and record.run["config"] == config
    assert record.run["factors"]["model_config"] == ["random:seed=1", "random:seed=2"]
    assert record.run["factors"]["inference_settings"] == {
        "limits": {"evaluations": 10, "flops": None},
        "max_plies": 40,
    }
    assert record.run["factors"]["evaluation_assets"] == {"random_openings": config["openings"]}
    assert len(games) == len(GamesLot(run.directory / "games")) == 6
    points = [record.summary[f"strength/points/{i}"] for i in (0, 1)]
    assert points[0]["value"] + points[1]["value"] == 6 and points[0]["n"] == 6
    assert points[0]["value"] == sum(g.score(0) for g in games)
    assert len(record.metrics) == 12
    score = record.summary["strength/score/0_against_1"]
    assert score["n"] == 3 and score["value"] == points[0]["value"] / 6
    assert score["interval"][0] <= score["value"] <= score["interval"][1]


def test_a_match_stopped_by_a_foul_keeps_its_games(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cast = {"honest": Scripted("a"), "cheat": Cheat("cheat")}
    monkeypatch.setattr(arena, "build_player", lambda spec, repo: cast[spec["kind"]])
    config = {
        "players": [{"kind": "honest"}, {"kind": "cheat"}],
        "openings": {"count": 2, "plies": 4, "seed": 9},
        "max_plies": 6,
    }
    with pytest.raises(Foul):
        arena.run_match(config, tmp_path / "runs", exploratory=True, repo=repo)
    (directory,) = (tmp_path / "runs").iterdir()
    record = monitor.read_run(directory)
    assert record.run["status"] == "failed"
    assert [e["event"] for e in record.events] == ["anomaly"]
    # the cheat moves honestly twice, once in each game of the first pair
    assert len(GamesLot(directory / "games")) == 2


def test_a_handicapped_engine_stays_within_its_margin(tmp_path: Path) -> None:
    # an engine with three lines: 50, 20 and -200 centipawns
    script = tmp_path / "lines.py"
    script.write_text(
        "import sys\n"
        "for line in sys.stdin:\n"
        "    if line.startswith('uci') and 'new' not in line: print('id name L\\nuciok')\n"
        "    elif line.startswith('isready'): print('readyok')\n"
        "    elif line.startswith('go'):\n"
        "        for i, (m, s) in enumerate([('h2e2', 50), ('b2e2', 20), ('a0a1', -200)], 1):\n"
        "            print(f'info depth 1 multipv {i} score cp {s} pv {m}')\n"
        "        print('bestmove h2e2')\n"
        "    elif line.startswith('quit'): break\n"
        "    sys.stdout.flush()\n"
    )
    seen = {}
    for margin in (0, 40, 1000):
        player = arena.UciPlayer([sys.executable, str(script)], 10, margin=margin, seed=2)
        seen[margin] = {move_to_text(player.move(Position(), ())[0]) for _ in range(40)}
        assert (f"margin={margin}" in player.identity) == (margin > 0)
        player.close()
    assert seen == {0: {"h2e2"}, 40: {"h2e2", "b2e2"}, 1000: {"h2e2", "b2e2", "a0a1"}}
