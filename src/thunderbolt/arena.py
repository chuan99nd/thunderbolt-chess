"""The arena: games between players, every opening twice with colours swapped.

Every design meets the others through :class:`Player`. The arena owns the
game: it applies the rules, measures what each move cost, stops a player
that breaks a rule or its budget, and stores every game (D-025; the match
protocol is docs/METHODOLOGY.md section 2).
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Protocol

from thunderbolt import model_store, monitor, rating
from thunderbolt.data.lots import ADJUDICATED, GamesWriter
from thunderbolt.rules import Outcome, Position, move_from_text, move_to_text
from thunderbolt.uci import Engine


@dataclass(frozen=True)
class Spent:
    """What one move cost its player, as the budget card counts it (docs/COMPUTE.md)."""

    evaluations: int = 0  # forward passes of the network
    flops: float = 0.0  # network FLOPs


@dataclass(frozen=True)
class Limits:
    """Caps on a single move; None leaves an axis uncapped."""

    evaluations: int | None = None
    flops: float | None = None


NO_LIMITS = Limits()


class Player(Protocol):
    """Anything that can be asked for a move.

    ``identity`` says exactly what is playing, settings included; it is
    what a match records as the player. ``move`` is given a copy of the
    position, which it may search on freely, and every move played from
    the opening array up to it. It returns a move and what the move cost.
    """

    identity: str

    def new_game(self) -> None: ...

    def move(self, position: Position, history: Sequence[int]) -> tuple[int, Spent]: ...

    def close(self) -> None: ...


class Foul(RuntimeError):
    """A player made an illegal move or overran its budget; the match stops."""


@dataclass(frozen=True)
class Game:
    """One finished game. The per-ply lists are zero over the opening's plies."""

    red: int  # index of the player with the first move
    black: int
    opening: int
    opening_plies: int
    moves: list[int]
    outcome: Outcome
    reason: int
    ms: list[float]
    evaluations: list[int]
    flops: list[float]

    def score(self, player: int) -> float:
        """1 for a win, 0.5 for a draw, 0 for a loss."""
        if self.outcome == Outcome.DRAW:
            return 0.5
        return float((self.outcome == Outcome.RED_WINS) == (player == self.red))


def play_game(
    red: Player,
    black: Player,
    opening: Sequence[int],
    *,
    limits: Limits = NO_LIMITS,
    max_plies: int = 300,
) -> tuple[list[int], Outcome, int, list[tuple[float, Spent]]]:
    """Plays one game from ``opening``; a game of ``max_plies`` is adjudicated drawn.

    Returns the moves, the result as the rules give it, and the cost of
    every move played by a player.
    """
    position, moves, costs = Position(), list(opening), []
    for move in opening:
        position.push(move)
    red.new_game()
    black.new_game()
    while True:
        outcome, reason = position.outcome()
        if outcome != Outcome.ONGOING:
            return moves, outcome, reason, costs
        if len(moves) >= max_plies:
            return moves, Outcome.DRAW, ADJUDICATED, costs
        player = (red, black)[position.turn]
        started = time.perf_counter()
        move, spent = player.move(position.copy(), tuple(moves))
        elapsed = (time.perf_counter() - started) * 1000
        for axis, cap in asdict(limits).items():
            if cap is not None and getattr(spent, axis) > cap:
                raise Foul(
                    f"{player.identity} spent {getattr(spent, axis)} {axis} on ply "
                    f"{len(moves)}, over the cap of {cap}"
                )
        try:
            position.push(move)
        except ValueError as error:
            raise Foul(f"{player.identity}, ply {len(moves)}: {error}") from error
        moves.append(move)
        costs.append((elapsed, spent))


def play_match(
    players: Sequence[Player],
    openings: Sequence[Sequence[int]],
    *,
    limits: Limits = NO_LIMITS,
    max_plies: int = 300,
    on_game: Callable[[Game], None] | None = None,
) -> list[Game]:
    """Every pairing of ``players`` over every opening, both ways round.

    Games ``2k`` and ``2k + 1`` of a pairing are a pair: the same opening
    with the colours swapped, the unit every analysis works on.
    """
    games = []
    for first, second in combinations(range(len(players)), 2):
        for index, opening in enumerate(openings):
            for red, black in ((first, second), (second, first)):
                moves, outcome, reason, costs = play_game(
                    players[red], players[black], opening, limits=limits, max_plies=max_plies
                )
                quiet = [0] * len(opening)
                game = Game(
                    red=red,
                    black=black,
                    opening=index,
                    opening_plies=len(opening),
                    moves=moves,
                    outcome=outcome,
                    reason=reason,
                    ms=quiet + [ms for ms, _ in costs],
                    evaluations=quiet + [spent.evaluations for _, spent in costs],
                    flops=quiet + [spent.flops for _, spent in costs],
                )
                games.append(game)
                if on_game:
                    on_game(game)
    return games


def pair_scores(games: Sequence[Game], player: int, opponent: int) -> list[float]:
    """``player``'s mean score in each pair against ``opponent``: 0, 0.25, ... 1."""
    ours = [g for g in games if {g.red, g.black} == {player, opponent}]
    if len(ours) % 2 or any(
        a.opening != b.opening for a, b in zip(ours[::2], ours[1::2], strict=True)
    ):
        raise ValueError("the games do not come in pairs")
    return [
        (a.score(player) + b.score(player)) / 2 for a, b in zip(ours[::2], ours[1::2], strict=True)
    ]


def write_games(games: Sequence[Game], directory: Path) -> None:
    """Stores the games as a ``games-v1`` directory, with what every move cost.

    The writer replays each game under the rules, so a result the arena
    got wrong is refused here. These games start from evaluation openings
    and are never training data (data/README.md).
    """
    ply = {"ms": "<f8", "evaluations": "<u4", "flops": "<f8"}
    per_game = {"red": "u1", "black": "u1", "opening": "<u4", "opening_plies": "<u2"}
    with GamesWriter(directory, ply, per_game) as writer:
        for g in games:
            writer.add(
                g.moves,
                g.outcome,
                g.reason,
                ply={name: getattr(g, name) for name in ply},
                game={name: getattr(g, name) for name in per_game},
            )


def random_openings(count: int, plies: int, seed: int) -> list[tuple[int, ...]]:
    """``count`` different lines of uniformly random legal moves from the opening array.

    A stand-in until the frozen opening suite exists; a match played from
    these is not on the suite's scale.
    """
    rng, found = random.Random(seed), set()
    while len(found) < count:
        position, line = Position(), []
        while len(line) < plies and position.outcome()[0] == Outcome.ONGOING:
            line.append(rng.choice(position.legal_moves()))
            position.push(line[-1])
        if len(line) == plies and position.outcome()[0] == Outcome.ONGOING:
            found.add(tuple(line))
    return sorted(found)


class RandomPlayer:
    """Plays a uniformly random legal move: the weakest anchor (Q-006)."""

    def __init__(self, seed: int) -> None:
        self.identity = f"random:seed={seed}"
        self._rng = random.Random(seed)

    def new_game(self) -> None:
        pass

    def move(self, position: Position, history: Sequence[int]) -> tuple[int, Spent]:
        return self._rng.choice(position.legal_moves()), Spent()

    def close(self) -> None:
        pass


class UciPlayer:
    """An external engine at a fixed number of nodes per move.

    With a ``margin`` it is handicapped: it plays any of its candidate
    lines (the engine's ``MultiPV`` option) scored within that many
    centipawns of the best, each equally likely.
    """

    def __init__(
        self,
        command: Sequence[str],
        nodes: int,
        options: Mapping[str, str | int] | None = None,
        *,
        margin: int = 0,
        seed: int = 0,
    ) -> None:
        self._margin, self._rng = margin, random.Random(seed)
        self._engine, self._nodes = Engine(command, options), nodes
        settings = ",".join(f"{name}={value}" for name, value in sorted((options or {}).items()))
        self.identity = f"uci:{self._engine.identity}:nodes={nodes}:{settings}"
        if margin:
            self.identity += f":margin={margin}:seed={seed}"

    def new_game(self) -> None:
        self._engine.new_game()

    def move(self, position: Position, history: Sequence[int]) -> tuple[int, Spent]:
        best, lines = self._engine.search([move_to_text(m) for m in history], self._nodes)
        if best is None:
            raise Foul(f"{self.identity} has no move in {position.fen()}")
        if self._margin and lines:
            floor = max(score for _, score in lines) - self._margin
            best = self._rng.choice([m for m, score in lines if m and score >= floor] or [best])
        return move_from_text(best), Spent()

    def close(self) -> None:
        self._engine.close()


def _policy_player(model: model_store.Model, settings: Mapping[str, Any]) -> Player:
    from thunderbolt import policy_player  # brings in PyTorch, which other matches do without

    return policy_player.from_store(model, settings)


# One entry per model family: how a registered model becomes a player. A
# family adds its line here when its model code lands.
ADAPTERS: dict[str, Callable[[model_store.Model, Mapping[str, Any]], Player]] = {
    "board-transformer": _policy_player,
}


def build_player(spec: Mapping[str, Any], repo: Path = model_store.REPO) -> Player:
    """A player from its description in a match config.

    ``kind`` is ``random`` (with ``seed``), ``uci`` (``command``, ``nodes``,
    ``options``, ``margin``, ``seed``) or ``model`` (``model``: an ID in the model store, and
    ``settings`` for its family's adapter).
    """
    spec = dict(spec)
    kind = spec.pop("kind")
    if kind == "random":
        return RandomPlayer(**spec)
    if kind == "uci":
        return UciPlayer(**spec)
    if kind == "model":
        model = model_store.load(spec["model"], repo=repo)
        family = model.manifest["family"]
        if family not in ADAPTERS:
            raise ValueError(f"{model.manifest['id']}: no player adapter for family {family!r}")
        player = ADAPTERS[family](model, spec.get("settings", {}))
        player.identity = f"{model.ref}:{player.identity}"
        return player
    raise ValueError(f"unknown kind of player: {kind!r}")


def run_match(
    config: Mapping[str, Any],
    runs_dir: Path,
    *,
    exploratory: bool = False,
    repo: Path = monitor.REPO,
) -> tuple[monitor.Run, list[Game]]:
    """Plays the match a config describes and writes its run record.

    The config holds ``players`` (a list for :func:`build_player`),
    ``openings`` (``count``, ``plies``, ``seed``), and optionally
    ``max_plies``, ``limits`` and ``experiment``. The games are stored
    under the run directory as ``games/``, also when a foul stops the match.
    The summary holds each pairing's score and Elo difference with their
    95% intervals, the pair being the unit (``n`` counts pairs).
    """
    limits = Limits(**config.get("limits", {}))
    max_plies = config.get("max_plies", 300)
    openings = random_openings(**config["openings"])
    players = [build_player(spec, repo) for spec in config["players"]]
    try:
        identities = [player.identity for player in players]
        factors = dict.fromkeys(monitor.FACTORS) | {
            "model_config": identities,
            "seeds": {"openings": config["openings"]["seed"]},
            "inference_settings": {"limits": asdict(limits), "max_plies": max_plies},
            "evaluation_assets": {"random_openings": dict(config["openings"])},
        }
        with monitor.start_run(
            runs_dir,
            "match",
            config=dict(config),
            factors=factors,
            exploratory=exploratory,
            experiment=config.get("experiment"),
            repo=repo,
        ) as run:
            games: list[Game] = []

            def record(game: Game) -> None:
                games.append(game)
                run.log("strength/red_score", game.score(game.red), step=len(games))
                run.log("strength/plies", len(game.moves), step=len(games))

            try:
                play_match(players, openings, limits=limits, max_plies=max_plies, on_game=record)
            finally:  # a match stopped by a foul keeps the games played before it
                write_games(games, run.directory / "games")
            for index in range(len(players)):
                mine = [g for g in games if index in (g.red, g.black)]
                points = sum(g.score(index) for g in mine)
                run.summarize(f"strength/points/{index}", points, n=len(mine), interval=None)
            for a, b in combinations(range(len(players)), 2):
                found = rating.estimate(pair_scores(games, a, b))
                name = f"{a}_against_{b}"
                run.summarize(
                    f"strength/score/{name}",
                    found.score,
                    n=found.pairs,
                    interval=found.score_interval,
                )
                if found.elo_interval:  # a score of 0 or 1 bounds no Elo difference
                    run.summarize(
                        f"strength/elo/{name}",
                        found.elo,
                        n=found.pairs,
                        interval=found.elo_interval,
                    )
        return run, games
    finally:
        for player in players:
            player.close()
