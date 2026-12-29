"""Lots on disk (D-023): games as move sequences, positions packed.

A lot is a directory of flat little-endian arrays plus ``format.json``, which
is written last, so a directory without it is an unfinished lot and is
refused. The layout of every file is in ``data/README.md``.

Writers check every game and position against the rules engine; readers
trust what a writer checked and decode whole batches inside the C core.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np

from thunderbolt.rules import Outcome, Position, Reason, core

if sys.byteorder != "little":
    raise ImportError("lots are little-endian arrays read in place; this machine is not")

GAMES_SCHEMA = "games-v1"
POSITIONS_SCHEMA = "positions-v1"

# A reason beyond those of the rules engine: the source ended the game (a ply
# limit, a resignation, an adjudication), so replaying it finds it unfinished.
ADJUDICATED = 15

# One record per game. `start` is a byte offset into starts.bin, or -1 for
# the opening array.
GAME_RECORD = np.dtype([("outcome", "u1"), ("reason", "u1"), ("plies", "<u2"), ("start", "<i4")])

_PACKED_HEAD = 13
_CLOCK_MAX = 255


def _column_files(directory: Path, scope: str, columns: Mapping[str, str]) -> dict[str, Any]:
    for name, dtype in columns.items():
        if not name.isidentifier():
            raise ValueError(f"not a column name: {name!r}")
        if np.dtype(dtype).base.byteorder == ">":
            raise ValueError(f"column {name!r} must be little-endian")
    return {name: (directory / f"{scope}.{name}.bin").open("wb") for name in columns}


def _exact(values: Any, dtype: str, count: int, name: str) -> bytes:
    """``values`` as ``count`` items of ``dtype``, refusing a lossy conversion.

    A dtype such as ``(4,)<i2`` stores four numbers per item.
    """
    kind = np.dtype(dtype)
    given = np.asarray(values)
    stored = given.astype(kind.base)
    if stored.shape != (count, *kind.shape) or not np.array_equal(stored, given):
        raise ValueError(f"column {name!r}: {count} values that fit {dtype} are required")
    return stored.tobytes()


def _packed_start(fen: str) -> tuple[Position, bytes]:
    position = Position(fen)
    if int(position.fen().split()[4]) > _CLOCK_MAX:
        raise ValueError(f"capture clock above {_CLOCK_MAX} cannot be stored: {fen!r}")
    return position, position.pack()


class _Writer:
    """Creates a lot directory; it must not exist, because lots are immutable."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self._files: list[Any] = []

    def _open(self, name: str) -> Any:
        handle = (self.directory / name).open("wb")
        self._files.append(handle)
        return handle

    def _finish(self, fmt: dict[str, Any]) -> None:
        for handle in self._files:
            handle.close()
        (self.directory / "format.json").write_text(json.dumps(fmt, indent=2) + "\n")

    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, _: BaseException | None, __: TracebackType | None
    ) -> None:
        if kind is None:
            self.close()
        else:  # no format.json: the directory stays an unfinished lot
            for handle in self._files:
                handle.close()


class GamesWriter(_Writer):
    """Writes a ``games-v1`` lot, one game at a time.

    ``ply_columns`` and ``game_columns`` map a column name to a numpy dtype
    string; every game then supplies one value per move, or one value. A
    dtype such as ``(4,)<i2`` holds four numbers per move.
    """

    def __init__(
        self,
        directory: Path,
        ply_columns: Mapping[str, str] | None = None,
        game_columns: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(directory)
        self._ply_types = dict(ply_columns or {})
        self._game_types = dict(game_columns or {})
        self._moves = self._open("moves.bin")
        self._games = self._open("games.bin")
        self._starts = self._open("starts.bin")
        self._ply = _column_files(self.directory, "ply", self._ply_types)
        self._game = _column_files(self.directory, "game", self._game_types)
        self._files += [*self._ply.values(), *self._game.values()]
        self._n_games = self._n_plies = self._starts_bytes = 0

    def add(
        self,
        moves: Sequence[int],
        outcome: Outcome = Outcome.ONGOING,
        reason: int = Reason.NONE,
        start: str | None = None,
        ply: Mapping[str, Any] | None = None,
        game: Mapping[str, Any] | None = None,
    ) -> None:
        """Appends a game after replaying it under the rules.

        A game the rules end must carry the outcome and reason they give. One
        they leave open is either unfinished (``ONGOING``, ``NONE``: an
        opening line, a solution) or ``ADJUDICATED`` with the source's result.
        """
        ply, game = ply or {}, game or {}
        if set(ply) != set(self._ply_types) or set(game) != set(self._game_types):
            raise ValueError("the columns given differ from the columns declared")
        position, packed = (Position(), b"") if start is None else _packed_start(start)
        for index, move in enumerate(moves):
            if position.outcome()[0] != Outcome.ONGOING:
                raise ValueError(f"move {index} is played after the game ended")
            position.push(move)
        ruled = position.outcome()
        if ruled[0] != Outcome.ONGOING:
            if (outcome, reason) != ruled:
                raise ValueError(f"the rules give {ruled}, the game says {(outcome, reason)}")
        elif (outcome, reason) != (Outcome.ONGOING, Reason.NONE) and (
            reason != ADJUDICATED or outcome == Outcome.ONGOING
        ):
            raise ValueError(f"the rules leave the game open, the game says {(outcome, reason)}")
        columns = [
            (handle, _exact(ply[name], self._ply_types[name], len(moves), name))
            for name, handle in self._ply.items()
        ] + [
            (handle, _exact([game[name]], self._game_types[name], 1, name))
            for name, handle in self._game.items()
        ]
        offset = self._starts_bytes if packed else -1
        record = np.array([(outcome, reason, len(moves), offset)], dtype=GAME_RECORD)
        self._moves.write(np.asarray(moves, dtype="<u2").tobytes())
        self._games.write(record.tobytes())
        self._starts.write(packed)
        for handle, data in columns:
            handle.write(data)
        self._n_games += 1
        self._n_plies += len(moves)
        self._starts_bytes += len(packed)

    def close(self) -> None:
        self._finish(
            {
                "schema": GAMES_SCHEMA,
                "games": self._n_games,
                "plies": self._n_plies,
                "starts_bytes": self._starts_bytes,
                "columns": {"ply": self._ply_types, "game": self._game_types},
            }
        )


class PositionsWriter(_Writer):
    """Writes a ``positions-v1`` lot: stand-alone positions with their labels."""

    def __init__(self, directory: Path, columns: Mapping[str, str] | None = None) -> None:
        super().__init__(directory)
        self._types = dict(columns or {})
        self._positions = self._open("positions.bin")
        self._columns = _column_files(self.directory, "position", self._types)
        self._files += self._columns.values()
        self._count = self._bytes = 0

    def add(self, fen: str, **values: Any) -> None:
        if set(values) != set(self._types):
            raise ValueError("the columns given differ from the columns declared")
        packed = _packed_start(fen)[1]
        columns = [
            (handle, _exact([values[name]], self._types[name], 1, name))
            for name, handle in self._columns.items()
        ]
        self._positions.write(packed)
        for handle, data in columns:
            handle.write(data)
        self._count += 1
        self._bytes += len(packed)

    def close(self) -> None:
        self._finish(
            {
                "schema": POSITIONS_SCHEMA,
                "positions": self._count,
                "positions_bytes": self._bytes,
                "columns": {"position": self._types},
            }
        )


def _format(directory: Path, schema: str) -> dict[str, Any]:
    path = directory / "format.json"
    if not path.is_file():
        raise FileNotFoundError(f"not a finished lot (no format.json): {directory}")
    fmt = json.loads(path.read_text())
    if fmt.get("schema") != schema:
        raise ValueError(f"{directory} holds {fmt.get('schema')!r}, not {schema!r}")
    return fmt


def _array(path: Path, dtype: Any, count: int) -> np.ndarray:
    """A file as a read-only array, mapped rather than read; its size must match."""
    dtype = np.dtype(dtype)
    if path.stat().st_size != count * dtype.itemsize:
        raise ValueError(f"{path} does not hold {count} items of {dtype}")
    if count == 0:  # an empty file cannot be mapped
        return np.empty(0, dtype)
    return np.memmap(path, dtype=dtype, mode="r", shape=(count,))


def _columns(directory: Path, scope: str, types: Mapping[str, str], count: int) -> dict:
    return {
        name: _array(directory / f"{scope}.{name}.bin", dtype, count)
        for name, dtype in types.items()
    }


def _outputs(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.empty((n, 90), np.uint8), np.empty(n, np.uint8), np.empty(n, np.uint8)


def _samples(values: Any, dtype: type) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype=dtype)
    if array.ndim != 1:
        raise ValueError("samples are given as a one-dimensional array")
    return array


class GamesLot:
    """A ``games-v1`` lot, opened for reading.

    ``moves`` holds every game end to end; game ``g`` owns
    ``moves[offsets[g]:offsets[g + 1]]``. ``ply_columns`` are aligned with
    ``moves``, ``game_columns`` and ``games`` with the games.
    """

    def __init__(self, directory: Path) -> None:
        directory = Path(directory)
        fmt = _format(directory, GAMES_SCHEMA)
        n_games, n_plies = fmt["games"], fmt["plies"]
        self.games = np.array(_array(directory / "games.bin", GAME_RECORD, n_games))
        self.moves = _array(directory / "moves.bin", "<u2", n_plies)
        self.offsets = np.zeros(n_games + 1, np.uint64)
        np.cumsum(self.games["plies"], out=self.offsets[1:])
        if self.offsets[-1] != n_plies:
            raise ValueError(f"{directory}: game lengths do not add up to the moves stored")
        self.ply_columns = _columns(directory, "ply", fmt["columns"]["ply"], n_plies)
        self.game_columns = _columns(directory, "game", fmt["columns"]["game"], n_games)
        self._start = np.ascontiguousarray(self.games["start"])
        # one spare byte so the array has an address even when no game has a start
        self._starts = np.zeros(fmt["starts_bytes"] + 1, np.uint8)
        self._starts[:-1] = _array(directory / "starts.bin", np.uint8, fmt["starts_bytes"])

    def __len__(self) -> int:
        return len(self.games)

    def game_moves(self, game: int) -> np.ndarray:
        return self.moves[int(self.offsets[game]) : int(self.offsets[game + 1])]

    def locate(self, index: Any) -> tuple[np.ndarray, np.ndarray]:
        """Game and ply of the positions in front of ``moves[index]``."""
        index = _samples(index, np.uint64)
        game = np.searchsorted(self.offsets, index, side="right") - 1
        return game.astype(np.uint32), (index - self.offsets[game]).astype(np.uint32)

    def boards(self, game: Any, ply: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decodes game ``game[i]`` after ``ply[i]`` moves, for every ``i``.

        Returns the boards (``n`` by 90, the piece codes of
        ``Position.piece_at``), the side to move, and the plies since the
        last capture capped at 255. Samples sorted by game and ply cost one
        move each; unsorted ones are replayed from the start of their game.
        """
        game, ply = _samples(game, np.uint32), _samples(ply, np.uint32)
        if game.shape != ply.shape:
            raise ValueError("game and ply must have the same length")
        boards, turn, rule = _outputs(len(game))
        code = core.tb_decode_games(
            self.moves.ctypes.data,
            self.offsets.ctypes.data,
            len(self),
            self._start.ctypes.data,
            self._starts.ctypes.data,
            game.ctypes.data,
            ply.ctypes.data,
            len(game),
            boards.ctypes.data,
            turn.ctypes.data,
            rule.ctypes.data,
        )
        if code:
            at = -code - 1
            raise IndexError(f"sample {at}: game {game[at]} has no ply {ply[at]}")
        return boards, turn, rule

    def position(self, game: int, ply: int) -> Position:
        """One position with its full history, replayed under the rules. Slow."""
        start = int(self._start[game])
        packed = bytes(self._starts[start : start + 29]) if start >= 0 else None
        position = Position.unpack(packed) if packed else Position()
        for move in self.game_moves(game)[:ply]:
            position.push(int(move))
        return position


class PositionsLot:
    """A ``positions-v1`` lot, opened for reading. ``columns`` align with it."""

    def __init__(self, directory: Path) -> None:
        directory = Path(directory)
        fmt = _format(directory, POSITIONS_SCHEMA)
        count, size = fmt["positions"], fmt["positions_bytes"]
        self._blob = np.zeros(size + 1, np.uint8)
        self._blob[:-1] = _array(directory / "positions.bin", np.uint8, size)
        self.offsets = np.zeros(count + 1, np.uint64)
        found = core.tb_packed_index(self._blob.ctypes.data, size, self.offsets.ctypes.data, count)
        if found != count:
            raise ValueError(f"{directory}: positions.bin does not hold {count} positions")
        self.columns = _columns(directory, "position", fmt["columns"]["position"], count)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def boards(self, index: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decodes the positions at ``index``; see :meth:`GamesLot.boards`."""
        index = _samples(index, np.uint64)
        boards, turn, rule = _outputs(len(index))
        code = core.tb_decode_packed(
            self._blob.ctypes.data,
            self.offsets.ctypes.data,
            len(self),
            index.ctypes.data,
            len(index),
            boards.ctypes.data,
            turn.ctypes.data,
            rule.ctypes.data,
        )
        if code:
            raise IndexError(f"sample {-code - 1}: no position {index[-code - 1]}")
        return boards, turn, rule

    def position(self, index: int) -> Position:
        return Position.unpack(
            bytes(self._blob[int(self.offsets[index]) : int(self.offsets[index + 1])])
        )
