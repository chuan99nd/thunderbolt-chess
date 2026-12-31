"""Xiangqi rules: the ground truth for legal moves and game end.

The work is done by ``core.c``, compiled on first import and cached. Squares
are numbered 0..89 as ``rank * 9 + file`` with rank 0 at Red's back rank; a
move is the integer ``from * 90 + to``, so it doubles as a policy index.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import subprocess
from enum import IntEnum
from pathlib import Path

import numpy as np

START_FEN = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"

# Set to 1 before import to load the build with work counters and self-checks.
DEBUG_ENV = "THUNDERBOLT_RULES_DEBUG"
# Where compiled cores are cached; point it at persistent storage on Colab.
BUILD_DIR_ENV = "THUNDERBOLT_BUILD_DIR"

_SOURCE = Path(__file__).with_name("core.c")
_CFLAGS = ("-O3", "-std=c11", "-fPIC", "-shared")
_MAX_MOVES = 128
_COUNTERS = (
    "nodes",
    "gen_calls",
    "pseudo_moves",
    "legal_moves",
    "legality_tests",
    "attack_tests",
    "makes",
    "captures",
    "self_checks",
    "self_check_failures",
)


class Outcome(IntEnum):
    ONGOING = 0
    RED_WINS = 1
    BLACK_WINS = 2
    DRAW = 3


class Reason(IntEnum):
    NONE = 0
    CHECKMATE = 1
    STALEMATE = 2
    PERPETUAL_CHECK = 3
    REPETITION = 4
    MOVE_LIMIT = 5
    INSUFFICIENT_MATERIAL = 6


def _build(debug: bool) -> Path:
    """Compile the core if no cached build matches this source and machine."""
    compiler = os.environ.get("CC", "cc")
    flags = _CFLAGS + (("-DTB_DEBUG",) if debug else ())
    version = subprocess.run([compiler, "--version"], capture_output=True, text=True, check=True)
    identity = [_SOURCE.read_text(), *flags, version.stdout, platform.system(), platform.machine()]
    digest = hashlib.sha256("\0".join(identity).encode()).hexdigest()[:16]
    build_dir = Path(os.environ.get(BUILD_DIR_ENV) or _SOURCE.with_name("_build"))
    library = build_dir / f"core-{digest}{'-debug' if debug else ''}.so"
    if not library.exists():
        build_dir.mkdir(parents=True, exist_ok=True)
        partial = library.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run([compiler, *flags, str(_SOURCE), "-o", str(partial)], check=True)
        partial.replace(library)  # atomic, so parallel imports cannot see half a file
    return library


def _load() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_build(os.environ.get(DEBUG_ENV) == "1")))
    pos, moves = ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16)
    ptr, u64 = ctypes.c_void_p, ctypes.c_uint64
    signatures = {
        "tb_pos_size": (ctypes.c_size_t, []),
        "tb_set_fen": (ctypes.c_int, [pos, ctypes.c_char_p]),
        "tb_get_fen": (None, [pos, ctypes.c_char_p]),
        "tb_turn": (ctypes.c_int, [pos]),
        "tb_ply": (ctypes.c_uint32, [pos]),
        "tb_key": (ctypes.c_uint64, [pos]),
        "tb_in_check": (ctypes.c_int, [pos]),
        "tb_piece_at": (ctypes.c_int, [pos, ctypes.c_int]),
        "tb_perft": (ctypes.c_uint64, [pos, ctypes.c_int]),
        "tb_legal_moves": (ctypes.c_int, [pos, moves]),
        "tb_push": (ctypes.c_int, [pos, ctypes.c_uint16]),
        "tb_pop": (ctypes.c_int, [pos]),
        "tb_outcome": (ctypes.c_int, [pos]),
        "tb_pack": (ctypes.c_int, [pos, ctypes.c_char_p]),
        "tb_unpack": (ctypes.c_int, [pos, ctypes.c_char_p, ctypes.c_size_t]),
        "tb_legal_batch": (ctypes.c_int64, [ptr, ptr, u64, ptr, ctypes.c_int]),
        "tb_packed_index": (ctypes.c_int64, [ptr, u64, ptr, u64]),
        "tb_decode_packed": (ctypes.c_int64, [ptr, ptr, u64, ptr, u64, ptr, ptr, ptr]),
        "tb_decode_games": (
            ctypes.c_int64,
            [ptr, ptr, u64, ptr, ptr, ptr, ptr, u64, ptr, ptr, ptr],
        ),
        "tb_debug_enabled": (ctypes.c_int, []),
        "tb_counter_count": (ctypes.c_int, []),
        "tb_counters": (None, [ctypes.POINTER(ctypes.c_uint64)]),
        "tb_counters_reset": (None, []),
    }
    for name, (restype, argtypes) in signatures.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = restype, argtypes
    if lib.tb_counter_count() != len(_COUNTERS):
        raise RuntimeError("counter names are out of step with core.c")
    return lib


_lib = _load()
_POS_SIZE = _lib.tb_pos_size()
_PACKED_MAX = 29

# The loaded core, for callers that hand it whole arrays (the data module).
# Its bulk functions take addresses and trust them; see core.c for each one.
core = _lib


def legal_moves(
    boards: np.ndarray, turn: np.ndarray, *, allow_waiting_check: bool = False
) -> np.ndarray:
    """The legal moves of ``n`` boards at once: ``n`` by 128, unused places 65535.

    ``boards`` is ``n`` by 90 piece codes and ``turn`` the side to move. The
    counterpart of :meth:`Position.legal_moves` for whole batches.

    A board on which the side not to move stands in check is refused, since
    no game reaches it. ``allow_waiting_check`` accepts it, to ask what a side
    could do if it were its turn. Its moves then include the capture of the
    other side's king, except by a piece pinned to its own. Every other
    check on the board stays.
    """
    boards = np.ascontiguousarray(boards, np.uint8)
    turn = np.ascontiguousarray(turn, np.uint8)
    if boards.shape != (len(turn), 90) or turn.ndim != 1:
        raise ValueError(f"not a batch of boards: {boards.shape} with {turn.shape}")
    moves = np.empty((len(turn), _MAX_MOVES), np.uint16)
    code = core.tb_legal_batch(
        boards.ctypes.data, turn.ctypes.data, len(turn), moves.ctypes.data, allow_waiting_check
    )
    if code:
        raise ValueError(f"board {-code - 1} is not a position")
    return moves


def move_to_text(move: int) -> str:
    """Coordinate text for a move: files a-i, ranks 0-9, for example ``h2e2``."""
    origin, target = divmod(move, 90)
    return "".join(f"{'abcdefghi'[sq % 9]}{sq // 9}" for sq in (origin, target))


def move_from_text(text: str) -> int:
    """Inverse of :func:`move_to_text`."""
    if len(text) != 4 or text[0] not in "abcdefghi" or text[2] not in "abcdefghi":
        raise ValueError(f"not a move: {text!r}")
    origin = int(text[1]) * 9 + ord(text[0]) - ord("a")
    target = int(text[3]) * 9 + ord(text[2]) - ord("a")
    return origin * 90 + target


class Position:
    """A game: the current board and the moves that led to it."""

    __slots__ = ("_buf", "_moves")

    def __init__(self, fen: str = START_FEN) -> None:
        self._buf = ctypes.create_string_buffer(_POS_SIZE)
        self._moves = (ctypes.c_uint16 * _MAX_MOVES)()
        code = _lib.tb_set_fen(self._buf, fen.encode())
        if code:
            raise ValueError(f"invalid FEN (code {code}): {fen!r}")

    def copy(self) -> Position:
        other = Position.__new__(Position)
        other._buf = ctypes.create_string_buffer(self._buf.raw, _POS_SIZE)
        other._moves = (ctypes.c_uint16 * _MAX_MOVES)()
        return other

    @classmethod
    def unpack(cls, data: bytes) -> Position:
        """The position :meth:`pack` wrote, read from the front of ``data``."""
        self = cls.__new__(cls)
        self._buf = ctypes.create_string_buffer(_POS_SIZE)
        self._moves = (ctypes.c_uint16 * _MAX_MOVES)()
        code = _lib.tb_unpack(self._buf, data, len(data))
        if code < 0:
            raise ValueError(f"invalid packed position (code {code})")
        return self

    def pack(self) -> bytes:
        """The board, side to move and capture clock in 13 to 29 bytes.

        The move number is not kept, and a clock above 255 is stored as 255.
        """
        out = ctypes.create_string_buffer(_PACKED_MAX)
        size = _lib.tb_pack(self._buf, out)
        if size < 0:
            raise ValueError("more than 32 pieces cannot be packed")
        return out.raw[:size]

    def fen(self) -> str:
        out = ctypes.create_string_buffer(128)
        _lib.tb_get_fen(self._buf, out)
        return out.value.decode()

    @property
    def turn(self) -> int:
        """0 when Red is to move, 1 when Black is."""
        return _lib.tb_turn(self._buf)

    @property
    def ply(self) -> int:
        """Moves played since the position was set up."""
        return _lib.tb_ply(self._buf)

    @property
    def key(self) -> int:
        """64-bit hash of board and side to move."""
        return _lib.tb_key(self._buf)

    def piece_at(self, square: int) -> int:
        """0 for empty, else type 1-7 (K A B N R C P), plus 8 for Black."""
        if not 0 <= square < 90:
            raise ValueError(f"not a square: {square}")
        return _lib.tb_piece_at(self._buf, square)

    def in_check(self) -> bool:
        return bool(_lib.tb_in_check(self._buf))

    def legal_moves(self) -> list[int]:
        return self._moves[: _lib.tb_legal_moves(self._buf, self._moves)]

    def push(self, move: int) -> None:
        code = _lib.tb_push(self._buf, move) if 0 <= move < 8100 else -1
        if code == -1:
            raise ValueError(f"illegal move {move} in {self.fen()}")
        if code:
            raise OverflowError("game longer than the rules core can record")

    def pop(self) -> None:
        if _lib.tb_pop(self._buf):
            raise IndexError("no move to take back")

    def outcome(self) -> tuple[Outcome, Reason]:
        packed = _lib.tb_outcome(self._buf)
        return Outcome(packed & 15), Reason(packed >> 4)

    def perft(self, depth: int) -> int:
        """Number of legal move sequences of exactly ``depth`` plies."""
        return _lib.tb_perft(self._buf, depth)


def debug_enabled() -> bool:
    return bool(_lib.tb_debug_enabled())


def debug_counters() -> dict[str, int]:
    """Work counts since the last reset; all zero unless the debug build is loaded."""
    values = (ctypes.c_uint64 * len(_COUNTERS))()
    _lib.tb_counters(values)
    return dict(zip(_COUNTERS, values, strict=True))


def reset_debug_counters() -> None:
    _lib.tb_counters_reset()
