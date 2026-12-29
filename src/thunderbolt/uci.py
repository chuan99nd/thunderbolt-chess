"""Drive an external engine over the UCI protocol.

The engine is a separate program, spoken to through its standard input and
output and never linked or copied (its licence is its own). Used to label
data and, later, as an anchor opponent.
"""

from __future__ import annotations

import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Self

# A forced mate in n plies is reported as MATE - n, so nearer mates score higher.
MATE = 32000


class EngineError(RuntimeError):
    """The engine stopped, or said something the protocol does not allow."""


def parse_lines(lines: Sequence[str]) -> list[tuple[str | None, int]]:
    """The engine's candidate lines from its ``info`` output, in its ranking.

    Each is the first move of the line (None if the engine printed no line)
    and its score for the side to move in centipawns, mates as described at
    ``MATE``. For every rank the last exact score counts. A search cut off
    mid-iteration has gone one ply deeper for the top ranks than for the
    rest, so the scores are not always in descending order; and a lower
    rank can be left holding a move a higher rank now has, in which case
    the lower one is dropped.
    """
    ranked: dict[int, tuple[str | None, int]] = {}
    for line in lines:
        words = line.split()
        if words[:1] != ["info"] or "score" not in words or "bound" in line:
            continue
        kind, value = words[words.index("score") + 1 : words.index("score") + 3]
        if kind == "cp":
            score = int(value)
        elif kind == "mate":
            score = MATE - int(value) if int(value) > 0 else -MATE - int(value)
        else:
            continue
        rank = int(words[words.index("multipv") + 1]) if "multipv" in words else 1
        ranked[rank] = (words[words.index("pv") + 1] if "pv" in words else None, score)
    found, seen = [], set()
    for rank in sorted(ranked):
        if ranked[rank][0] is None or ranked[rank][0] not in seen:
            found.append(ranked[rank])
            seen.add(ranked[rank][0])
    return found


class Engine:
    """One engine process. Not safe to share between threads."""

    def __init__(
        self,
        command: Sequence[str],
        options: Mapping[str, str | int] | None = None,
        cwd: Path | None = None,
    ) -> None:
        self._process = subprocess.Popen(
            list(command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            cwd=cwd,
        )
        self._send("uci")
        self.identity = ""
        for line in self._until("uciok"):
            if line.startswith("id name "):
                self.identity = line[len("id name ") :]
        for name, value in (options or {}).items():
            self._send(f"setoption name {name} value {value}")
        self._ready()

    def _send(self, line: str) -> None:
        try:
            self._process.stdin.write(line + "\n")
            self._process.stdin.flush()
        except BrokenPipeError as error:
            raise EngineError(f"engine is gone; could not send {line!r}") from error

    def _until(self, word: str) -> list[str]:
        """Lines up to and including the first that starts with ``word``."""
        lines = []
        while True:
            line = self._process.stdout.readline()
            if not line:
                raise EngineError(f"engine closed its output before {word!r}")
            lines.append(line.strip())
            if lines[-1].startswith(word):
                return lines

    def _ready(self) -> None:
        self._send("isready")
        self._until("readyok")

    def new_game(self) -> None:
        """Forget everything learned from earlier searches."""
        self._send("ucinewgame")
        self._ready()

    def search(
        self, moves: Sequence[str], nodes: int, start_fen: str | None = None
    ) -> tuple[str | None, list[tuple[str | None, int]]]:
        """Searches the position reached by ``moves`` for about ``nodes`` nodes.

        Returns the engine's move, or None when it has none, and its lines
        as :func:`parse_lines` gives them: one unless the ``MultiPV`` option
        asks for more.
        """
        root = f"fen {start_fen}" if start_fen else "startpos"
        self._send(f"position {root}" + (" moves " + " ".join(moves) if moves else ""))
        self._send(f"go nodes {nodes}")
        lines = self._until("bestmove")
        best = lines[-1].split()[1]
        return (None if best == "(none)" else best), parse_lines(lines[:-1])

    def close(self) -> None:
        if self._process.poll() is None:
            try:
                self._send("quit")
                self._process.wait(timeout=5)
            except (EngineError, subprocess.TimeoutExpired):
                self._process.kill()
        for stream in (self._process.stdin, self._process.stdout):
            stream.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, _: type[BaseException] | None, __: BaseException | None, ___: TracebackType | None
    ) -> None:
        self.close()
