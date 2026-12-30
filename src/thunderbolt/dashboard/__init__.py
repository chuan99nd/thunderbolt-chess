"""The owner's view (docs/MONITORING.md section 7): a small read-only web server.

Every page is made from files of this checkout at the moment it is asked
for: model versions, datasets, experiment plans, and run records, both the published
ones in ``experiments/*/results/`` and the local ones in ``runs/``. Nothing
is stored here and nothing is written.
"""

from __future__ import annotations

import html
import json
import math
import posixpath
import re
import threading
import time
from collections.abc import Iterable
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import markdown
import numpy as np

from thunderbolt import model_store, monitor
from thunderbolt.dashboard import datasets, machine, play
from thunderbolt.data.lots import GamesLot
from thunderbolt.rules import Position, move_to_text

REPO = model_store.REPO

_HERE = Path(__file__).parent
_PAGE = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/vi.js": ("vi.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
    "/favicon.svg": ("favicon.svg", "image/svg+xml"),
}
_READABLE = {".md", ".yaml", ".py"}
_CURVE_POINTS = 800
# Largest value the cost question accepts, so that a typo cannot stall the server.
_MOST = {"layers": 48, "width": 2048, "heads": 64, "feed_forward": 16384}


def render(text: str, folder: str) -> str:
    """Markdown as HTML, with links to files of the repo pointing at ``/doc/``."""
    text = re.sub(r"```mermaid\n.*?```", "", text, flags=re.S)  # drawn by the page instead
    text = text.replace("- [ ] ", "- ☐ ").replace("- [x] ", "- ☑ ")
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"], tab_length=2)

    def link(match: re.Match[str]) -> str:
        target = match[1]
        if target.startswith(("http://", "https://", "#", "mailto:")):
            return match[0]
        path, _, anchor = target.partition("#")
        path = posixpath.normpath(posixpath.join(folder, path))
        return f'href="/doc/{path}{"#" + anchor if anchor else ""}"'

    return re.sub(r'href="([^"]*)"', link, body)


def section(text: str, heading: str, level: int = 2) -> str:
    """The body of the section whose title starts with ``heading``; empty if none does.

    ``level`` is the number of ``#`` in front of the title.
    """
    title = rf"^#{{{level}}} {re.escape(heading)}"
    found = re.search(rf"{title}.*?\n(.*?)(?=^#{{2,{level}}} |\Z)", text, re.M | re.S)
    return found[1] if found else ""


def _versions(repo: Path) -> list[dict[str, Any]]:
    found = []
    for path in sorted((repo / "models").glob("*/*/metadata.yaml")):
        ref = path.parent.relative_to(repo / "models").as_posix()
        readme = (path.parent / "README.md").read_text()
        folder = path.parent.relative_to(repo).as_posix()
        found.append(
            {
                "ref": ref,
                "metadata": model_store.version(ref, repo),
                "readme": f"{folder}/README.md",
                "sections": {
                    name: render(section(readme, heading), folder)
                    for name, heading in {
                        "reasons": "Why it is built this way",
                        "expected": "What is expected of it",
                        "limits": "What it cannot do",
                        "next": "Versions that depart from it",
                    }.items()
                },
            }
        )
    return found


def _experiments(repo: Path) -> list[dict[str, Any]]:
    found = []
    registry = (repo / "experiments" / "REGISTRY.md").read_text()
    for path in sorted((repo / "experiments").glob("EXP-*/plan.md")):
        text, folder = path.read_text(), path.parent.relative_to(repo).as_posix()
        name = path.parent.name[:7]
        row = re.search(rf"^\| {name} \|(.*)\|$", registry, re.M)
        cells = [cell.strip() for cell in row[1].split("|")] if row else []
        checks = section(text, "8.")
        found.append(
            {
                "id": name,
                "title": text.splitlines()[0].lstrip("# "),
                "status": cells[2] if len(cells) > 2 else "unregistered",
                "hypothesis": cells[3] if len(cells) > 3 else "",
                "result": cells[4] if len(cells) > 4 else "",
                "plan": f"{folder}/plan.md",
                "checks": {
                    "done": len(re.findall(r"^- \[x\]", checks, re.M)),
                    "all": len(re.findall(r"^- \[[ x]\]", checks, re.M)),
                },
                "sections": {
                    name: render(section(text, heading), folder)
                    for name, heading in {
                        "question": "1.",
                        "design": "3.",
                        "analysis": "4.",
                        "predictions": "5.",
                        "decision": "6.",
                        "cost": "7.",
                        "checks": "8.",
                    }.items()
                },
            }
        )
    return found


def run_folders(repo: Path, runs_dir: Path) -> dict[str, tuple[str, Path]]:
    """Every run this checkout can see, by ID: where it was found, and its folder."""
    found = {path.parent.name: ("local", path.parent) for path in runs_dir.glob("*/run.json")}
    # a published record is the final one, so it wins over the local copy
    for path in (repo / "experiments").glob("EXP-*/results/*/run.json"):
        found[path.parent.name] = ("published", path.parent)
    return dict(sorted(found.items(), reverse=True))


def _finite(value: Any) -> Any:
    """``value`` with NaN and infinities as None: JSON has no word for them."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite(item) for item in value]
    return value


def _name(record: dict[str, Any]) -> str | None:
    """What a training of an experiment makes, as models are named: ``plain-s1``.

    A tuning run adds its peak learning rate, the thing it is there to try.
    """
    config = record["config"]
    if record["kind"] != "train" or "arm" not in config:
        return None
    name = f"{config['arm']}-s{record['factors']['seeds'][0]}"
    tuned = config.get("purpose") == "tuning"
    return f"{name}, lr {config['training']['learning_rate']:g}" if tuned else name


def _progress(folder: Path, record: dict[str, Any]) -> dict[str, Any] | None:
    """How far a training still marked running is, from the samples it has written.

    ``left`` is seconds at its average speed so far, scoring included and time
    switched off not, and None before the first step; ``silent`` is seconds
    since it last wrote. A killed process never marks its run as ended, so
    silence is the only sign.
    """
    steps = record["config"].get("training", {}).get("steps")
    if record["kind"] != "train" or record["status"] != "running" or not steps:
        return None
    samples = monitor.read_metrics(folder)
    if not samples:
        return {"step": 0, "steps": steps, "left": None, "silent": None}
    times, step = [sample["wall_time"] for sample in samples], samples[-1]["step"]
    worked = sum(b - a for a, b in pairwise(times) if b - a < 60)
    left = worked / step * (steps - step) if step else None
    return {"step": step, "steps": steps, "left": left, "silent": time.time() - times[-1]}


def _run(source: str, folder: Path) -> dict[str, Any]:
    record = json.loads((folder / "run.json").read_text())
    summary = folder / "summary.json"
    keep = ("run_id", "kind", "status", "exploratory", "debug", "started", "finished")
    keep += ("experiment", "baseline", "git", "factors", "hardware")
    return {name: record[name] for name in keep} | {
        "source": source,
        "name": _name(record),
        "progress": _progress(folder, record),
        "torch": record["versions"].get("torch"),
        "summary": json.loads(summary.read_text()) if summary.exists() else {},
    }


def snapshot(repo: Path, runs_dir: Path) -> dict[str, Any]:
    """Everything the page shows, except the curves of single runs."""
    research = (repo / "docs" / "MODEL_DESIGN.md").read_text()
    questions = (repo / "docs" / "OPEN_QUESTIONS.md").read_text()
    return {
        "versions": _versions(repo),
        "experiments": _experiments(repo),
        "runs": [_run(*found) for found in run_folders(repo, runs_dir).values()],
        "models": [
            {name: manifest[name] for name in ("id", "model", "step", "registered")}
            for manifest in model_store.manifests(repo)
        ],
        "research": render(section(research, "3."), "docs"),
        "opponents": play.opponents(repo),
        "datasets": datasets.catalogue(repo)
        | {"notes": render(section(questions, "Q-003", 3), "docs")},
    }


def thin(points: list[list[float]], most: int = _CURVE_POINTS) -> list[list[float]]:
    """About ``most`` points: the first, the last, and the lowest and highest of every stretch.

    Plain skipping would hide a spike of the loss, which is what one looks for.
    """
    if len(points) <= most:
        return points
    size = math.ceil(len(points) / (most // 2))
    kept = [points[0]]
    for at in range(1, len(points) - 1, size):
        stretch = points[at : min(at + size, len(points) - 1)]
        ends = {id(p): p for p in (min(stretch, key=_value), max(stretch, key=_value))}
        kept += sorted(ends.values(), key=lambda point: point[0])
    return [*kept, points[-1]]


def _value(point: list[float]) -> float:
    return point[1]


def curves(folder: Path) -> dict[str, dict[str, Any]]:
    """The metrics of a run as ``[step, value]`` lists, with the samples that were no number."""
    found: dict[str, dict[str, Any]] = {}
    for sample in monitor.read_metrics(folder):
        entry = found.setdefault(sample["name"], {"points": [], "not_finite": 0})
        if math.isfinite(sample["value"]):
            entry["points"].append([sample["step"], sample["value"]])
        else:
            entry["not_finite"] += 1
    return {name: entry | {"points": thin(entry["points"])} for name, entry in found.items()}


def match_games(folder: Path) -> list[dict[str, Any]]:
    """The games of a match: who had which colour, from which opening, and the result."""
    lot = GamesLot(folder / "games")
    columns = lot.game_columns
    return [
        {
            "red": int(columns["red"][i]),
            "black": int(columns["black"][i]),
            "opening": int(columns["opening"][i]),
            "outcome": int(game["outcome"]),
            "plies": int(game["plies"]),
            "ending": play.describe(int(game["outcome"]), int(game["reason"])),
        }
        for i, game in enumerate(lot.games)
    ]


def match_game(folder: Path, index: int) -> dict[str, Any]:
    """One game of a match, with the board after every ply."""
    lot = GamesLot(folder / "games")
    found = datasets.replay(lot, index)
    return found | {"opening_plies": int(lot.game_columns["opening_plies"][index])}


def position(ref: str, moves: Iterable[int], repo: Path) -> dict[str, Any]:
    """The board after ``moves``, and the same position as the version ``ref`` reads it."""
    from thunderbolt import models  # brings in PyTorch, which the other pages do without

    board, played = Position(), list(moves)
    for move in played:
        board.push(move)
    squares, turn = models.arrays(board)
    over = board.outcome()[0] != 0
    legal = [] if over else board.legal_moves()
    seen = models.mover_moves(np.array(legal, np.uint16), np.full(len(legal), board.turn))
    return {
        "board": squares[0].tolist(),
        "tokens": models.load(ref, repo).encode(squares, turn)[0].tolist(),
        "turn": board.turn,
        "over": over,
        "legal": legal,
        "legal_seen": seen.tolist(),
        "played": [move_to_text(move) for move in played],
    }


def turn_at(table: play.Table, query: dict[str, str]) -> dict[str, Any]:
    """The game after ``moves``, with the machine's reply if it is its turn."""
    board = Position()
    moves = [int(move) for move in query.get("moves", "").split(",") if move]
    for move in moves:
        board.push(move)
    reply = None
    if play.ending(board) is None and board.turn != int(query["human"]):
        move, reply = table.reply(
            query["opponent"], query["level"], int(query["nodes"]), board, moves
        )
        board.push(move)
        moves.append(move)
    ending = play.ending(board)
    return {
        "board": [board.piece_at(square) for square in range(90)],
        "turn": board.turn,
        "check": board.in_check(),
        "ending": ending,
        "legal": [] if ending else board.legal_moves(),
        "moves": moves,
        "played": [move_to_text(move) for move in moves],
        "reply": reply,
    }


_counting = threading.Lock()


def cost(ref: str, changes: dict[str, int], repo: Path) -> dict[str, Any]:
    """What a version would cost with other hyperparameters, counted on the real network."""
    from thunderbolt import compute, models

    for name, value in changes.items():
        if name not in _MOST or not 1 <= value <= _MOST[name]:
            raise ValueError(f"{name}={value}: give {_MOST} at most, and at least 1")
    with _counting:
        return compute.version_card(models.load(ref, repo), **changes)


def _document(repo: Path, relative: str) -> str:
    path = (repo / relative).resolve()
    if path.is_dir():
        path = path / "README.md"
    inside = path.is_relative_to(repo.resolve())
    hidden = inside and any(p.startswith(".") for p in path.relative_to(repo.resolve()).parts)
    if not inside or hidden or path.suffix not in _READABLE or not path.is_file():
        raise FileNotFoundError(relative)
    name = path.relative_to(repo.resolve())
    text = path.read_text()
    if path.suffix == ".md":
        body = render(text, name.parent.as_posix())
    else:
        body = f"<pre>{html.escape(text)}</pre>"
    return (
        '<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="/style.css">'
        '<link rel="icon" type="image/svg+xml" href="/favicon.svg">'
        f"<title>{html.escape(str(name))}</title>"
        f'<main class="prose doc"><p><a href="/">← Dashboard</a> · {html.escape(str(name))}</p>'
        f"{body}</main>"
    )


class _Handler(BaseHTTPRequestHandler):
    def __init__(
        self, repo: Path, runs_dir: Path, table: play.Table, sampler: machine.Sampler, *args: Any
    ) -> None:
        self._repo, self._runs, self._table, self._sampler = repo, runs_dir, table, sampler
        super().__init__(*args)

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        query = {name: values[-1] for name, values in parse_qs(url.query).items()}
        try:
            kind, body = self._answer(unquote(url.path), query)
        except (KeyError, FileNotFoundError) as error:
            self._send(HTTPStatus.NOT_FOUND, "text/plain", f"not found: {error}")
        except ValueError as error:
            self._send(HTTPStatus.BAD_REQUEST, "text/plain", str(error))
        except RuntimeError as error:  # an opponent that failed
            self._send(HTTPStatus.SERVICE_UNAVAILABLE, "text/plain", str(error))
        else:
            self._send(HTTPStatus.OK, kind, body)

    def _answer(self, path: str, query: dict[str, str]) -> tuple[str, str]:
        if path in _PAGE:
            name, kind = _PAGE[path]
            return kind, (_HERE / name).read_text()
        if path.startswith("/doc/"):
            return "text/html", _document(self._repo, path.removeprefix("/doc/"))
        if path == "/api/snapshot":
            found: Any = snapshot(self._repo, self._runs)
        elif path == "/api/machine":
            found = self._sampler.since(float(query.get("since", 0)))
        elif path == "/api/curves":
            found = curves(run_folders(self._repo, self._runs)[query["run"]][1])
        elif path in ("/api/match", "/api/game"):
            folder = run_folders(self._repo, self._runs)[query["run"]][1]
            if path == "/api/match":
                found = match_games(folder)
            else:
                found = match_game(folder, int(query["game"]))
        elif path == "/api/lot":
            found = datasets.figures(datasets.lot_folder(self._repo, query["id"]))
        elif path == "/api/lot_game":
            folder = datasets.lot_folder(self._repo, query["id"])
            found = datasets.game(folder, int(query["game"]))
        elif path == "/api/position":
            moves = (int(move) for move in query.get("moves", "").split(",") if move)
            found = position(query["ref"], moves, self._repo)
        elif path == "/api/play":
            found = turn_at(self._table, query)
        elif path == "/api/cost":
            ref = query.pop("ref")
            found = cost(ref, {name: int(value) for name, value in query.items()}, self._repo)
        else:
            raise KeyError(path)
        # dates in YAML come back as date objects
        return "application/json", json.dumps(_finite(found), default=str, allow_nan=False)

    def _send(self, status: HTTPStatus, kind: str, body: str) -> None:
        data = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: Any) -> None:
        pass


class _Server(ThreadingHTTPServer):
    table: play.Table
    sampler: machine.Sampler

    def server_close(self) -> None:
        super().server_close()
        self.table.close()
        self.sampler.close()


def serve(
    host: str, port: int, *, repo: Path = REPO, runs_dir: Path | None = None
) -> ThreadingHTTPServer:
    """A server bound and ready; the caller runs ``serve_forever``."""
    table = play.Table(repo)
    sampler = machine.Sampler()
    handler = partial(_Handler, repo, runs_dir or repo / "runs", table, sampler)
    server = _Server((host, port), handler)
    server.table, server.sampler = table, sampler
    return server
