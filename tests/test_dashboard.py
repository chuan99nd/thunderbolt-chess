"""The dashboard: what it reads, and what it refuses to serve."""

import json
import math
import plistlib
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from thunderbolt import arena, dashboard, monitor
from thunderbolt.dashboard import datasets, machine
from thunderbolt.data.generate import NO_MOVE, NO_VALUE
from thunderbolt.data.lots import ADJUDICATED, GamesWriter
from thunderbolt.rules import Outcome, Position


@pytest.fixture
def runs(repo: Path, tmp_path: Path) -> Path:
    """One finished local run whose loss once was not a number."""
    folder = tmp_path / "runs"
    factors = dict.fromkeys(monitor.FACTORS)
    with monitor.start_run(folder, "train", config={}, factors=factors, repo=repo) as run:
        for step, loss in enumerate([3.0, math.nan, 2.0]):
            run.log("train/loss", loss, step)
        run.summarize("train/loss", math.inf, n=1, interval=None)
    return folder


@pytest.fixture
def url(runs: Path) -> Iterator[str]:
    server = dashboard.serve("127.0.0.1", 0, runs_dir=runs)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=20) as answer:
        return answer.read()


def status(url: str) -> int:
    with pytest.raises(urllib.error.HTTPError) as error:
        get(url)
    return error.value.code


def test_the_page_finds_every_part_of_the_documents_it_shows(url: str) -> None:
    # the headings it looks for live in documents people edit
    data = json.loads(get(f"{url}/api/snapshot"))
    parts = [data["research"], data["datasets"]["notes"]]
    parts += [s for x in data["versions"] + data["experiments"] for s in x["sections"].values()]
    assert all(parts) and data["versions"] and data["experiments"]
    assert data["experiments"][0]["checks"]["all"] > 0
    for asset in ("/", "/app.js", "/style.css", "/doc/docs/STATE.md", "/doc/models"):
        assert get(url + asset)
    for icon in ("/icon.svg", "/favicon.svg"):
        assert get(url + icon).startswith(b"<svg")


def test_a_run_is_shown_with_its_bad_samples_counted(url: str, runs: Path) -> None:
    (run,) = [r for r in json.loads(get(f"{url}/api/snapshot"))["runs"] if r["source"] == "local"]
    assert run["summary"]["train/loss"]["value"] is None  # infinity is not JSON
    found = json.loads(get(f"{url}/api/curves?run={run['run_id']}"))
    assert found == {"train/loss": {"points": [[0, 3.0], [2, 2.0]], "not_finite": 1}}


def test_a_published_run_replaces_its_local_copy(runs: Path, tmp_path: Path) -> None:
    (local,) = runs.iterdir()
    published = tmp_path / "experiments" / "EXP-001-x" / "results" / local.name
    published.mkdir(parents=True)
    (published / "run.json").write_text("{}")
    assert dashboard.run_folders(tmp_path, runs) == {local.name: ("published", published)}


def test_only_readable_files_of_the_repository_are_served(url: str) -> None:
    for path in ("/doc/../../etc/passwd", "/doc/%2e%2e/%2e%2e/etc/hosts", "/doc/.git/config"):
        assert status(url + path) == 404
    assert status(f"{url}/doc/uv.lock") == 404
    assert status(f"{url}/api/curves?run=../../secret") == 404
    assert status(f"{url}/api/lot?id=../../secret") == 404
    assert status(f"{url}/api/cost?ref=board-transformer/1.0.0&layers=9999") == 400
    assert status(f"{url}/api/position?ref=board-transformer/1.0.0&moves=0") == 400


def test_the_position_shows_the_game_and_the_movers_view(url: str) -> None:
    move = 25 * 90 + 22  # h2e2
    found = json.loads(get(f"{url}/api/position?ref=board-transformer/1.0.0&moves={move}"))
    assert (found["turn"], found["played"]) == (1, ["h2e2"])
    assert found["board"][22] == 6 and found["tokens"][89 - 22] == 6 + 7
    assert all(1 <= found["tokens"][m // 90] <= 7 for m in found["legal_seen"])


def test_thinning_keeps_a_single_spike_and_the_order() -> None:
    points = [[step, 1.0] for step in range(100_000)]
    points[54_321][1] = 99.0
    kept = dashboard.thin(points)
    assert len(kept) <= 802 and [54_321, 99.0] in kept
    assert (kept[0], kept[-1]) == (points[0], points[-1])
    assert kept == sorted(kept)


def test_links_between_documents_stay_inside_the_dashboard() -> None:
    page = dashboard.render("[a](../docs/STATE.md#now) [b](https://x.org)", "experiments")
    assert 'href="/doc/docs/STATE.md#now"' in page and 'href="https://x.org"' in page


def play(url: str, **query: object) -> dict:
    asked = {"opponent": "random", "level": "hard", "nodes": 1, "human": 0, "moves": ""} | query
    return json.loads(get(f"{url}/api/play?{urllib.parse.urlencode(asked)}"))


def test_a_person_gets_an_answer_only_when_it_is_the_machines_turn(url: str) -> None:
    opening = play(url)
    assert opening["moves"] == [] and opening["reply"] is None and len(opening["legal"]) == 44
    answered = play(url, moves=25 * 90 + 22)
    assert len(answered["moves"]) == 2 and answered["turn"] == 0 and answered["reply"]
    assert len(play(url, human=1)["moves"]) == 1  # the machine has Red and begins


def test_the_untrained_control_can_be_played_and_says_what_it_is(url: str) -> None:
    offered = {o["id"]: o for o in json.loads(get(f"{url}/api/snapshot"))["opponents"]}
    control = "untrained:board-transformer/1.0.0"
    assert "NOT TRAINED" in offered[control]["name"]
    assert play(url, opponent=control, human=1)["reply"]["evaluations"] == 1


def test_a_finished_game_gets_no_reply(url: str) -> None:
    rng, position, line = random.Random(0), Position(), []
    while position.outcome()[0] == Outcome.ONGOING:
        line.append(rng.choice(position.legal_moves()))
        position.push(line[-1])
    found = play(url, moves=",".join(map(str, line)), human=1 - len(line) % 2)
    assert found["ending"] and found["reply"] is None and found["legal"] == []


def test_settings_out_of_range_are_refused(url: str) -> None:
    query = "/api/play?moves=&human=1&level={}&nodes={}&opponent={}"
    for level, nodes, opponent in (
        ("hard", 10**9, "random"),
        ("brutal", 1, "random"),
        ("hard", 1, "/bin/sh"),
    ):
        assert status(url + query.format(level, nodes, opponent)) == 400


def test_a_match_is_kept_with_its_games_and_can_be_replayed(repo: Path, tmp_path: Path) -> None:
    experiment = repo / "experiments" / "EXP-001-toy"
    experiment.mkdir(parents=True)
    config = {
        "players": [{"kind": "random", "seed": 1}, {"kind": "random", "seed": 2}],
        "openings": {"count": 2, "plies": 4, "seed": 3},
        "max_plies": 20,
        "experiment": "EXP-001",
    }
    run, games = arena.run_match(config, tmp_path / "runs", exploratory=True, repo=repo)
    folder = monitor.publish(run.directory, repo)
    assert dashboard.run_folders(repo, tmp_path / "runs")[run.run_id] == ("published", folder)

    listed = dashboard.match_games(folder)
    assert [(g["red"], g["black"], g["plies"]) for g in listed] == [
        (g.red, g.black, len(g.moves)) for g in games
    ]
    assert listed[0]["ending"] == "Draw: adjudicated"
    replay = dashboard.match_game(folder, 1)
    assert len(replay["boards"]) == 21 and replay["opening_plies"] == 4
    board = Position()
    for move in games[1].moves:
        board.push(move)
    assert replay["boards"][-1] == [board.piece_at(square) for square in range(90)]
    with pytest.raises(KeyError):
        dashboard.match_game(folder, 4)


def test_every_registered_dataset_is_offered(url: str) -> None:
    found = json.loads(get(f"{url}/api/snapshot"))["datasets"]
    assert found["lots"] and found["recipes"]
    for lot in found["lots"]:
        assert lot["format"]["games"] == lot["counts"]["games"]


def test_the_figures_of_a_dataset_match_a_count_by_hand(tmp_path: Path) -> None:
    pawns = [27 * 90 + 36, 54 * 90 + 45, 36 * 90 + 45]  # a3a4, a6a5, a4xa5: 31 pieces left
    none = (NO_MOVE, NO_VALUE)
    with GamesWriter(tmp_path / "lot", {"cand_move": "(2,)<u2", "cand_value": "(2,)<i2"}) as lot:
        for outcome, scores in ((Outcome.RED_WINS, (-150, 2000)), (Outcome.DRAW, (0, 100))):
            rows = [[none, none], [(pawns[1], scores[0]), none], [(pawns[2], scores[1]), (1, 0)]]
            ply = {
                "cand_move": [[move for move, _ in row] for row in rows],
                "cand_value": [[value for _, value in row] for row in rows],
            }
            lot.add(pawns, outcome, ADJUDICATED, ply=ply)

    found = datasets.figures(tmp_path / "lot")
    assert found["labelled"] == 4 and found["level"] == 2
    bands = np.array(found["score_bands"])
    # Black to move at -150 lost, Red at 2000 won; the draw was 0 and 100
    assert bands[9].tolist() == [0, 0, 1] and bands[21].tolist() == [1, 0, 0]
    assert bands[11].tolist() == [0, 1, 0] and bands[12].tolist() == [0, 1, 0]
    assert bands.sum() == 4
    assert found["lines"] == [0, 2, 2]
    assert (found["openings"], found["opened"]) == (1, 2)  # both games open alike
    assert found["pieces"][32] == 6 and found["lengths"] == [2]
    assert {e["text"]: e["games"] for e in found["endings"]} == {
        "Red wins: adjudicated": 1,
        "Draw: adjudicated": 1,
    }

    game = datasets.game(tmp_path / "lot", 0)
    assert game["opening_plies"] == 1 and game["lines"][0] == []
    assert game["lines"][1] == [{"move": "a6a5", "score": -150}]
    assert sum(code > 0 for code in game["boards"][3]) == 31
    with pytest.raises(KeyError):
        datasets.game(tmp_path / "lot", 2)


def test_machine_use_is_read_and_what_cannot_be_read_is_not_zero() -> None:
    assert machine.gpu_busy('"Device Utilization %"=97,"Tiler Utilization %"=3') == 97
    pages = {"Anonymous pages": 50, "Pages purgeable": 5, "Pages wired down": 20}
    pages |= {"Pages occupied by compressor": 10, "File-backed pages": 99}
    vm_stat = "Statistics: (page size of 16384 bytes)\n"
    vm_stat += "".join(f"{name}:    {count}.\n" for name, count in pages.items())
    assert machine.memory_used(vm_stat) == 75 * 16384
    assert machine.gpu_busy("") is None and machine.memory_used("") is None

    cores = [{"logical-cpu-id": 1, "cluster-type": b"P\0"}]
    cores += [{"logical-cpu-id": 0, "cluster-type": b"E\0"}]
    assert machine.core_kinds(plistlib.dumps([{"IORegistryEntryChildren": cores}])) == ["E", "P"]
    assert machine.core_kinds(b"") == []


def test_the_machine_is_sampled_while_the_server_runs(url: str) -> None:
    deadline = time.monotonic() + 15
    while not (samples := json.loads(get(f"{url}/api/machine"))["samples"]):
        assert time.monotonic() < deadline, "no sample was taken"
        time.sleep(0.1)
    assert set(samples[0]) == {"time", "cpu", "cores", "gpu", "memory", "swap"}
    later = json.loads(get(f"{url}/api/machine?since={samples[0]['time']}"))["samples"]
    assert samples[0] not in later
