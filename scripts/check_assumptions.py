"""Check an assumption of docs/ASSUMPTIONS.md that can be measured on this machine.

    uv run python scripts/check_assumptions.py A-012 [--exploratory]

Prints the measurement and writes a run record; the verdict is written into
the document by whoever reads it, against the criterion committed there.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyffish
import torch

from thunderbolt import compute, models, monitor
from thunderbolt.data import augment
from thunderbolt.data.recipes import Recipe
from thunderbolt.policy_player import PolicyPlayer
from thunderbolt.rules import START_FEN, Position

CONTROL = "board-transformer/1.0.0"
RECIPE = "REC-001"


def interval(statistic, n: int, resamples: int = 2000) -> tuple[int, float, float, float]:
    """``n``, the statistic over all ``n`` units, and its 95% bootstrap interval."""
    rng = np.random.default_rng(0)
    draws = [statistic(rng.integers(n, size=n)) for _ in range(resamples)]
    return (n, float(statistic(np.arange(n))), *map(float, np.quantile(draws, [0.025, 0.975])))


def share_by_game(hit: np.ndarray, game: np.ndarray) -> tuple[int, float, float, float]:
    """Share of positions that hit; whole games are resampled, their positions being related."""
    _, unit = np.unique(game, return_inverse=True)
    hits, sizes = np.bincount(unit, hit), np.bincount(unit)
    return interval(lambda i: hits[i].sum() / sizes[i].sum(), len(sizes))


def _expand(fens: list[tuple[str, int]]) -> Counter:
    children = Counter()
    for fen, ways in fens:
        for move in pyffish.legal_moves("xiangqi", fen, []):
            board, turn = pyffish.get_fen("xiangqi", fen, [move]).split()[:2]
            children[f"{board} {turn} - - 0 1"] += ways
    return children


def _leaves(fens: list[tuple[str, int]]) -> int:
    return sum(ways * len(pyffish.legal_moves("xiangqi", fen, [])) for fen, ways in fens)


def perft_5() -> dict:
    """Reference perft; positions reached several ways are expanded once and counted by ways."""
    level, counts = Counter({START_FEN: 1}), {}
    with Pool(8) as pool:
        for depth in range(1, 6):
            items = list(level.items())
            chunks = [items[i::256] for i in range(256)]
            counts[depth] = sum(pool.imap_unordered(_leaves, chunks))
            if depth < 5:
                level = Counter()
                for part in pool.imap_unordered(_expand, chunks):
                    level.update(part)
    ours = {depth: Position().perft(depth) for depth in counts}
    print("reference", counts, "\nours     ", ours)
    return {"rules/perft_5_reference": (1, counts[5]), "rules/perft_5_ours": (1, ours[5])}


def _keys(boards: np.ndarray) -> np.ndarray:
    table = np.random.default_rng(0).integers(2**64, size=(90, 16), dtype=np.uint64)
    keys = np.zeros(len(boards), np.uint64)
    for square in range(90):
        keys += table[square][boards[:, square]]
    return keys


def overlap() -> dict:
    """Shares of positions met twice: across the split, and as mirror images inside training."""
    recipe = Recipe(RECIPE)
    (lot,) = recipe._lots
    game, ply = lot.locate(np.arange(len(lot.moves)))
    keys, images = np.empty(len(game), np.uint64), np.empty(len(game), np.uint64)
    for start in range(0, len(game), 500_000):
        part = slice(start, start + 500_000)
        boards, turn, _ = lot.boards(game[part], ply[part])
        view = models.mover_view(boards, turn)
        keys[part] = _keys(view)
        images[part] = _keys(augment.boards(augment.MIRROR_LR, view, turn)[0])
    train, validation = recipe._train[0], recipe._validation[0]
    known = np.unique(keys[train])
    skewed = train[keys[train] != images[train]]
    return {
        "data/validation_in_training": share_by_game(
            np.isin(keys[validation], known), game[validation]
        ),
        "data/mirror_in_training": share_by_game(np.isin(images[skewed], known), game[skewed]),
    }


def candidates() -> dict:
    """Share of positions whose two best candidate scores are within 20 centipawns."""
    (lot,) = Recipe(RECIPE)._lots
    scores = np.array(lot.ply_columns["cand_value"]).astype(np.int32)
    scores = np.sort(np.where(scores == -32768, -(10**6), scores), axis=1)[:, ::-1]
    usable = np.flatnonzero((np.abs(scores[:, :2]) < 30_000).all(axis=1))
    game, _ = lot.locate(usable)
    gap = scores[usable, 0] - scores[usable, 1]
    print(
        len(usable), "of", len(scores), "usable; gap quartiles", np.quantile(gap, (0.25, 0.5, 0.75))
    )
    return {"data/two_best_within_20cp": share_by_game(gap <= 20, game)}


def training_rate(blocks: int = 20, steps: int = 10, batch: int = 1024) -> dict:
    """Samples per second of the EXP-001 training step, loader included.

    The policy loss runs over all moves, not the legal ones: no batched
    legal mask exists yet, and its cost is missing here.
    """
    version = models.load(CONTROL)
    network = version.build(0).to("mps")
    optimizer = torch.optim.AdamW(network.parameters(), lr=1e-3, weight_decay=0.01)
    batches = Recipe(RECIPE).batches("train", batch, 0)

    def step() -> None:
        b = next(batches)
        move = torch.from_numpy(models.mover_moves(b["move"], b["turn"]).astype(np.int64)).to("mps")
        result = models.mover_result(b["outcome"], b["turn"]).astype(np.int64)
        policy, value = network(version.encode(b["board"], b["turn"]).to("mps"))
        loss = torch.nn.functional.cross_entropy(policy.flatten(1), move)
        loss = loss + torch.nn.functional.cross_entropy(value, torch.from_numpy(result).to("mps"))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimizer.step()

    rates = []
    for block in range(blocks + 2):
        started = time.perf_counter()
        for _ in range(steps):
            step()
        torch.mps.synchronize()
        if block >= 2:  # the first two warm up
            rates.append(steps * batch / (time.perf_counter() - started))
    print("samples/s per block", np.round(rates))
    rate = interval(lambda i: np.median(np.array(rates)[i]), blocks)
    flops = 3 * compute.version_card(version)["flops_per_evaluation"]
    return {
        "train/samples_per_second": rate,
        "train/effective_tflop_per_second": (rate[0], *(r * flops / 1e12 for r in rate[1:])),
    }


def ceilings(repeats: int = 30, size: int = 4096, floats: int = 250_000_000) -> dict:
    """What the laptop can reach: matrix products for compute, a large sum for memory."""

    def typical(work, device: str, amount: float) -> tuple[int, float, float, float]:
        rates = []
        for repeat in range(repeats + 3):
            started = time.perf_counter()
            work()
            if device == "mps":
                torch.mps.synchronize()
            if repeat >= 3:
                rates.append(amount / (time.perf_counter() - started))
        return interval(lambda i: np.median(np.array(rates)[i]), repeats)

    found = {}
    for device in ("mps", "cpu"):
        a, b = torch.rand(2, size, size, device=device)
        c = torch.empty_like(a)
        name = {"mps": "gpu", "cpu": "cpu"}[device]
        product = partial(torch.matmul, a, b, out=c)
        found[f"sys/{name}_tflop_per_second"] = typical(product, device, 2 * size**3 / 1e12)
    a, b, c = (torch.ones(floats, device="mps") for _ in range(3))
    total = partial(torch.add, a, b, out=c)
    found["sys/gpu_memory_gb_per_second"] = typical(total, "mps", 3 * 4 * floats / 1e9)
    return found


def rules_share(games: int = 20) -> dict:
    """The rules engine's part of a move of the control's policy player, on the CPU."""
    version = models.load(CONTROL)
    player = PolicyPlayer(version, version.build(0))
    rng, times = np.random.default_rng(0), []
    clock = time.perf_counter
    for _ in range(games):
        position = Position()
        for _ in range(100):
            t0 = clock()
            player.move(position, [])  # holds one legal_moves of its own
            t1 = clock()
            legal = position.legal_moves()
            t2 = clock()
            move = legal[rng.integers(len(legal))]  # an untrained player's own games are short
            t3 = clock()
            position.push(move)
            over = position.outcome()[0]
            t4 = clock()
            times.append((t2 - t1 + t4 - t3, t1 - t0 + t4 - t3))
            if over:
                break
    rules, whole = np.array(times[50:]).T
    return {
        "rules/share_of_move": interval(lambda i: rules[i].sum() / whole[i].sum(), len(rules)),
        "infer/ms_per_move": interval(lambda i: 1e3 * np.median(whole[i]), len(rules)),
    }


CHECKS = {
    "A-002": training_rate,
    "A-003": training_rate,
    "A-007": rules_share,
    "A-012": perft_5,
    "A-018": overlap,
    "A-019": overlap,
    "A-023": candidates,
    "A-031": ceilings,
    "A-032": ceilings,
    "A-033": ceilings,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("assumption", choices=sorted(CHECKS))
    parser.add_argument("--runs", type=Path, default=monitor.REPO / "runs")
    parser.add_argument("--exploratory", action="store_true", help="allow uncommitted code")
    args = parser.parse_args()
    factors = dict.fromkeys(monitor.FACTORS) | {"model_config": CONTROL, "data_recipe": RECIPE}
    with monitor.start_run(
        args.runs,
        "benchmark",
        config={"check": args.assumption},
        factors=factors,
        exploratory=args.exploratory,
    ) as run:
        for name, (n, value, *bounds) in CHECKS[args.assumption]().items():
            run.summarize(name, value, n=n, interval=tuple(bounds) or None)
            print(f"{name}: {value:.9g} {[float(f'{b:.6g}') for b in bounds]} n={n}")
        print(run.run_id)


if __name__ == "__main__":
    main()
