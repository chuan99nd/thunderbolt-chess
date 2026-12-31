"""Train one model of an experiment, or all that are missing, as its config says.

    uv run python scripts/train.py experiments/EXP-001-baseline-pair/config.yaml plain --seed 1
    uv run python scripts/train.py experiments/EXP-001-baseline-pair/config.yaml --all

Writes a run record with the whole history, checkpoints and ``final.pt``.
It may be stopped at any time, the machine switched off included: the same
command goes on from the last save, at most ``scoring.every`` steps back, and
passes over what is completed. The code must still be the same commit.
``--rate`` and ``--steps`` make a tuning or trial run: another peak learning
rate, or the same schedule compressed to fewer steps.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from thunderbolt import compute, model_store, models, monitor, train
from thunderbolt.data.recipes import Recipe


def earlier(runs: Path, config: dict[str, Any], factors: dict[str, Any]) -> list[dict[str, Any]]:
    """The records of the same training by the same code, oldest first."""
    wanted = json.loads(json.dumps([config, {"code": monitor.head(), **factors}]))
    records = [json.loads(path.read_text()) for path in sorted(runs.glob("*-train-*/run.json"))]
    return [r for r in records if [r["config"], r["factors"]] == wanted and not r["exploratory"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("arm", nargs="?")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--all", action="store_true", help="every arm with every seed, in turn")
    parser.add_argument("--rate", type=float, help="peak learning rate in place of the arm's")
    parser.add_argument("--steps", type=int, help="compress the schedule to this many steps")
    parser.add_argument("--runs", type=Path, default=monitor.REPO / "runs")
    parser.add_argument("--exploratory", action="store_true", help="allow uncommitted code")
    args = parser.parse_args()

    if args.all == (args.arm is not None) or args.all != (args.seed is None):
        parser.error("give an arm and a --seed, or --all")
    spec = yaml.safe_load(args.config.read_text())
    todo = [(args.arm, args.seed)]
    if args.all:
        todo = [(arm, seed) for seed in spec["seeds"] for arm in spec["arms"]]
    args.runs.mkdir(parents=True, exist_ok=True)
    with (args.runs / "train.lock").open("w") as lock:  # let go when this process ends, however
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("a training is already running here") from None
        for arm, seed in todo:
            train_one(spec, arm, seed, args)


def resolve(
    spec: dict[str, Any], name: str, rate: float | None = None, steps: int | None = None
) -> tuple[str, train.Config, train.Execution]:
    """The model version of an arm, what its training computes, and how.

    An arm may give its own ``model``, and entries of ``training`` and
    ``execution`` that stand in place of the experiment's. ``rate`` and
    ``steps`` replace the result's; the warmup keeps its share of the steps.
    """
    arm = spec["arms"][name]
    schedule = spec["training"] | arm.get("training", {})
    rate = rate or arm["learning_rate"]
    if rate is None:
        raise SystemExit(f"the config gives {name} no learning rate yet")
    steps = steps or schedule["steps"]
    schedule["warmup"] = round(schedule["warmup"] * steps / schedule["steps"])
    config = train.Config(**schedule | {"steps": steps, "learning_rate": rate})
    execution = train.Execution(**spec["execution"] | arm.get("execution", {}))
    return arm.get("model") or spec["model"], config, execution


def train_one(spec: dict[str, Any], name: str, seed: int, args: argparse.Namespace) -> None:
    arm, scoring = spec["arms"][name], spec["scoring"]
    model, config, execution = resolve(spec, name, args.rate, args.steps)
    replies = config.reply_weight != 0

    version, recipe = models.load(model), Recipe(arm["recipe"].partition("@")[0])
    if recipe.ref != arm["recipe"]:
        raise ValueError(f"the config names {arm['recipe']}, on disk is {recipe.ref}")
    resolved = {
        "arm": name,
        "training": config.record(),
        "execution": vars(execution),
        "scoring": scoring,
        "purpose": "training" if args.steps is None and args.rate is None else "tuning",
    }
    code = model_store.version(model)["code_hash"]
    settings = json.dumps(config.record(), sort_keys=True).encode()
    factors = dict.fromkeys(monitor.FACTORS) | {
        "model_config": f"{model}@{code[:12]}",
        "training_config": hashlib.sha256(settings).hexdigest()[:12],
        "data_recipe": recipe.ref,
        "seeds": [seed],
        "precision_and_device": f"float32, {execution.device}",
    }
    before = [] if args.exploratory else earlier(args.runs, resolved, factors)
    done = [record["run_id"] for record in before if record["status"] == "completed"]
    if done:
        print(f"{name}-s{seed}: completed before, {done[-1]}", flush=True)
        return
    saves = [args.runs / record["run_id"] / "last.pt" for record in before]
    save = next((path for path in reversed(saves) if path.exists()), None)

    held, games = {}, {}
    for which, split in (("validation", "validation"), ("subset", "train")):
        # the same positions, as stored, for every run of the experiment
        size, count = execution.micro_batch or config.batch_size, scoring["positions"]
        reader = recipe.batches(split, size, scoring["seed"], augmented=False, reply=replies)
        raw = list(islice(reader, -(-count // size)))
        raw[-1] = {key: v[: count - size * (len(raw) - 1)] for key, v in raw[-1].items()}
        held[which] = [train.prepare(version, batch) for batch in raw]
        games[which] = np.concatenate([batch["game"] for batch in raw])

    batches = recipe.batches("train", config.batch_size, seed, reply=replies)
    training = train.Training(version, batches, config, execution, seed)
    if save:
        training.restore(save)
        record = monitor.resume_run(
            save.parent, config=resolved, factors=factors, step=training.step_count
        )
    else:
        record = monitor.start_run(
            args.runs,
            "train",
            config=resolved,
            factors=factors,
            experiment=spec["experiment"],
            exploratory=args.exploratory,
        )
    with record:
        print(f"{name}-s{seed}: {record.run_id} from step {training.step_count}", flush=True)
        scores = train.fit(
            training,
            record,
            held,
            report_every=scoring["report_every"],
            score_every=scoring["every"],
            snapshots=[config.steps // part for part in scoring["snapshots"]],
        )
        for which, measures in scores.items():
            for measure, values in measures.items():
                n, mean, *interval = train.mean_by_game(values, games[which])
                record.summarize(f"train/{which}_{measure}", mean, n=n, interval=tuple(interval))
                print(f"{which}_{measure}: {mean:.4f} [{interval[0]:.4f}, {interval[1]:.4f}]")
        card = compute.version_card(version, auxiliary=replies)
        total = float(3 * card["flops_per_evaluation"] * config.steps * config.batch_size)
        record.summarize("budget/training_flops", total, n=1, interval=None)
        if execution.device == "mps":
            memory = torch.mps.driver_allocated_memory() / 1e9
            record.summarize("sys/gpu_memory_gb", memory, n=1, interval=None)


if __name__ == "__main__":
    main()
