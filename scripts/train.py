"""Train one model of an experiment, as its config says.

    uv run python scripts/train.py experiments/EXP-001-baseline-pair/config.yaml plain --seed 1

Writes a run record with the whole history, checkpoints and ``final.pt``.
``--rate`` and ``--steps`` make a tuning or trial run: another peak learning
rate, or the same schedule compressed to fewer steps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import yaml

from thunderbolt import compute, model_store, models, monitor, train
from thunderbolt.data.recipes import Recipe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("arm")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rate", type=float, help="peak learning rate in place of the arm's")
    parser.add_argument("--steps", type=int, help="compress the schedule to this many steps")
    parser.add_argument("--runs", type=Path, default=monitor.REPO / "runs")
    parser.add_argument("--exploratory", action="store_true", help="allow uncommitted code")
    args = parser.parse_args()

    spec = yaml.safe_load(args.config.read_text())
    arm, schedule, scoring = spec["arms"][args.arm], dict(spec["training"]), spec["scoring"]
    rate = args.rate or arm["learning_rate"]
    if rate is None:
        parser.error(f"the config gives {args.arm} no learning rate yet")
    steps = args.steps or schedule["steps"]
    schedule["warmup"] = round(schedule["warmup"] * steps / schedule["steps"])
    config = train.Config(**schedule | {"steps": steps, "learning_rate": rate})
    execution = train.Execution(**spec["execution"])

    version, recipe = models.load(spec["model"]), Recipe(arm["recipe"].partition("@")[0])
    if recipe.ref != arm["recipe"]:
        raise ValueError(f"the config names {arm['recipe']}, on disk is {recipe.ref}")
    held, games = {}, {}
    for name, split in (("validation", "validation"), ("subset", "train")):
        # the same positions, as stored, for every run of the experiment
        size, count = execution.micro_batch or config.batch_size, scoring["positions"]
        reader = recipe.batches(split, size, scoring["seed"], augmented=False)
        raw = list(islice(reader, -(-count // size)))
        raw[-1] = {key: v[: count - size * (len(raw) - 1)] for key, v in raw[-1].items()}
        held[name] = [train.prepare(version, batch) for batch in raw]
        games[name] = np.concatenate([batch["game"] for batch in raw])

    resolved = {
        "arm": args.arm,
        "training": vars(config),
        "execution": vars(execution),
        "scoring": scoring,
        "purpose": "training" if args.steps is None and args.rate is None else "tuning",
    }
    code = model_store.version(spec["model"])["code_hash"]
    settings = json.dumps(vars(config), sort_keys=True).encode()
    factors = dict.fromkeys(monitor.FACTORS) | {
        "model_config": f"{spec['model']}@{code[:12]}",
        "training_config": hashlib.sha256(settings).hexdigest()[:12],
        "data_recipe": recipe.ref,
        "seeds": [args.seed],
        "precision_and_device": f"float32, {execution.device}",
    }
    with monitor.start_run(
        args.runs,
        "train",
        config=resolved,
        factors=factors,
        experiment=spec["experiment"],
        exploratory=args.exploratory,
    ) as record:
        print(record.run_id, flush=True)
        batches = recipe.batches("train", config.batch_size, args.seed)
        training = train.Training(version, batches, config, execution, args.seed)
        scores = train.fit(
            training,
            record,
            held,
            report_every=scoring["report_every"],
            score_every=scoring["every"],
            snapshots=[steps // part for part in scoring["snapshots"]],
        )
        for name, measures in scores.items():
            for measure, values in measures.items():
                n, mean, *interval = train.mean_by_game(values, games[name])
                record.summarize(f"train/{name}_{measure}", mean, n=n, interval=tuple(interval))
                print(f"{name}_{measure}: {mean:.4f} [{interval[0]:.4f}, {interval[1]:.4f}]")
        flops = 3 * compute.version_card(version)["flops_per_evaluation"]
        total = float(flops * steps * config.batch_size)
        record.summarize("budget/training_flops", total, n=1, interval=None)
        if execution.device == "mps":
            memory = torch.mps.driver_allocated_memory() / 1e9
            record.summarize("sys/gpu_memory_gb", memory, n=1, interval=None)


if __name__ == "__main__":
    main()
