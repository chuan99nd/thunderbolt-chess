"""Compare ways to execute the same training step (docs/OPTIMIZATION.md).

    uv run python scripts/bench_training.py plain micro_batch=256 micro_batch=256,prefetch=2

The first variant is the baseline. All take turns in short blocks, so that heat
and other load fall on each alike. Every variant is also checked against the
gradient in double precision on the CPU: faster and different is not faster.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from thunderbolt import compute, models, monitor, train
from thunderbolt.data.recipes import Recipe

CONTROL, RECIPE = "board-transformer/1.0.0", "REC-001"
CONFIG = train.Config(steps=24_000, batch_size=1024, learning_rate=1e-3, warmup=1000)
CEILING = 5.47  # TFLOP/s, A-031


def execution(text: str, device: str) -> train.Execution:
    pairs = [] if text == "plain" else [part.split("=") for part in text.split(",")]
    values = {name: value == "True" if name == "fused" else int(value) for name, value in pairs}
    return train.Execution(device=device, **values)


def swap_used() -> float:
    """Megabytes of swap in use (macOS)."""
    text = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(re.search(r"used = ([\d.]+)M", text)[1])


class Timed:
    """An iterator that adds up the time its reader spends waiting."""

    def __init__(self, source) -> None:
        self.source, self.waited = source, 0.0

    def __iter__(self) -> Timed:
        return self

    def __next__(self) -> train.Batch:
        started = time.perf_counter()
        item = next(self.source)
        self.waited += time.perf_counter() - started
        return item


def gradient(version, raw, run: train.Execution, dtype: torch.dtype) -> torch.Tensor:
    """The unclipped gradient of one whole batch, as ``Training.step`` adds it up."""
    network = version.build(0).to(run.device, dtype)
    batch, size = train.prepare(version, raw), len(raw["turn"])
    micro = run.micro_batch or size
    for start in range(0, size, micro):
        part = batch.part(start, start + micro, run.device)
        (sum(train.losses(network, part)) / size).backward()
    return torch.cat([p.grad.flatten().cpu().double() for p in network.parameters()])


def ratio(ours: np.ndarray, base: np.ndarray) -> tuple[float, float, float]:
    """The median ratio over blocks run side by side, and its 95% bootstrap interval."""
    pairs = ours / base
    draws = np.random.default_rng(0).integers(len(pairs), size=(4000, len(pairs)))
    low, high = np.quantile(np.median(pairs[draws], axis=1), [0.025, 0.975])
    return float(np.median(pairs)), float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("variants", nargs="+", help="plain, or settings of train.Execution")
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--steps", type=int, default=4, help="steps per block")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--runs", type=Path, default=monitor.REPO / "runs")
    parser.add_argument("--exploratory", action="store_true", help="allow uncommitted code")
    args = parser.parse_args()
    version, recipe = models.load(CONTROL), Recipe(RECIPE)
    factors = dict.fromkeys(monitor.FACTORS) | {"model_config": CONTROL, "data_recipe": RECIPE}
    runs = {name: execution(name, args.device) for name in args.variants}
    raw = next(recipe.batches("train", CONFIG.batch_size, 0))
    exact = gradient(version, raw, train.Execution(), torch.float64)

    def error(run: train.Execution) -> float:
        found = gradient(version, raw, run, torch.float32)
        return float((found - exact).norm() / exact.norm())

    with monitor.start_run(
        args.runs,
        "benchmark",
        config={"variants": args.variants, "blocks": args.blocks, "steps": args.steps},
        factors=factors,
        exploratory=args.exploratory,
    ) as record:
        errors, memory, trainings = {}, {}, {}
        swap = swap_used()
        for name, run in runs.items():
            errors[name] = error(run)
            torch.mps.empty_cache()
            training = train.Training(
                version, recipe.batches("train", CONFIG.batch_size, 0), CONFIG, run, seed=0
            )
            for _ in range(3):  # warm up, alone, so that the memory is this variant's
                training.step()
            torch.mps.synchronize()
            memory[name] = torch.mps.driver_allocated_memory() / 1e9
            training._batches = Timed(training._batches)
            trainings[name] = training
        rates, waits = {n: [] for n in runs}, {n: [] for n in runs}
        order = list(runs)
        for block in range(args.blocks):
            for name in order if block % 2 else order[::-1]:
                training = trainings[name]
                training.step()  # not timed: refills what the other variants displaced
                torch.mps.synchronize()
                training._batches.waited, started = 0.0, time.perf_counter()
                for _ in range(args.steps):
                    training.step()
                torch.mps.synchronize()
                spent = time.perf_counter() - started
                rates[name].append(args.steps * CONFIG.batch_size / spent)
                waits[name].append(training._batches.waited / spent)
        flops = 3 * compute.version_card(version)["flops_per_evaluation"] / 1e12
        base = np.array(rates[args.variants[0]])
        print("variant | samples/s | ratio [95%] | utilization | wait | gradient error | GB")
        for index, name in enumerate(runs):
            speed = np.array(rates[name])
            gain, low, high = ratio(speed, base)
            values = {
                "samples_per_second": (float(np.median(speed)), None),
                "speed_ratio": (gain, (low, high)),
                "utilization": (float(np.median(speed)) * flops / CEILING, None),
                "data_wait_share": (float(np.median(waits[name])), None),
                "gradient_error": (errors[name], None),
                "memory_gb": (memory[name], None),
            }
            for metric, (value, bounds) in values.items():
                record.summarize(f"train/v{index}_{metric}", value, n=args.blocks, interval=bounds)
            print(
                f"{name} | {np.median(speed):.0f} | {gain:.3f} [{low:.3f}, {high:.3f}] | "
                f"{values['utilization'][0]:.1%} | {np.median(waits[name]):.1%} | "
                f"{errors[name]:.2e} | {memory[name]:.1f}"
            )
        print(f"swap: {swap:.0f} -> {swap_used():.0f} MB")
        print(record.run_id)


if __name__ == "__main__":
    main()
