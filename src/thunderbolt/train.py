"""The training loop, for every model version (docs/METHODOLOGY.md section 9).

What a training computes and how it is executed are kept apart.
:class:`Config` holds what decides the result: the samples, the loss, the
optimizer. :class:`Execution` holds what may only change speed and memory: a
setting belongs there when the weights after a step are the same up to
rounding, which ``tests/test_train.py`` checks for each (docs/OPTIMIZATION.md).

:func:`fit` runs a training to its end and keeps its history: losses and rate
as it goes, scores on fixed positions at intervals, and checkpoints.
"""

from __future__ import annotations

import math
import time
from collections.abc import Collection, Iterator, Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from thunderbolt import metal_attention, models, monitor, rules

NO_MOVE = 65535


@dataclass(frozen=True)
class Config:
    """What is computed. Two trainings that differ here are different trainings."""

    steps: int
    batch_size: int
    learning_rate: float  # the peak, after the warmup
    warmup: int
    weight_decay: float = 0.01  # on the matrices of linear layers only
    betas: tuple[float, float] = (0.9, 0.999)
    clip: float = 1.0  # global gradient norm

    def rate(self, step: int) -> float:
        """The learning rate of step ``step``, from 0: a linear warmup, then a cosine to zero."""
        if step < self.warmup:
            return self.learning_rate * (step + 1) / self.warmup
        done = (step - self.warmup) / max(1, self.steps - self.warmup)
        return self.learning_rate * 0.5 * (1 + math.cos(math.pi * min(1.0, done)))


@dataclass(frozen=True)
class Execution:
    """How it is computed. The defaults are the plain reference."""

    device: str = "cpu"
    micro_batch: int | None = None  # samples per pass; their gradients add up to the batch's
    tiled_attention: bool = False  # layers of `metal_attention`, on a Mac's GPU (D-044)


@dataclass(frozen=True)
class Batch:
    """A batch as the loss needs it, in the mover's view (D-030)."""

    tokens: torch.Tensor
    legal: torch.Tensor  # n by 128 indices into the 90 x 90 table; unused places are 0
    unused: torch.Tensor  # n by 128, true where ``legal`` holds no move
    played: torch.Tensor  # the place of the move played in its row of ``legal``
    result: torch.Tensor

    def part(self, start: int, stop: int, device: str) -> Batch:
        return Batch(*(value[start:stop].to(device) for value in vars(self).values()))


def prepare(version: models.Version, batch: Mapping[str, np.ndarray]) -> Batch:
    """What a recipe's reader yields, made ready for the loss; on the CPU."""
    turn = batch["turn"]
    legal = models.mover_moves(rules.legal_moves(batch["board"], turn), turn[:, None])
    played = legal == models.mover_moves(batch["move"], turn)[:, None]
    if not (played.sum(axis=1) == 1).all():
        raise ValueError("a move played is not legal in its position")
    unused = legal == NO_MOVE
    return Batch(
        tokens=version.encode(batch["board"], turn),
        legal=torch.from_numpy(np.where(unused, 0, legal).astype(np.int64)),
        unused=torch.from_numpy(unused),
        played=torch.from_numpy(played.argmax(axis=1)),
        result=torch.from_numpy(models.mover_result(batch["outcome"], turn).astype(np.int64)),
    )


def _legal_logits(policy: torch.Tensor, batch: Batch) -> torch.Tensor:
    return policy.flatten(1).gather(1, batch.legal).masked_fill(batch.unused, -torch.inf)


def losses(network: torch.nn.Module, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Policy and value cross-entropy summed over the batch (D-031, D-035, D-036).

    The policy's softmax runs over the legal moves only.
    """
    policy, value = network(batch.tokens)
    logits = _legal_logits(policy, batch)
    return (
        F.cross_entropy(logits, batch.played, reduction="sum"),
        F.cross_entropy(value, batch.result, reduction="sum"),
    )


def accumulate(
    network: torch.nn.Module, batch: Batch, execution: Execution
) -> tuple[torch.Tensor, torch.Tensor]:
    """Adds the gradient of the batch's mean loss; returns the mean policy and value losses."""
    size, policy_sum, value_sum = len(batch.result), 0.0, 0.0
    micro = execution.micro_batch or size
    with metal_attention.fast_layers(network) if execution.tiled_attention else nullcontext():
        for start in range(0, size, micro):
            part = batch.part(start, start + micro, execution.device)
            policy, value = losses(network, part)
            ((policy + value) / size).backward()
            policy_sum, value_sum = policy_sum + policy.detach(), value_sum + value.detach()
    return policy_sum / size, value_sum / size


class Training:
    """A network in training. ``batches`` yields what :meth:`Recipe.batches` does."""

    def __init__(
        self,
        version: models.Version,
        batches: Iterator[Mapping[str, np.ndarray]],
        config: Config,
        execution: Execution,
        seed: int,
    ) -> None:
        self.config, self.execution, self.step_count = config, execution, 0
        self.network = version.build(seed).to(execution.device).train()
        if execution.tiled_attention:
            metal_attention.check(self.network)
        matrices = {
            id(module.weight)
            for module in self.network.modules()
            if isinstance(module, torch.nn.Linear)
        }
        decayed, rest = [], []
        for parameter in self.network.parameters():
            (decayed if id(parameter) in matrices else rest).append(parameter)
        self.optimizer = torch.optim.AdamW(
            [
                {"params": decayed, "weight_decay": config.weight_decay},
                {"params": rest, "weight_decay": 0.0},
            ],
            lr=config.learning_rate,
            betas=config.betas,
        )
        self.waited = 0.0  # seconds spent on the loader so far
        self._read = batches
        self._batches = (prepare(version, batch) for batch in batches)

    def save(self, path: Path) -> None:
        """Writes all that is needed to go on from here; the file is whole or not there."""
        state = {
            "step": self.step_count,
            "config": asdict(self.config),
            "network": self.network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        torch.save(state, path.with_suffix(".partial"))
        path.with_suffix(".partial").replace(path)

    def restore(self, path: Path) -> None:
        """Takes a new training to where :meth:`save` was called, its place in the data included."""
        state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
        if self.step_count or state["config"] != asdict(self.config):
            raise ValueError(f"{path} is not of this training")
        self.network.load_state_dict(state["network"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.step_count = state["step"]
        next(islice(self._read, self.step_count, self.step_count), None)  # read, not used

    def step(self) -> dict[str, torch.Tensor]:
        """One update. The metrics stay on the device: reading one waits for it."""
        started = time.perf_counter()
        batch = next(self._batches)
        self.waited += time.perf_counter() - started
        policy, value = accumulate(self.network, batch, self.execution)
        norm = torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.config.clip)
        for group in self.optimizer.param_groups:
            group["lr"] = self.config.rate(self.step_count)
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.step_count += 1
        return {
            "train/policy_loss": policy,
            "train/value_loss": value,
            "train/gradient_norm": norm,
        }


@torch.no_grad()
def score(
    network: torch.nn.Module, batches: Collection[Batch], device: str
) -> dict[str, np.ndarray]:
    """How the network does on fixed positions: one number per position and measure.

    ``policy_loss`` and ``value_loss`` are those of :func:`losses`; ``top1`` is
    whether the move played is rated highest; ``value_error`` the distance
    between the expected and the actual score, a draw being a half;
    ``legal_mass`` what the policy gives to legal moves before it is masked.
    """
    found: dict[str, list[torch.Tensor]] = {}
    for whole in batches:
        batch = whole.part(0, len(whole.result), device)
        policy, value = network(batch.tokens)
        logits, chance = _legal_logits(policy, batch), value.softmax(1)
        total = policy.flatten(1).logsumexp(1)
        measures = {
            "policy_loss": F.cross_entropy(logits, batch.played, reduction="none"),
            "value_loss": F.cross_entropy(value, batch.result, reduction="none"),
            "top1": (logits.argmax(1) == batch.played).float(),
            "value_error": (chance[:, 0] + chance[:, 1] / 2 - (1 - batch.result / 2)).abs(),
            "legal_mass": (logits.logsumexp(1) - total).exp(),
        }
        for name, values in measures.items():
            found.setdefault(name, []).append(values)
    return {name: torch.cat(values).cpu().numpy() for name, values in found.items()}


def mean_by_game(
    values: np.ndarray, game: np.ndarray, resamples: int = 2000
) -> tuple[int, float, float, float]:
    """The number of games, the mean over positions, and its 95% bootstrap interval.

    Whole games are resampled: positions of one game are related.
    """
    _, unit = np.unique(game, return_inverse=True)
    sums, sizes = np.bincount(unit, values), np.bincount(unit)
    draws = np.random.default_rng(0).integers(len(sizes), size=(resamples, len(sizes)))
    means = sums[draws].sum(1) / sizes[draws].sum(1)
    low, high = np.quantile(means, [0.025, 0.975])
    return len(sizes), float(sums.sum() / sizes.sum()), float(low), float(high)


def fit(
    training: Training,
    record: monitor.Run,
    held: Mapping[str, Collection[Batch]],
    *,
    report_every: int,
    score_every: int,
    snapshots: Collection[int],
) -> dict[str, dict[str, np.ndarray]]:
    """Trains to the last step, keeping the history in ``record`` and weights beside it.

    ``held`` names sets of fixed positions; each is scored before the first
    step, every ``score_every`` steps and at the end, and the last scores are
    returned. A checkpoint with the optimizer's state is kept after each step
    in ``snapshots``; ``final.pt`` is the network's state dict alone. A loss
    that is no longer a number ends the run.

    ``last.pt`` is written at every scoring but the final one. A training
    restored from it goes on as if it had not stopped, up to the rounding of
    the device.
    """
    config, network, device = training.config, training.network, training.execution.device
    window: list[torch.Tensor] = []
    started, waited = time.perf_counter(), training.waited

    def score_all(step: int) -> dict[str, dict[str, np.ndarray]]:
        scores = {name: score(network, batches, device) for name, batches in held.items()}
        for name, measures in scores.items():
            for measure, values in measures.items():
                record.log(f"train/{name}_{measure}", float(values.mean()), step)
        record.log("train/samples_seen", step * config.batch_size, step)
        return scores

    scores = {} if training.step_count else score_all(0)
    for step in range(training.step_count + 1, config.steps + 1):
        if not window:
            started, waited = time.perf_counter(), training.waited
        metrics = training.step()
        window.append(torch.stack(list(metrics.values())))
        if len(window) == report_every or step == config.steps or step % score_every == 0:
            means = torch.stack(window).mean(0).tolist()  # waits for the device
            seconds = time.perf_counter() - started
            for name, value in zip(metrics, means, strict=True):
                record.log(name, value, step)
            record.log("train/learning_rate", config.rate(step - 1), step)
            speed = len(window) * config.batch_size / seconds
            record.log("train/samples_per_second", speed, step)
            record.log("train/data_wait_share", (training.waited - waited) / seconds, step)
            window.clear()
            if not all(map(math.isfinite, means)):
                raise FloatingPointError(f"a loss or the gradient is not finite at step {step}")
        if step % score_every == 0 or step == config.steps:
            scores = score_all(step)
        if step in snapshots:
            training.save(record.directory / f"checkpoint-{step:06d}.pt")
            record.event("checkpoint", step=step)
        if step % score_every == 0 and step < config.steps:
            record.event("saving", step=step)  # and with it every sample so far
            training.save(record.directory / "last.pt")
    weights = {name: value.cpu() for name, value in network.state_dict().items()}
    torch.save(weights, record.directory / "final.pt")
    return scores
