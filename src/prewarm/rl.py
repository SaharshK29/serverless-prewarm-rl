"""Reinforcement learning for eviction in a shared pool.

When the pool is full, `Eviction.POLICY` evicts the loaded app with the lowest
weighted sum of `FEATURES`. This module learns those weights by evolution
strategies (Salimans et al., 2017, https://arxiv.org/abs/1703.03864): perturb
the weights, replay the training days with each perturbation, and move toward
the perturbations that had fewer cold starts.

That is reinforcement learning in the policy-search sense. The only signal is
the return of a whole replay, cold starts summed over days, so the delayed
effect of an eviction is credited without labels and without seeing the
future. Nothing here reads arrivals after the decision being made.

Training starts from `FORECAST_WEIGHTS`, so it is a challenger to forecast
eviction: it can only win by finding a better ranking. To keep each replay
cheap, it trains on a random fraction of the apps, in a pool scaled to the
share of memory those apps use without a limit.

`tune_exponent` is the control: one number, picked from a grid on the same
replays. What the trained policy adds beyond it is what learning eight weights
was worth.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from prewarm.arrays import FloatVector
from prewarm.learned import GapPrior
from prewarm.policy import Policy
from prewarm.pool import FEATURES, FORECAST_WEIGHTS, Eviction, Forecast, replay
from prewarm.trace import Trace
from prewarm.units import MINUTES_PER_DAY

UNLIMITED_GIB: Final = 1e12
EXPONENTS: Final = tuple(k / 10 for k in range(11))
"""Grid for `tune_exponent`: 0 ranks by size alone, 1 is forecast eviction."""

type _ColdStarts = Callable[[NDArray[np.float64]], int]
"""Cold starts on the training replay when evicting by the given weights."""


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Settings for evolution strategies, chosen once and not tuned."""

    app_fraction: float = 0.25
    """Share of apps replayed during training."""
    iterations: int = 20
    pairs: int = 6
    """Mirrored perturbations per iteration, so 2 * pairs replays."""
    sigma: float = 0.1
    """Perturbation size, relative to unit-length weights."""
    step: float = 0.05
    """Distance the weights move per iteration."""
    seed: int = 0
    workers: int = 6
    """Replays run at once."""


DEFAULT_TRAINING: Final = TrainingConfig()


@dataclass(frozen=True, slots=True)
class TrainingStep:
    """Cold starts on the training replay after one iteration."""

    iteration: int
    center: int
    best: int


@dataclass(frozen=True, slots=True)
class TrainedPolicy:
    """The best weights found, and how training went."""

    weights: tuple[float, ...]
    start: int
    """Cold starts of `FORECAST_WEIGHTS` on the training replay."""
    best: int
    """Cold starts of `weights` on the training replay."""
    steps: tuple[TrainingStep, ...]


@dataclass(frozen=True, slots=True)
class TunedExponent:
    """The exponent with the fewest cold starts on the training replay."""

    exponent: float
    tried: tuple[tuple[float, int], ...]
    """Every (exponent, cold starts) replayed, in grid order."""

    @property
    def weights(self) -> tuple[float, ...]:
        """`Eviction.POLICY` weights that rank by this exponent."""
        return exponent_weights(self.exponent)


def exponent_weights(exponent: float) -> tuple[float, ...]:
    """Return weights that evict the largest predicted minutes^exponent x GiB first.

    Forecast eviction is the case `exponent` = 1.
    """
    return (0.0, -exponent, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0)


def sample_apps(trace: Trace, fraction: float, seed: int) -> Trace:
    """Return the trace restricted to a random `fraction` of its apps, renumbered.

    Every kept app keeps all of its events. At least one app is kept.
    """
    rng = np.random.default_rng(seed)
    kept_apps = rng.random(trace.n_apps) < fraction
    # A sample with no apps has nothing to learn from; keep one at least.
    kept_apps[0] |= not kept_apps.any()
    kept = kept_apps[trace.app]
    renumbered = np.cumsum(kept_apps) - 1
    return Trace(
        app=renumbered[trace.app[kept]].astype(np.int32),
        minute=trace.minute[kept],
        count=trace.count[kept],
        memory_mb=trace.memory_mb[kept_apps],
        horizon=trace.horizon,
    )


def _unit(weights: NDArray[np.float64]) -> NDArray[np.float64]:
    """Scale to length 1; eviction ranks only, so length carries nothing."""
    length: NDArray[np.float64] = np.linalg.norm(weights, keepdims=True)
    return weights / length


def _floats(vector: FloatVector) -> tuple[float, ...]:
    """Return a vector's elements as plain floats."""
    return tuple(vector[k] for k in range(len(vector)))


def _centered_ranks(fitness: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ranks scaled to [-0.5, 0.5], so only the order of outcomes counts."""
    ranks = np.empty(len(fitness))
    ranks[np.argsort(fitness)] = np.arange(len(fitness))
    return ranks / (len(fitness) - 1) - 0.5


def train_eviction(
    training: Trace,
    windows: Policy,
    capacity_gib: float,
    prior: GapPrior,
    config: TrainingConfig = DEFAULT_TRAINING,
) -> TrainedPolicy:
    """Learn `Eviction.POLICY` weights for `windows` in a pool of `capacity_gib`.

    Only `training` is replayed. Its first day warms every app's history and
    is not scored.
    """
    cold_starts = _training_replay(training, windows, capacity_gib, prior, config)
    rng = np.random.default_rng(config.seed + 1)
    center = _unit(np.array(FORECAST_WEIGHTS))
    with ThreadPoolExecutor(max_workers=config.workers) as executor:
        start = cold_starts(center)
        best, best_weights = start, center
        steps: list[TrainingStep] = []
        for iteration in range(1, config.iterations + 1):
            center, tried = _step(center, rng, config, executor, cold_starts)
            for outcome, weights in tried:
                if outcome < best:
                    best, best_weights = outcome, weights
            steps.append(TrainingStep(iteration, tried[0][0], best))
    return TrainedPolicy(
        weights=_floats(best_weights),
        start=start,
        best=best,
        steps=tuple(steps),
    )


def tune_exponent(
    training: Trace,
    windows: Policy,
    capacity_gib: float,
    prior: GapPrior,
    config: TrainingConfig = DEFAULT_TRAINING,
) -> TunedExponent:
    """Pick the best of `EXPONENTS` on exactly the replay `train_eviction` learns from."""
    cold_starts = _training_replay(training, windows, capacity_gib, prior, config)
    candidates = [np.array(exponent_weights(exponent)) for exponent in EXPONENTS]
    with ThreadPoolExecutor(max_workers=config.workers) as executor:
        tried = tuple(zip(EXPONENTS, executor.map(cold_starts, candidates), strict=True))
    best, _ = min(tried, key=lambda outcome: outcome[1])
    return TunedExponent(best, tried)


def _training_replay(
    training: Trace,
    windows: Policy,
    capacity_gib: float,
    prior: GapPrior,
    config: TrainingConfig,
) -> _ColdStarts:
    """Return the function both learners minimize: cold starts on the sampled apps."""
    sample = sample_apps(training, config.app_fraction, config.seed)
    sample_windows = windows.decide(sample)
    share = (
        replay(sample, sample_windows, UNLIMITED_GIB, Eviction.LRU).mean_gib
        / replay(training, windows.decide(training), UNLIMITED_GIB, Eviction.LRU).mean_gib
    )

    def cold_starts(weights: NDArray[np.float64]) -> int:
        result = replay(
            sample,
            sample_windows,
            capacity_gib * share,
            Eviction.POLICY,
            forecast=Forecast(prior, weights=_floats(weights)),
            scored_from=MINUTES_PER_DAY,
        )
        return int(np.sum(result.cold_starts))

    return cold_starts


def _step(
    center: NDArray[np.float64],
    rng: np.random.Generator,
    config: TrainingConfig,
    executor: ThreadPoolExecutor,
    cold_starts: _ColdStarts,
) -> tuple[NDArray[np.float64], list[tuple[int, NDArray[np.float64]]]]:
    """Take one step; return the new center and every (cold starts, weights) tried.

    The new center comes first in the list.
    """
    noise = [rng.standard_normal(len(FEATURES)) for _ in range(config.pairs)]
    candidates = [_unit(center + config.sigma * e) for e in noise] + [
        _unit(center - config.sigma * e) for e in noise
    ]
    outcomes = list(executor.map(cold_starts, candidates))
    ranks = _centered_ranks(-np.array(outcomes, dtype=np.float64))
    gradient = np.stack(noise).T @ (ranks[: config.pairs] - ranks[config.pairs :])
    moved = _unit(center + config.step * _unit(gradient))
    return moved, [(cold_starts(moved), moved), *zip(outcomes, candidates, strict=True)]
