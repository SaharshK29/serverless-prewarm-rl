"""Held-out comparison of the learned policy against tuned baselines.

Everything learned or tuned uses only minutes before the split; every reported
number uses only minutes from the split on. All policies are scored by exact
replay under strict rules. Because arrivals do not react to the policy, replay
gives each policy's true outcome on the trace, and the uncertainty that remains
is which apps happened to be sampled. The interval is a paired bootstrap over
apps. It says nothing about weeks unlike the test week.
"""

import math
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Final, NamedTuple

import numpy as np
from numpy.typing import NDArray

from prewarm.hybrid import HistogramConfig, HybridHistogram
from prewarm.learned import BreakEven, GapPrior, LearnedWindows, ShadowPriced
from prewarm.policy import FixedKeepAlive, Policy, Windows
from prewarm.pool import FOREVER, Eviction, Forecast, PoolResult, replay
from prewarm.report import Pricing
from prewarm.rl import (
    DEFAULT_TRAINING,
    TrainedPolicy,
    TrainingConfig,
    TunedExponent,
    train_eviction,
    tune_exponent,
)
from prewarm.simulator import Scoring, SimulationResult, simulate
from prewarm.trace import Trace
from prewarm.units import MEBIBYTES_PER_GIBIBYTE, SECONDS_PER_MINUTE, Usd

# One minute past each round number: strict rules count a 10-minute gap as
# possibly longer than 10 minutes, and timers favour round periods.
FIXED_GRID: Final[dict[str, Policy]] = {
    f"fixed-{k}min": FixedKeepAlive(k)
    for k in (2, 3, 4, 6, 11, 16, 21, 31, 61, 121, 241, 481, 1441)
}
HYBRID_GRID: Final[dict[str, Policy]] = {
    f"hybrid-{r}min-p{tail}": HybridHistogram(
        HistogramConfig(range_minutes=r, tail_percentile=tail)
    )
    for r in (60, 240, 1440)
    for tail in (95, 99, 100)
}
LATENCY_VALUATIONS: Final = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)
"""Dollars per second of cold-start latency, spanning three decades."""

SHADOW_PRICES: Final = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
"""GiB-minutes of residency one cold start may be worth, tuned per pool size."""
LEARNED_EVICTIONS: Final = ("forecast", "value", "GDSF", "LRU")
"""Eviction rules tuned with the learned policy: "forecast" is `Eviction.FORECAST`
and "value" ranks by `keep_value`."""
POOL_WORKERS: Final = 4
"""Replays run at once; each holds the trace's per-app state in memory."""

RESAMPLES: Final = 2000
SEED: Final = 0


@dataclass(frozen=True, slots=True)
class Interval:
    """A point estimate with its 95% bootstrap interval."""

    estimate: float
    low: float
    high: float


@dataclass(frozen=True, slots=True)
class Score:
    """One policy's held-out outcome at one latency valuation."""

    policy: str
    usd: Usd
    cold_starts: int
    p75_cold_pct: float
    learned_saving_pct: Interval
    """How much cheaper the learned policy is than this one."""


@dataclass(frozen=True, slots=True)
class PoolScore:
    """One policy's held-out outcome in a shared pool."""

    policy: str
    cold_starts: int
    p75_cold_pct: float
    mean_gib: float
    overflow_gib_minutes: float
    learned_reduction_pct: Interval
    """How many fewer cold starts the learned policy has than this one."""


@dataclass(frozen=True, slots=True)
class PoolComparison:
    """Every policy in one pool; the learned policy comes first, the bound last."""

    capacity_gib: float
    shadow_price: float
    """The GiB-minutes per cold start chosen on the training days."""
    eviction: str
    """The eviction rule chosen with it, one of `LEARNED_EVICTIONS`."""
    scores: tuple[PoolScore, ...]


@dataclass(frozen=True, slots=True)
class Comparison:
    """Every policy at one latency valuation; the learned policy comes first."""

    usd_per_cold_start_second: float
    scores: tuple[Score, ...]


def cost_by_app(
    trace: Trace, result: SimulationResult, pricing: Pricing
) -> NDArray[np.float64]:
    """Return each app's idle memory plus cold-start latency, in dollars."""
    gib_seconds = (
        trace.memory_mb / MEBIBYTES_PER_GIBIBYTE * result.wasted_minutes * SECONDS_PER_MINUTE
    )
    return (
        gib_seconds * pricing.model.usd_per_warm_gib_second
        + result.cold_starts * pricing.model.cold_start_cost(pricing.cold_start_latency)
    )


def _saving(candidate: float, baseline: float) -> float:
    """Return 1 - candidate / baseline; nothing saved on nothing, and -inf past it."""
    if baseline == 0.0:
        return 0.0 if candidate == 0.0 else -math.inf
    return 1.0 - candidate / baseline


def saving_pct(candidate: NDArray[np.float64], baseline: NDArray[np.float64]) -> Interval:
    """Return how much cheaper `candidate` is in total, resampling apps in pairs."""
    rng = np.random.default_rng(SEED)
    n = len(candidate)
    savings = np.empty(RESAMPLES)
    for i in range(RESAMPLES):
        drawn = rng.integers(0, n, size=n)
        savings[i] = _saving(float(np.sum(candidate[drawn])), float(np.sum(baseline[drawn])))
    # Interpolating between infinite savings is undefined, so then take nearest ranks.
    method = "linear" if np.all(np.isfinite(savings)) else "nearest"
    return Interval(
        estimate=100.0 * _saving(float(np.sum(candidate)), float(np.sum(baseline))),
        low=100.0 * float(np.percentile(savings, 2.5, method=method)),
        high=100.0 * float(np.percentile(savings, 97.5, method=method)),
    )


def _p75_cold_pct(result: SimulationResult | PoolResult) -> float:
    """Return the cold-start % of the 75th-percentile app, among apps invoked at all."""
    invoked = result.invocations > 0
    return float(
        np.percentile(100.0 * result.cold_starts[invoked] / result.invocations[invoked], 75)
    )


class _TunedFamily:
    """A grid of policies, the cheapest of which is picked on training data."""

    def __init__(self, grid: dict[str, Policy], training: Trace) -> None:
        """Replay every member on the training trace."""
        self._grid: dict[str, Policy] = grid
        self._training: Trace = training
        self._results: dict[str, SimulationResult] = {
            name: simulate(training, policy.decide(training), Scoring(strict=True))
            for name, policy in grid.items()
        }

    def cheapest(self, pricing: Pricing) -> tuple[str, Policy]:
        """Return the member with the lowest training cost at these prices."""

        def cost(name: str) -> float:
            return float(np.sum(cost_by_app(self._training, self._results[name], pricing)))

        best = min(self._grid, key=cost)
        return best, self._grid[best]


def compare_held_out(trace: Trace, split: int, pricing: Pricing) -> Iterator[Comparison]:
    """Fit and tune before minute `split`, then score every policy after it."""
    training = trace.first(split)
    prior = GapPrior.fit(training)
    families = [_TunedFamily(grid, training) for grid in (FIXED_GRID, HYBRID_GRID)]
    held_out = Scoring(strict=True, scored_from=split)
    # Baseline outcomes do not depend on the latency valuation, so replay each once.
    published = HybridHistogram()
    replayed = {"hybrid (paper)": simulate(trace, published.decide(trace), held_out)}

    for valuation in LATENCY_VALUATIONS:
        priced = Pricing(
            model=pricing.model.model_copy(update={"usd_per_cold_start_second": valuation}),
            cold_start_latency=pricing.cold_start_latency,
        )
        results: dict[str, SimulationResult] = {
            policy.name: simulate(trace, policy.decide(trace), held_out)
            for policy in (LearnedWindows(prior, priced), BreakEven(priced))
        }
        results["hybrid (paper)"] = replayed["hybrid (paper)"]
        for family in families:
            name, policy = family.cheapest(priced)
            if name not in replayed:
                replayed[name] = simulate(trace, policy.decide(trace), held_out)
            results[f"tuned {name}"] = replayed[name]

        # Apps silent since the split cost nothing anywhere and are not part of the sample.
        costs = {
            name: cost_by_app(trace, result, priced)[result.invocations > 0]
            for name, result in results.items()
        }
        yield Comparison(
            usd_per_cold_start_second=valuation,
            scores=tuple(
                Score(
                    policy=name,
                    usd=Usd(float(np.sum(costs[name]))),
                    cold_starts=int(np.sum(result.cold_starts)),
                    p75_cold_pct=_p75_cold_pct(result),
                    learned_saving_pct=saving_pct(costs["learned"], costs[name]),
                )
                for name, result in results.items()
            ),
        )


class _Run(NamedTuple):
    """One shared-pool replay to perform."""

    windows: Windows
    eviction: Eviction
    priority: NDArray[np.float64] | None = None
    forecast: Forecast | None = None


def _learned_run(
    rule: str, windows: Windows, value: NDArray[np.float64], prior: GapPrior
) -> _Run:
    """Return the replay of learned windows under one of `LEARNED_EVICTIONS`."""
    if rule == "value":
        return _Run(windows, Eviction.PRIORITY, priority=value)
    if rule == "forecast":
        return _Run(windows, Eviction.FORECAST, forecast=Forecast(prior))
    return _Run(windows, Eviction[rule])


def _replay_all(
    trace: Trace, runs: dict[str, _Run], capacity_gib: float, scored_from: int = 0
) -> dict[str, PoolResult]:
    """Replay every run on threads; replay releases the GIL."""

    def one(run: _Run) -> PoolResult:
        return replay(
            trace,
            run.windows,
            capacity_gib,
            run.eviction,
            priority=run.priority,
            forecast=run.forecast,
            scored_from=scored_from,
        )

    with ThreadPoolExecutor(max_workers=POOL_WORKERS) as executor:
        return dict(zip(runs, executor.map(one, runs.values()), strict=True))


def compare_pool(trace: Trace, split: int, capacity_gib: float) -> PoolComparison:
    """Tune before minute `split` in a pool of `capacity_gib`, then score after it.

    With memory fixed, cold starts are the only cost, so every choice
    minimizes them. The learned policy's shadow price and eviction rule, and
    the fixed baseline's keep-alive, are picked by replaying the training days
    in the same pool.
    """
    training = trace.first(split)
    prior = GapPrior.fit(training)

    def cold_starts(result: PoolResult) -> int:
        return int(np.sum(result.cold_starts))

    tried: list[tuple[int, float, str]] = []
    for shadow_price in SHADOW_PRICES:
        windows, value = ShadowPriced(prior, shadow_price).decide_with_value(training)
        candidates = {
            rule: _learned_run(rule, windows, value, prior) for rule in LEARNED_EVICTIONS
        }
        results = _replay_all(training, candidates, capacity_gib)
        tried.extend((cold_starts(results[rule]), shadow_price, rule) for rule in results)
    _, shadow_price, chosen = min(tried)
    fixed_results = _replay_all(
        training,
        {
            name: _Run(policy.decide(training), Eviction.LRU)
            for name, policy in FIXED_GRID.items()
        },
        capacity_gib,
    )
    fixed = min(FIXED_GRID, key=lambda name: cold_starts(fixed_results[name]))

    learned = ShadowPriced(prior, shadow_price)
    windows, value = learned.decide_with_value(trace)
    forever = FixedKeepAlive(FOREVER).decide(trace)
    # The chosen rule first; the others show what the choice was worth.
    rules = (chosen, *(rule for rule in LEARNED_EVICTIONS if rule != chosen))
    runs = {
        f"{learned.name} + {rule}": _learned_run(rule, windows, value, prior) for rule in rules
    }
    runs |= {
        "keep forever + LRU": _Run(forever, Eviction.LRU),
        "FaasCache (keep forever + GDSF)": _Run(forever, Eviction.GDSF),
        "hybrid (paper) + LRU": _Run(HybridHistogram().decide(trace), Eviction.LRU),
        f"tuned {fixed} + LRU": _Run(FIXED_GRID[fixed].decide(trace), Eviction.LRU),
        f"{learned.name} + hindsight (reads the future)": _Run(windows, Eviction.HINDSIGHT),
    }
    results = _replay_all(trace, runs, capacity_gib, scored_from=split)
    return PoolComparison(
        capacity_gib=capacity_gib,
        shadow_price=learned.gib_minutes,
        eviction=chosen,
        scores=_pool_scores(results, f"{learned.name} + {chosen}"),
    )


def _pool_scores(results: dict[str, PoolResult], reference: str) -> tuple[PoolScore, ...]:
    """Score every result, with cuts measured for the `reference` policy."""
    # Apps silent since the split have no cold starts anywhere and are not sampled.
    cold = {
        name: result.cold_starts[result.invocations > 0].astype(np.float64)
        for name, result in results.items()
    }
    return tuple(
        PoolScore(
            policy=name,
            cold_starts=int(np.sum(result.cold_starts)),
            p75_cold_pct=_p75_cold_pct(result),
            mean_gib=result.mean_gib,
            overflow_gib_minutes=result.overflow_gib_minutes,
            learned_reduction_pct=saving_pct(cold[reference], cold[name]),
        )
        for name, result in results.items()
    )


def compare_rl(
    trace: Trace,
    split: int,
    capacity_gib: float,
    shadow_price: float,
    *,
    config: TrainingConfig = DEFAULT_TRAINING,
) -> tuple[TrainedPolicy, TunedExponent, PoolComparison]:
    """Train an eviction policy before minute `split`, then score it after.

    Windows are the learned policy's at `shadow_price`; only eviction differs.
    The trained policy is compared with one exponent tuned on the same
    replays, with forecast eviction, which both start from, and with the
    reference that reads the future.
    """
    training = trace.first(split)
    prior = GapPrior.fit(training)
    learned = ShadowPriced(prior, shadow_price)
    tuned = tune_exponent(training, learned, capacity_gib, prior, config)
    trained = train_eviction(training, learned, capacity_gib, prior, config)
    windows = learned.decide(trace)
    name = f"{learned.name} + RL policy"
    runs = {
        name: _Run(windows, Eviction.POLICY, forecast=Forecast(prior, weights=trained.weights)),
        f"{learned.name} + exponent {tuned.exponent:g}": _Run(
            windows, Eviction.POLICY, forecast=Forecast(prior, weights=tuned.weights)
        ),
        f"{learned.name} + forecast": _Run(
            windows, Eviction.FORECAST, forecast=Forecast(prior)
        ),
        f"{learned.name} + hindsight (reads the future)": _Run(windows, Eviction.HINDSIGHT),
    }
    results = _replay_all(trace, runs, capacity_gib, scored_from=split)
    return (
        trained,
        tuned,
        PoolComparison(
            capacity_gib=capacity_gib,
            shadow_price=shadow_price,
            eviction="RL policy",
            scores=_pool_scores(results, name),
        ),
    )
