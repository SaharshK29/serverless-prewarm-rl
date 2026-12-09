"""Held-out comparison of the learned policy against tuned baselines.

Everything learned or tuned uses only minutes before the split; every reported
number uses only minutes from the split on. All policies are scored by exact
replay under strict rules. Because arrivals do not react to the policy, replay
gives each policy's true outcome on the trace, and the uncertainty that remains
is which apps happened to be sampled. The interval is a paired bootstrap over
apps. It says nothing about weeks unlike the test week.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from prewarm.hybrid import HistogramConfig, HybridHistogram
from prewarm.learned import BreakEven, GapPrior, LearnedWindows
from prewarm.policy import FixedKeepAlive, Policy
from prewarm.report import Pricing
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


def saving_pct(candidate: NDArray[np.float64], baseline: NDArray[np.float64]) -> Interval:
    """Return how much cheaper `candidate` is in total, resampling apps in pairs."""
    rng = np.random.default_rng(SEED)
    n = len(candidate)
    savings = np.empty(RESAMPLES)
    for i in range(RESAMPLES):
        drawn = rng.integers(0, n, size=n)
        savings[i] = 1.0 - float(np.sum(candidate[drawn])) / float(np.sum(baseline[drawn]))
    return Interval(
        estimate=100.0 * (1.0 - float(np.sum(candidate)) / float(np.sum(baseline))),
        low=100.0 * float(np.percentile(savings, 2.5)),
        high=100.0 * float(np.percentile(savings, 97.5)),
    )


def _p75_cold_pct(result: SimulationResult) -> float:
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
