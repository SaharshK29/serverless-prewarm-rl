"""A learned keep-warm policy: predict the next gap, then buy warmth optimally.

Arrivals do not depend on what the platform keeps loaded, so a decision affects
only its own gap. The control problem therefore has horizon one, and it splits
into two parts:

1. *Prediction, learned.* The distribution of an app's next gap is its own
   fading history blended with a prior fitted across all apps of a training
   trace. The prior decides for new apps and fades as their history grows.
2. *Control, exact.* Given that distribution and the app's break-even time (the
   idle minutes that cost as much as one cold start), `best_window` returns the
   cheapest window there is. Changing a price needs no retraining.

Windows are optimized against the simulator's strict rules, so the policy gains
nothing from minute binning.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from prewarm.arrays import FloatVector, IntVector
from prewarm.policy import Windows
from prewarm.report import Pricing
from prewarm.trace import Trace
from prewarm.units import MEBIBYTES_PER_GIBIBYTE, SECONDS_PER_MINUTE

# Gap bins by upper edge: single minutes to 4 h, then 10 min to a day, then
# hours to a week. One extra bin after these holds longer gaps and "never again".
BIN_EDGES: Final = np.concatenate(
    [np.arange(241), np.arange(250, 1441, 10), np.arange(1500, 10081, 60)]
).astype(np.int64)


def _as_kernel_vector(array: NDArray[np.int64]) -> IntVector:
    """Return `array` unchanged, typed as compiled kernels see it."""
    return array


EDGES: Final = _as_kernel_vector(BIN_EDGES)
NEVER: Final = len(BIN_EDGES)

# Selected on days 6-7 of week 1 with the prior fitted on days 1-5.
PRIOR_WEIGHT: Final = 1.0
"""How many observed gaps the prior is worth."""
RETENTION: Final = 0.999
"""How much of an old gap's weight survives each newer one."""

RESCALE_ABOVE: Final = 1e12
EMPTY: Final = np.zeros(0)


# Coverage cannot trace compiled code; tests/test_learned.py checks behaviour.
@njit
def _fit(
    starts: IntVector, minute: IntVector, bin_of: IntVector, prior: FloatVector
) -> None:  # pragma: no cover
    """Add each app's next-gap frequencies to `prior`, every app weighing the same."""
    for a in range(len(starts) - 1):
        share = 1.0 / (starts[a + 1] - starts[a])
        for i in range(starts[a] + 1, starts[a + 1]):
            prior[bin_of[minute[i] - minute[i - 1]]] += share
        prior[NEVER] += share


@njit
def best_window(
    history: FloatVector, prior: FloatVector, prior_weight: float, break_even: float
) -> tuple[int, int]:  # pragma: no cover
    """Return the (pre_warm, keep_alive) of least expected cost under strict rules.

    The chance that the next gap falls in bin b is proportional to
    `history[b] + prior_weight * prior[b]`.

    With F the gap's CDF and A(t) the expected idle minutes before t, loading
    from s to e costs A(e) - A(s) and catches the gaps strictly between s and e.
    Expected cost is then a term in e minus a term in s, so one pass that
    remembers the best start so far finds the optimum over every window.
    """
    total = 0.0
    for b in range(NEVER + 1):
        total += history[b] + prior_weight * prior[b]
    below = (history[0] + history[1] + prior_weight * (prior[0] + prior[1])) / total
    idle = 0.0
    # Starting at minute 1 continues the mandatory first minute, so it misses nothing.
    start, start_value = 1, 0.0
    reload, unload, saving = 1, 1, 0.0
    for b in range(2, NEVER):
        edge = EDGES[b]
        idle += (1.0 - below) * (edge - EDGES[b - 1])
        value = break_even * below - idle + start_value
        if value > saving:
            reload, unload, saving = start, edge, value
        below += (history[b] + prior_weight * prior[b]) / total
        if idle - break_even * below > start_value:
            start, start_value = edge, idle - break_even * below
    if unload == 1:
        return 0, 0
    return (0, unload) if reload == 1 else (reload, unload - reload)


@njit
def keep_value(
    history: FloatVector,
    prior: FloatVector,
    prior_weight: float,
    pre_warm: int,
    keep_alive: int,
) -> float:  # pragma: no cover
    """Return the chance a window catches the next gap, per minute it holds memory.

    This ranks loaded apps for eviction: the lowest value buys the fewest warm
    starts with the memory it occupies. A window that never loads is worth 0.
    """
    reload = max(pre_warm, 1)
    unload = pre_warm + keep_alive
    if unload <= reload:
        return 0.0
    total = 0.0
    for b in range(NEVER + 1):
        total += history[b] + prior_weight * prior[b]
    hit = 0.0
    for b in range(NEVER):
        edge = EDGES[b]
        if (reload == 1 or edge > reload) and edge < unload:
            hit += (history[b] + prior_weight * prior[b]) / total
    return hit / (unload - reload + 1)


@njit(parallel=True)
def _decide(  # noqa: PLR0913, PLR0917
    starts: IntVector,
    minute: IntVector,
    bin_of: IntVector,
    prior: FloatVector,
    break_even: FloatVector,
    value: FloatVector,
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:  # pragma: no cover
    """Decide after every event. Apps are independent, so they run in parallel.

    `value` is filled with each window's `keep_value` unless it is empty.
    """
    pre_warm = np.zeros(len(minute), dtype=np.int32)
    keep_alive = np.zeros(len(minute), dtype=np.int32)
    for a in prange(len(starts) - 1):
        history = np.zeros(NEVER + 1)
        # Growing the newest gap's weight is the same as fading all older ones.
        newest = 1.0
        for i in range(starts[a], starts[a + 1]):
            if i > starts[a]:
                newest /= RETENTION
                history[bin_of[minute[i] - minute[i - 1]]] += newest
                if newest > RESCALE_ABOVE:
                    history /= newest
                    newest = 1.0
            wait, keep = best_window(history, prior, PRIOR_WEIGHT * newest, break_even[a])
            pre_warm[i], keep_alive[i] = wait, keep
            if len(value):
                value[i] = keep_value(history, prior, PRIOR_WEIGHT * newest, wait, keep)
    return pre_warm, keep_alive


def break_even_minutes(trace: Trace, pricing: Pricing) -> NDArray[np.float64]:
    """Return, per app, the idle minutes that cost as much as one cold start."""
    usd_per_minute = (
        trace.memory_mb
        / MEBIBYTES_PER_GIBIBYTE
        * SECONDS_PER_MINUTE
        * pricing.model.usd_per_warm_gib_second
    )
    return pricing.model.cold_start_cost(pricing.cold_start_latency) / usd_per_minute


def _bin_of_gap(trace: Trace) -> NDArray[np.int64]:
    """Return a lookup from a gap in minutes to its bin."""
    return np.searchsorted(BIN_EDGES, np.arange(trace.horizon)).astype(np.int64)


@dataclass(frozen=True, slots=True, eq=False)
class GapPrior:
    """The next-gap distribution of a typical app, per bin; sums to 1."""

    probability: NDArray[np.float64]

    @classmethod
    def fit(cls, trace: Trace) -> "GapPrior":
        """Learn the prior from every app in `trace`."""
        probability = np.zeros(NEVER + 1)
        _fit(trace.starts(), trace.minute, _bin_of_gap(trace), probability)
        return cls(probability=probability / trace.n_apps)


def _learned(
    trace: Trace, prior: GapPrior, break_even: NDArray[np.float64], value: FloatVector = EMPTY
) -> Windows:
    """Return learned windows at per-app break-even times, filling `value` if not empty."""
    pre_warm, keep_alive = _decide(
        trace.starts(), trace.minute, _bin_of_gap(trace), prior.probability, break_even, value
    )
    return Windows(pre_warm=pre_warm, keep_alive=keep_alive)


@dataclass(frozen=True, slots=True)
class LearnedWindows:
    """Cost-optimal windows under the predicted distribution of the next gap."""

    prior: GapPrior
    pricing: Pricing

    @property
    def name(self) -> str:
        """Stable identifier used in reports."""
        return "learned"

    def decide(self, trace: Trace) -> Windows:
        """Emit causal windows: event i sees only its own app's events up to i."""
        return _learned(trace, self.prior, break_even_minutes(trace, self.pricing))


@dataclass(frozen=True, slots=True)
class BreakEven:
    """Stay loaded until idling has cost as much as a cold start, then unload.

    The classic ski-rental rule. It knows prices and memory but learns nothing,
    so it separates the value of learning from the value of knowing the price.
    """

    pricing: Pricing

    @property
    def name(self) -> str:
        """Stable identifier used in reports."""
        return "break-even"

    def decide(self, trace: Trace) -> Windows:
        """Emit one constant window per app; trivially causal."""
        # The extra minute covers a gap of exactly the break-even time under strict rules.
        minutes = (
            np.minimum(np.rint(break_even_minutes(trace, self.pricing)), trace.horizon) + 1
        )
        return Windows(
            pre_warm=np.zeros(len(trace.app), dtype=np.int32),
            keep_alive=minutes.astype(np.int32)[trace.app],
        )


@dataclass(frozen=True, slots=True)
class ShadowPriced:
    """Learned windows for a fixed memory pool, where memory has no list price.

    A cold start is taken to be worth `gib_minutes` of residency, so an app of m
    GiB breaks even after gib_minutes / m idle minutes. The right value depends
    on how scarce memory is, so it is tuned per pool size.
    """

    prior: GapPrior
    gib_minutes: float

    @property
    def name(self) -> str:
        """Stable identifier used in reports."""
        return f"learned K={self.gib_minutes:g}"

    def decide(self, trace: Trace) -> Windows:
        """Emit causal windows, as `LearnedWindows` does."""
        return _learned(trace, self.prior, self._break_even(trace))

    def decide_with_value(self, trace: Trace) -> tuple[Windows, NDArray[np.float64]]:
        """Emit the same windows plus each one's `keep_value`, an eviction priority."""
        value = np.zeros(len(trace.app))
        return _learned(trace, self.prior, self._break_even(trace), value), value

    def _break_even(self, trace: Trace) -> NDArray[np.float64]:
        return self.gib_minutes / (trace.memory_mb / MEBIBYTES_PER_GIBIBYTE)
