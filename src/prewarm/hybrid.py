"""The hybrid histogram policy of Shahrad et al. (ATC 2020), without ARIMA.

Each app keeps a histogram of its own idle times in 1-minute bins. After every
active minute the policy picks one of two regimes:

- histogram: unload, reload just before the head percentile of past idle
  times, and stay loaded until just after the tail percentile;
- standard keep-alive: stay loaded for the whole histogram range, used while
  the histogram is empty, not representative, or misses most idle times.

The paper forecasts that last case with ARIMA; here it takes the standard
keep-alive, which is the paper's own "hybrid without ARIMA" variant. Choices
the paper leaves open are listed in docs/hybrid-histogram.md.

The decision is sequential per app, so it cannot be vectorized; numba compiles
the loop. Percentile and margin arithmetic is integer, so no window depends on
floating-point rounding.
"""

from dataclasses import dataclass
from typing import Final, NamedTuple, Protocol

import numpy as np
from numba import njit
from numpy.typing import NDArray

from prewarm.policy import Windows
from prewarm.trace import Trace

PERCENT: Final = 100


class IntVector(Protocol):
    """An integer array as the kernel sees it; numpy types its elements as Any."""

    def __len__(self) -> int:
        """Return the number of elements."""
        ...

    def __getitem__(self, index: int, /) -> int:
        """Read one element."""
        ...

    def __setitem__(self, index: int, value: int, /) -> None:
        """Write one element."""
        ...

    def fill(self, value: int, /) -> None:
        """Set every element."""
        ...


class HistogramConfig(NamedTuple):
    """Tunables of the histogram regime; defaults are the paper's.

    `min_observations` is the exception: the paper names no minimum, and 1
    leaves its coefficient-of-variation test as the only gate.
    """

    range_minutes: int = 240
    head_percentile: int = 5
    tail_percentile: int = 99
    margin_percent: int = 10
    cv_threshold: float = 2.0
    min_observations: int = 1


class HistogramConfigError(Exception):
    """A configuration the compiled kernel cannot run safely."""

    def __init__(self, config: HistogramConfig) -> None:
        """Record the rejected configuration."""
        super().__init__(f"invalid histogram configuration: {config}")
        self.config: HistogramConfig = config


# Coverage cannot trace compiled code. tests/test_hybrid.py checks these three
# functions against hand-computed windows and an independent reference.
@njit
def _is_representative(
    total: int, sum_of_squares: float, config: HistogramConfig
) -> bool:  # pragma: no cover
    """Whether the bin counts' coefficient of variation reaches the threshold.

    CV^2 = n * sum(c^2) / sum(c)^2 - 1 over the n bins, rearranged to avoid
    dividing.
    """
    if total < max(config.min_observations, 1):
        return False
    squared_total = float(total) * float(total)
    return config.range_minutes * sum_of_squares >= (1 + config.cv_threshold**2) * squared_total


@njit
def _histogram_window(
    histogram: IntVector, total: int, config: HistogramConfig
) -> tuple[int, int]:  # pragma: no cover
    """Return (pre_warm, keep_alive) for a non-empty histogram.

    The head rounds down to its bin's lower edge and the tail up to its bin's
    upper edge; the margin then widens both ends.
    """
    head = 0
    seen = histogram[0]
    while seen == 0 or seen * PERCENT < config.head_percentile * total:
        head += 1
        seen += histogram[head]
    tail = head
    while seen * PERCENT < config.tail_percentile * total:
        tail += 1
        seen += histogram[tail]
    pre_warm = head * (PERCENT - config.margin_percent) // PERCENT
    unload = ((tail + 1) * (PERCENT + config.margin_percent) + PERCENT - 1) // PERCENT
    return pre_warm, unload - pre_warm


@njit
def _decide(
    app: IntVector,
    minute: IntVector,
    count: IntVector,
    histogram: IntVector,
    config: HistogramConfig,
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:  # pragma: no cover
    """Walk every app's events in order, updating its histogram before deciding.

    `histogram` is scratch space of `config.range_minutes` bins.
    """
    pre_warm = np.zeros(len(app), dtype=np.int32)
    keep_alive = np.full(len(app), config.range_minutes, dtype=np.int32)
    total = 0
    out_of_bounds = 0
    # float64: one app-minute can hold enough invocations to overflow int64 squared.
    sum_of_squares = 0.0

    for i in range(len(app)):
        if i == 0 or app[i] != app[i - 1]:
            histogram.fill(0)
            total = 0
            out_of_bounds = 0
            sum_of_squares = 0.0
        else:
            idle = minute[i] - minute[i - 1]
            if idle < config.range_minutes:
                sum_of_squares += 2.0 * histogram[idle] + 1.0
                histogram[idle] += 1
                total += 1
            else:
                out_of_bounds += 1

        # Invocations sharing a minute are idle times of zero whole minutes.
        repeats = count[i] - 1
        sum_of_squares += (2.0 * histogram[0] + repeats) * repeats
        histogram[0] += repeats
        total += repeats

        if out_of_bounds <= total and _is_representative(total, sum_of_squares, config):
            pre_warm[i], keep_alive[i] = _histogram_window(histogram, total, config)

    return pre_warm, keep_alive


PAPER_CONFIG: Final = HistogramConfig()


@dataclass(frozen=True, slots=True)
class HybridHistogram:
    """Per-app windows from the percentiles of that app's past idle times."""

    config: HistogramConfig = PAPER_CONFIG

    def __post_init__(self) -> None:
        """Reject values that would send the kernel outside its histogram."""
        c = self.config
        percentiles_ordered = 0 <= c.head_percentile <= c.tail_percentile <= PERCENT
        if (
            c.range_minutes < 1
            or not percentiles_ordered
            or not 0 <= c.margin_percent <= PERCENT
        ):
            raise HistogramConfigError(c)

    @property
    def name(self) -> str:
        """Identifier such as `hybrid-240min`."""
        return f"hybrid-{self.config.range_minutes}min"

    def decide(self, trace: Trace) -> Windows:
        """Emit causal windows: event i sees only its own app's events up to i."""
        histogram = np.zeros(self.config.range_minutes, dtype=np.int64)
        pre_warm, keep_alive = _decide(
            trace.app, trace.minute, trace.count, histogram, self.config
        )
        return Windows(pre_warm=pre_warm, keep_alive=keep_alive)
