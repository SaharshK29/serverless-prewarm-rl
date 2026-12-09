"""Reduce a per-app simulation result to the numbers a report quotes.

Cold-start rates are reported as a distribution over apps, not one pooled
rate, because that is how Shahrad et al. (ATC 2020) report them: their
headline is the cold-start percentage of the 75th-percentile app. A pooled
rate would be dominated by the handful of apps that fire every minute.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np

from prewarm.cost import CostModel
from prewarm.simulator import SimulationResult
from prewarm.trace import Trace
from prewarm.units import MEBIBYTES_PER_GIBIBYTE, SECONDS_PER_MINUTE, Seconds, Usd

APP_PERCENTILES: Final = (25, 50, 75, 90, 99)


@dataclass(frozen=True, slots=True)
class Pricing:
    """A rate card plus the latency each cold start is assumed to add."""

    model: CostModel
    cold_start_latency: Seconds


@dataclass(frozen=True, slots=True)
class Summary:
    """Headline outcome of one policy on one trace."""

    n_apps: int
    invocations: int
    cold_starts: int
    cold_start_pct_by_app_percentile: tuple[tuple[int, float], ...]
    always_cold_app_pct: float
    wasted_app_minutes: int
    wasted_gib_seconds: float
    warm_usd: Usd
    cold_start_usd: Usd
    result_digest: str

    @property
    def total_usd(self) -> Usd:
        """Keep-warm spend plus the notional cost of cold-start latency."""
        return Usd(self.warm_usd + self.cold_start_usd)


def summarize(trace: Trace, result: SimulationResult, pricing: Pricing) -> Summary:
    """Price and aggregate a simulation result."""
    cold_pct = result.cold_start_rate() * 100.0
    wasted_seconds = result.wasted_minutes * SECONDS_PER_MINUTE
    gib_seconds = float(np.sum(trace.memory_mb / MEBIBYTES_PER_GIBIBYTE * wasted_seconds))
    cold_starts = int(np.sum(result.cold_starts))
    always_cold = int(np.count_nonzero(result.cold_starts >= result.invocations))
    return Summary(
        n_apps=trace.n_apps,
        invocations=int(np.sum(result.invocations)),
        cold_starts=cold_starts,
        cold_start_pct_by_app_percentile=tuple(
            (p, float(np.percentile(cold_pct, p))) for p in APP_PERCENTILES
        ),
        always_cold_app_pct=100.0 * always_cold / trace.n_apps,
        wasted_app_minutes=int(np.sum(result.wasted_minutes)),
        wasted_gib_seconds=gib_seconds,
        warm_usd=Usd(gib_seconds * pricing.model.usd_per_warm_gib_second),
        cold_start_usd=Usd(
            cold_starts * pricing.model.cold_start_cost(pricing.cold_start_latency)
        ),
        result_digest=result.digest(),
    )
