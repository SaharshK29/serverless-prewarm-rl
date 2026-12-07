"""Pricing and aggregation of a simulation result, checked by hand."""

import numpy as np
import pytest

from prewarm.cost import CostModel
from prewarm.policy import FixedKeepAlive
from prewarm.report import Pricing, summarize
from prewarm.simulator import simulate
from prewarm.trace import Trace
from prewarm.units import Seconds

PRICING = Pricing(
    model=CostModel(
        name="synthetic",
        source_url="https://example.invalid/rate-card",
        usd_per_gib_second=0.001,
        usd_per_request=0.01,
        usd_per_warm_gib_second=0.0001,
        usd_per_cold_start_second=1.0,
    ),
    cold_start_latency=Seconds(0.5),
)


@pytest.fixture
def trace() -> Trace:
    # App 0: 1 GiB, active at 0, 5, 20 with 3, 1, 2 invocations.
    # App 1: 2 GiB, active once at minute 0.
    return Trace(
        app=np.array([0, 0, 0, 1], dtype=np.int32),
        minute=np.array([0, 5, 20, 0], dtype=np.int32),
        count=np.array([3, 1, 2, 1], dtype=np.int64),
        memory_mb=np.array([1024.0, 2048.0]),
        horizon=100,
    )


def test_summary_totals_invocations_and_cold_starts(trace: Trace) -> None:
    # Given the two-app trace under a 10-minute keep-alive
    result = simulate(trace, FixedKeepAlive(keep_alive=10).decide(trace))
    # When summarized
    summary = summarize(trace, result, PRICING)
    # Then app 0 contributes 6 invocations / 2 cold, app 1 contributes 1 / 1
    assert summary.invocations == 7
    assert summary.cold_starts == 3


def test_waste_is_weighted_by_each_apps_memory(trace: Trace) -> None:
    # Given app 0 wastes 25 minutes at 1 GiB and app 1 wastes 10 at 2 GiB
    result = simulate(trace, FixedKeepAlive(keep_alive=10).decide(trace))
    # When summarized
    summary = summarize(trace, result, PRICING)
    # Then waste is 1*25*60 + 2*10*60 = 2700 GiB-s, priced at $0.0001 each
    assert summary.wasted_gib_seconds == pytest.approx(2700.0)
    assert summary.warm_usd == pytest.approx(0.27)


def test_cold_starts_are_priced_at_the_assumed_latency(trace: Trace) -> None:
    # Given 3 cold starts at 0.5 s each, valued at $1 per second
    result = simulate(trace, FixedKeepAlive(keep_alive=10).decide(trace))
    # When summarized
    summary = summarize(trace, result, PRICING)
    # Then latency costs $1.50 and the total adds the $0.27 warm bill
    assert summary.cold_start_usd == pytest.approx(1.5)
    assert summary.total_usd == pytest.approx(1.77)


def test_cold_start_percentiles_are_taken_over_apps(trace: Trace) -> None:
    # Given per-app cold-start rates of 33.3% and 100%
    result = simulate(trace, FixedKeepAlive(keep_alive=10).decide(trace))
    # When summarized
    summary = summarize(trace, result, PRICING)
    # Then the median app sits halfway between them, not at the pooled 3/7
    by_percentile = dict(summary.cold_start_pct_by_app_percentile)
    assert by_percentile[50] == pytest.approx((100 / 3 + 100) / 2)


def test_equal_memory_waste_and_always_cold_apps_are_reported(trace: Trace) -> None:
    # Given app 0 (2 of 6 cold, 25 wasted minutes) and app 1 (1 of 1 cold, 10)
    result = simulate(trace, FixedKeepAlive(keep_alive=10).decide(trace))
    # When summarized
    summary = summarize(trace, result, PRICING)
    # Then waste ignores memory, and one app of two is always cold
    assert summary.wasted_app_minutes == 35
    assert summary.always_cold_app_pct == pytest.approx(50.0)
