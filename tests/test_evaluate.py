"""Held-out evaluation: no leakage from the test period, and sane intervals."""

import math

import numpy as np
import pytest

from prewarm.cost import CostModel
from prewarm.evaluate import (
    LATENCY_VALUATIONS,
    LEARNED_EVICTIONS,
    SHADOW_PRICES,
    compare_held_out,
    compare_pool,
    saving_pct,
)
from prewarm.report import Pricing
from prewarm.trace import Trace
from prewarm.units import Seconds

PRICING = Pricing(
    model=CostModel(
        name="synthetic",
        source_url="https://example.invalid/rate-card",
        usd_per_gib_second=0.0,
        usd_per_request=0.0,
        usd_per_warm_gib_second=0.000004,
        usd_per_cold_start_second=1.0,
    ),
    cold_start_latency=Seconds(0.6),
)


def hourly(n_apps: int, hours: int) -> Trace:
    """Apps that each fire once an hour, at their own minute."""
    minutes = [np.arange(hours) * 60 + a for a in range(n_apps)]
    return Trace(
        app=np.repeat(np.arange(n_apps, dtype=np.int32), hours),
        minute=np.concatenate(minutes).astype(np.int32),
        count=np.ones(n_apps * hours, dtype=np.int64),
        memory_mb=np.full(n_apps, 256.0),
        horizon=hours * 60,
    )


def test_a_uniform_saving_has_a_zero_width_interval() -> None:
    # Given a candidate exactly 20% cheaper on every app
    baseline = np.array([1.0, 5.0, 100.0])
    # When the saving is bootstrapped
    saving = saving_pct(0.8 * baseline, baseline)
    # Then resampling apps cannot change it
    assert (saving.estimate, saving.low, saving.high) == pytest.approx((20.0, 20.0, 20.0))


def test_a_saving_driven_by_one_app_has_a_wide_interval() -> None:
    # Given 20 equal apps, of which a single one becomes free
    baseline = np.ones(20)
    candidate = baseline.copy()
    candidate[0] = 0.0
    # When the saving is bootstrapped
    saving = saving_pct(candidate, baseline)
    # Then 5% is the estimate, but no saving at all stays plausible
    assert saving.estimate == pytest.approx(5.0)
    assert saving.low == pytest.approx(0.0)


def test_the_learned_policy_exploits_perfectly_regular_apps() -> None:
    # Given hourly apps, with the second of two days held out
    comparisons = list(compare_held_out(hourly(n_apps=4, hours=48), 24 * 60, PRICING))
    # When latency is valued at its highest
    learned, *baselines = comparisons[-1].scores
    # Then the learned policy has no cold starts and undercuts every baseline
    assert [c.usd_per_cold_start_second for c in comparisons] == list(LATENCY_VALUATIONS)
    assert learned.policy == "learned"
    assert learned.cold_starts == 0
    assert all(learned.usd < baseline.usd for baseline in baselines)


def test_nothing_is_saved_on_nothing() -> None:
    # Given a baseline with no cost at all
    nothing = np.zeros(3)
    # Then matching it saves 0%, and exceeding it is infinitely worse
    assert saving_pct(nothing, nothing).estimate == 0.0
    assert saving_pct(np.ones(3), nothing).estimate == -math.inf


def test_in_a_tight_pool_the_learned_policy_prewarms_where_keeping_thrashes() -> None:
    # Given four hourly apps of 0.25 GiB in a pool that holds three, day 2 held out
    comparison = compare_pool(hourly(n_apps=4, hours=48), 24 * 60, capacity_gib=0.75)
    scores = {score.policy: score for score in comparison.scores}
    learned, *_, bound = comparison.scores
    # Then the learned policy comes first, the future-reading bound last
    assert learned.policy.endswith(f"+ {comparison.eviction}")
    assert bound.policy.endswith("hindsight (reads the future)")
    assert comparison.shadow_price in SHADOW_PRICES
    assert comparison.eviction in LEARNED_EVICTIONS
    # And it never misses, while keeping every app forever evicts each one before its return
    assert learned.cold_starts == 0
    assert scores["keep forever + LRU"].cold_starts == 4 * 24
    assert scores["keep forever + LRU"].learned_reduction_pct.estimate == 100.0
    assert learned.learned_reduction_pct.estimate == 0.0
