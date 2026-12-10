"""The learned policy: provably optimal windows, causal decisions, honest fitting."""

import numpy as np
import pytest

from prewarm.cost import CostModel
from prewarm.learned import (
    BIN_EDGES,
    NEVER,
    BreakEven,
    GapPrior,
    LearnedWindows,
    ShadowPriced,
    best_window,
    break_even_minutes,
    keep_value,
)
from prewarm.report import Pricing
from prewarm.trace import Trace
from prewarm.units import Seconds

# One cold start costs $0.60 and an idle GiB-minute $0.06: break-even at 10 minutes.
PRICING = Pricing(
    model=CostModel(
        name="synthetic",
        source_url="https://example.invalid/rate-card",
        usd_per_gib_second=0.0,
        usd_per_request=0.0,
        usd_per_warm_gib_second=0.001,
        usd_per_cold_start_second=1.0,
    ),
    cold_start_latency=Seconds(0.6),
)
NO_PRIOR = np.zeros(NEVER + 1)


def make(app: list[int], minute: list[int]) -> Trace:
    return Trace(
        app=np.array(app, dtype=np.int32),
        minute=np.array(minute, dtype=np.int32),
        count=np.ones(len(app), dtype=np.int64),
        memory_mb=np.full(max(app) + 1, 1024.0),
        horizon=20_000,
    )


def expected_cost(gaps: dict[int, float], window: tuple[int, int], break_even: float) -> float:
    """Expected strict-rules cost of a window, in idle minutes, one gap at a time."""
    reload, unload = max(window[0], 1), window[0] + window[1]
    cost = 0.0
    for gap, chance in gaps.items():
        warm = (reload == 1 or gap > reload) and gap < unload
        idle = 1 + max(min(gap, unload) - reload, 0)
        cost += chance * (idle + (0.0 if warm else break_even))
    return cost


@pytest.mark.parametrize("seed", range(8))
def test_no_window_beats_the_chosen_one(seed: int) -> None:
    # Given a random distribution over gaps of up to 40 minutes
    rng = np.random.default_rng(seed)
    support = rng.choice(np.arange(1, 41), size=5, replace=False)
    chances = rng.dirichlet(np.ones(5))
    gaps = {support.item(i): chances.item(i) for i in range(5)}
    history = np.zeros(NEVER + 1)
    for gap, chance in gaps.items():
        history[gap] = chance
    break_even = float(rng.uniform(1, 40))
    # When the best window is computed
    chosen = best_window(history, NO_PRIOR, 0.0, break_even)
    # Then exhaustive search over every window finds nothing cheaper
    cheapest = min(
        expected_cost(gaps, (start, length), break_even)
        for start in range(45)
        for length in range(45)
    )
    assert expected_cost(gaps, chosen, break_even) == pytest.approx(cheapest)


def test_a_regular_app_is_reloaded_just_before_its_period() -> None:
    # Given an app that has always returned after 60 minutes
    history = np.zeros(NEVER + 1)
    history[60] = 5.0
    # When a cold start is worth 10 idle minutes
    # Then it loads for minutes 59-61, the tightest window certain to catch it
    assert best_window(history, NO_PRIOR, 0.0, 10.0) == (59, 2)


def test_an_app_that_never_returns_is_not_kept_warm() -> None:
    # Given all weight on "never again"
    history = np.zeros(NEVER + 1)
    history[NEVER] = 1.0
    # When the best window is computed
    # Then no warmth is bought
    assert best_window(history, NO_PRIOR, 0.0, 1000.0) == (0, 0)


def test_the_prior_weighs_every_app_equally() -> None:
    # Given a busy app (gaps 1, 1, 1) and a quiet one (gap 30), each then going silent
    prior = GapPrior.fit(make(app=[0, 0, 0, 0, 1, 1], minute=[0, 1, 2, 3, 0, 30]))
    # When the prior is read back
    # Then each app contributes half: 3/4 + 1/4 for the first, 1/2 + 1/2 for the second
    assert prior.probability[1] == pytest.approx(3 / 8)
    assert prior.probability[30] == pytest.approx(1 / 4)
    assert prior.probability[NEVER] == pytest.approx(3 / 8)


def test_gaps_past_a_week_count_as_never() -> None:
    # Given one gap a minute longer than the last bin edge
    trace = make(app=[0, 0], minute=[0, BIN_EDGES.item(-1) + 1])
    # When the prior is fitted
    # Then it lands in the overflow bin instead of outside the array
    assert GapPrior.fit(trace).probability[NEVER] == pytest.approx(1.0)


def test_decisions_do_not_depend_on_the_future() -> None:
    # Given two random apps, and the same trace cut at minute 500
    rng = np.random.default_rng(0)
    minutes = np.concatenate([np.cumsum(rng.integers(1, 30, size=80)) for _ in range(2)])
    full = make(app=[0] * 80 + [1] * 80, minute=[minutes.item(i) for i in range(160)])
    cut = full.first(500)
    policy = LearnedWindows(GapPrior.fit(full), PRICING)
    # When both are decided
    whole, part = policy.decide(full), policy.decide(cut)
    # Then every decision before the cut is identical
    before = full.minute < 500
    assert part.pre_warm.tolist() == whole.pre_warm[before].tolist()
    assert part.keep_alive.tolist() == whole.keep_alive[before].tolist()


def test_break_even_is_the_idle_time_worth_one_cold_start() -> None:
    # Given a 1 GiB app at $0.06 per idle minute and $0.60 per cold start
    trace = make(app=[0], minute=[0])
    # When the break-even policy decides
    windows = BreakEven(PRICING).decide(trace)
    # Then it holds for 10 minutes, plus the one strict rules need to count minute 10
    assert break_even_minutes(trace, PRICING).tolist() == pytest.approx([10.0])
    assert windows.keep_alive.tolist() == [11]


def test_keep_value_is_the_hit_chance_per_loaded_minute() -> None:
    # Given an app certain to return after 5 minutes
    history = np.zeros(NEVER + 1)
    history[5] = 1.0
    # Then a 10-minute keep-alive always hits and holds memory for 10 minutes
    assert keep_value(history, NO_PRIOR, 0.0, 0, 10) == pytest.approx(0.1)
    # And a window that ends before the return, or never loads, is worth nothing
    assert keep_value(history, NO_PRIOR, 0.0, 0, 5) == 0.0
    assert keep_value(history, NO_PRIOR, 0.0, 0, 0) == 0.0


def test_a_shadow_price_acts_as_a_break_even_time_per_gib() -> None:
    # Given 1 GiB apps, where 10 GiB-minutes per cold start means breaking even at 10 minutes
    trace = make([0, 0, 0, 0, 1, 1, 1], [0, 7, 14, 21, 3, 50, 400])
    prior = GapPrior.fit(trace)
    priced = LearnedWindows(prior, PRICING).decide(trace)
    shadow = ShadowPriced(prior, gib_minutes=10.0)
    windows, value = shadow.decide_with_value(trace)
    # Then the windows match the dollar-priced policy, with or without values
    np.testing.assert_array_equal(windows.pre_warm, priced.pre_warm)
    np.testing.assert_array_equal(windows.keep_alive, priced.keep_alive)
    np.testing.assert_array_equal(shadow.decide(trace).keep_alive, priced.keep_alive)
    assert shadow.name == "learned K=10"
    assert np.all((value >= 0.0) & (value <= 1.0))
