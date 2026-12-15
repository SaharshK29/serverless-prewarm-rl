"""Shared-pool replay: exact without contention, hand-checked with it."""

import random

import numpy as np
import pytest

from prewarm.learned import NEVER, GapPrior
from prewarm.policy import Windows, WindowsShapeError
from prewarm.pool import (
    FEATURES,
    FOREVER,
    Eviction,
    Forecast,
    ForecastMissingError,
    next_arrival,
    replay,
)
from prewarm.simulator import Scoring, simulate
from prewarm.trace import Trace

UNLIMITED = 1e12
HISTORY_ONLY = Forecast(GapPrior(probability=np.zeros(NEVER + 1)))


def make(events: list[tuple[int, int]], gib: list[float], horizon: int = 100) -> Trace:
    """A trace from (app, minute) pairs, one invocation each."""
    app, minute = zip(*sorted(set(events)), strict=True)
    return Trace(
        app=np.array(app, dtype=np.int32),
        minute=np.array(minute, dtype=np.int32),
        count=np.ones(len(app), dtype=np.int64),
        memory_mb=np.array(gib) * 1024.0,
        horizon=horizon,
    )


def windows(trace: Trace, keep_alive: int, pre_warm: int = 0) -> Windows:
    n = len(trace.app)
    return Windows(
        pre_warm=np.full(n, pre_warm, dtype=np.int32),
        keep_alive=np.full(n, keep_alive, dtype=np.int32),
    )


def random_trace(seed: int, n_apps: int = 12, horizon: int = 400) -> Trace:
    rng = random.Random(seed)  # noqa: S311
    events = [
        (a, m) for a in range(n_apps) for m in rng.sample(range(horizon), rng.randint(1, 59))
    ]
    return make(events, [rng.uniform(0.1, 2.0) for _ in range(n_apps)], horizon)


@pytest.mark.parametrize(
    "eviction", [Eviction.LRU, Eviction.FORECAST, Eviction.HINDSIGHT, Eviction.POLICY]
)
@pytest.mark.parametrize("seed", range(6))
def test_an_unlimited_pool_reproduces_strict_replay(seed: int, eviction: Eviction) -> None:
    # Given random apps and random windows, some of them pre-warming
    trace = random_trace(seed)
    rng = np.random.default_rng(seed)
    n = len(trace.app)
    chosen = Windows(
        pre_warm=rng.choice([0, 0, 1, 2, 5, 30], size=n).astype(np.int32),
        keep_alive=rng.choice([0, 1, 3, 10, 60, FOREVER], size=n).astype(np.int32),
    )
    # When replayed with memory to spare
    pooled = replay(trace, chosen, UNLIMITED, eviction, forecast=HISTORY_ONLY, scored_from=50)
    alone = simulate(trace, chosen, Scoring(strict=True, scored_from=50))
    # Then every app has exactly the cold starts it has on its own
    np.testing.assert_array_equal(pooled.cold_starts, alone.cold_starts)
    np.testing.assert_array_equal(pooled.invocations, alone.invocations)
    assert pooled.overflow_gib_minutes == 0.0


def test_two_apps_that_do_not_fit_together_thrash() -> None:
    # Given two 1 GiB apps taking turns, kept loaded forever
    trace = make([(0, 0), (1, 1), (0, 2), (1, 3), (0, 4), (1, 5)], [1.0, 1.0])
    forever = windows(trace, FOREVER)
    # Then a 1 GiB pool makes every arrival cold, and a 2 GiB pool only the first two
    assert replay(trace, forever, 1.0, Eviction.LRU).cold_starts.tolist() == [3, 3]
    assert replay(trace, forever, 2.0, Eviction.LRU).cold_starts.tolist() == [1, 1]


# App 2 forces an eviction at minute 3. App 1 is the least recently used, but
# app 0 is needed later (minute 5 against minute 4).
CONTENDED = [(0, 0), (1, 1), (0, 2), (2, 3), (1, 4), (0, 5)]


def test_lru_evicts_the_least_recently_used_app() -> None:
    trace = make(CONTENDED, [1.0, 1.0, 1.0])
    result = replay(trace, windows(trace, FOREVER), 2.0, Eviction.LRU)
    # Minute 3 evicts app 1, so minute 4 is cold and evicts app 0, so minute 5 is cold
    assert result.cold_starts.tolist() == [2, 2, 1]


def test_belady_evicts_the_app_needed_furthest_ahead() -> None:
    trace = make(CONTENDED, [1.0, 1.0, 1.0])
    result = replay(
        trace,
        windows(trace, FOREVER),
        2.0,
        Eviction.PRIORITY,
        priority=next_arrival(trace),
    )
    # Minute 3 evicts app 0 instead, so only its return at minute 5 is cold
    assert result.cold_starts.tolist() == [2, 1, 1]


@pytest.mark.parametrize("seed", range(6))
def test_belady_never_loses_to_lru_with_equal_sizes(seed: int) -> None:
    # Given one arrival per minute and apps of equal size, Belady's rule is optimal
    rng = random.Random(seed)  # noqa: S311
    trace = make([(rng.randrange(8), m) for m in range(300)], [1.0] * 8, horizon=300)
    forever = windows(trace, FOREVER)
    belady = replay(trace, forever, 3.0, Eviction.PRIORITY, priority=next_arrival(trace))
    lru = replay(trace, forever, 3.0, Eviction.LRU)
    assert belady.cold_starts.sum() <= lru.cold_starts.sum()


def test_gdsf_keeps_the_small_frequent_app_over_the_large_one() -> None:
    # Given a 1 GiB app called often and a 2 GiB app called once, in a 3 GiB pool
    events = [(0, m) for m in range(5)] + [(1, 5), (2, 6), (0, 7), (1, 8)]
    trace = make(events, [1.0, 2.0, 1.0])
    forever = windows(trace, FOREVER)
    # When a third app arrives at minute 6, LRU evicts app 0 and GDSF evicts app 1
    lru = replay(trace, forever, 3.0, Eviction.LRU)
    gdsf = replay(trace, forever, 3.0, Eviction.GDSF)
    # Then LRU also loses app 1 to make room for app 0, and GDSF keeps app 0 warm
    assert lru.cold_starts.tolist() == [2, 2, 1]
    assert gdsf.cold_starts.tolist() == [1, 2, 1]


def test_apps_in_use_overflow_for_one_minute_and_are_then_shed() -> None:
    # Given two 1 GiB apps invoked together in a 1 GiB pool
    trace = make([(0, 0), (1, 0), (0, 2), (1, 2)], [1.0, 1.0], horizon=5)
    result = replay(trace, windows(trace, FOREVER), 1.0, Eviction.LRU)
    # Then both load, 1 GiB over for one minute each time, and one is shed after
    assert result.overflow_gib_minutes == pytest.approx(2.0)
    assert result.cold_starts.sum() == 3
    # Residency is counted at each minute's start: 1 GiB in minutes 1 to 4
    assert result.mean_gib == pytest.approx(4.0 / 5)


def test_a_pre_warm_reload_fits_into_free_memory() -> None:
    # Given an app that unloads after its call and reloads 5 minutes later
    trace = make([(0, 0), (0, 7)], [1.0])
    result = replay(trace, windows(trace, keep_alive=10, pre_warm=5), 1.0, Eviction.LRU)
    # Then its return at minute 7 is warm
    assert result.cold_starts.tolist() == [1]


def test_a_pre_warm_reload_does_not_evict_a_more_valuable_app() -> None:
    # Given app 0 that will reload at minute 5, while app 1 fills the pool.
    # Events are ordered by app, then minute: 0@0, 0@7, 1@2.
    trace = make([(0, 0), (1, 2), (0, 7)], [1.0, 1.0])
    pre_warm = Windows(
        pre_warm=np.array([5, 0, 0], dtype=np.int32),
        keep_alive=np.array([10, 0, FOREVER], dtype=np.int32),
    )
    # When app 1 has the higher priority, the reload is skipped and minute 7 is cold
    low_first = np.array([0.0, 0.0, 1.0])
    skipped = replay(trace, pre_warm, 1.0, Eviction.PRIORITY, priority=low_first)
    assert skipped.cold_starts.tolist() == [2, 1]
    # When app 0 has the higher priority, the reload evicts app 1 and minute 7 is warm
    high_first = np.array([2.0, 0.0, 1.0])
    evicted = replay(trace, pre_warm, 1.0, Eviction.PRIORITY, priority=high_first)
    assert evicted.cold_starts.tolist() == [1, 1]


def test_only_events_from_the_scoring_start_are_charged() -> None:
    trace = make([(0, 0), (0, 20), (0, 40)], [1.0])
    result = replay(trace, windows(trace, 0), 1.0, Eviction.LRU, scored_from=20)
    assert result.invocations.tolist() == [2]
    assert result.cold_starts.tolist() == [2]


def test_next_arrival_is_minus_the_next_minute_of_the_same_app() -> None:
    trace = make([(0, 3), (0, 9), (1, 4)], [1.0, 1.0])
    priority = next_arrival(trace)
    assert priority[0] == -9.0
    # An app's last event looks infinitely far ahead
    assert priority[1] == priority[2] < -1e9


def test_priority_eviction_requires_one_priority_per_event() -> None:
    trace = make([(0, 0), (0, 1)], [1.0])
    with pytest.raises(WindowsShapeError):
        _ = replay(trace, windows(trace, 1), 1.0, Eviction.PRIORITY)
    with pytest.raises(WindowsShapeError):
        _ = replay(trace, windows(trace, 1), 1.0, Eviction.PRIORITY, priority=np.zeros(1))


def test_windows_misaligned_with_the_trace_are_rejected() -> None:
    trace = make([(0, 0), (0, 1)], [1.0])
    with pytest.raises(WindowsShapeError):
        _ = replay(trace, windows(make([(0, 0)], [1.0]), 1), 1.0, Eviction.LRU)


# App 0 is called every 2 minutes and app 1 every 20; both last at minute 40.
# One-off app 2 then needs room at minute 41 in a pool that holds two.
RHYTHMS = [(0, m) for m in range(0, 45, 2)] + [(1, 0), (1, 20), (1, 40), (1, 60), (2, 41)]


def test_forecast_evicts_the_app_predicted_to_return_last() -> None:
    trace = make(RHYTHMS, [1.0, 1.0, 1.0], horizon=70)
    forever = windows(trace, FOREVER)
    forecast = replay(trace, forever, 2.0, Eviction.FORECAST, forecast=HISTORY_ONLY)
    lru = replay(trace, forever, 2.0, Eviction.LRU)
    # Forecast evicts app 1, due back in 19 minutes, so app 0 stays warm
    assert forecast.cold_starts.tolist() == [1, 2, 1]
    # LRU sees a tie, evicts app 0, and loses it again at minute 42
    assert lru.cold_starts.tolist() == [2, 2, 1]


def test_hindsight_matches_belady_when_sizes_are_equal() -> None:
    trace = make(CONTENDED, [1.0, 1.0, 1.0])
    result = replay(trace, windows(trace, FOREVER), 2.0, Eviction.HINDSIGHT)
    assert result.cold_starts.tolist() == [2, 1, 1]


def test_hindsight_weighs_time_to_return_by_size() -> None:
    # Given a 2 GiB app back in 2 minutes and a 1 GiB app back in 3, in a 3 GiB pool
    trace = make([(0, 0), (1, 1), (2, 2), (0, 4), (1, 5)], [2.0, 1.0, 1.0])
    result = replay(trace, windows(trace, FOREVER), 3.0, Eviction.HINDSIGHT)
    # At minute 2, evicting app 0 frees 2 GiB for 2 minutes, more than app 1 frees
    assert result.cold_starts.tolist() == [2, 1, 1]
    belady = replay(
        trace, windows(trace, FOREVER), 3.0, Eviction.PRIORITY, priority=next_arrival(trace)
    )
    assert belady.cold_starts.tolist() == [1, 2, 1]


def test_forecast_eviction_requires_a_forecast() -> None:
    trace = make([(0, 0), (0, 1)], [1.0])
    with pytest.raises(ForecastMissingError):
        _ = replay(trace, windows(trace, 1), 1.0, Eviction.FORECAST)


@pytest.mark.parametrize("seed", range(4))
def test_policy_with_forecast_weights_evicts_as_forecast_does(seed: int) -> None:
    # Given random apps of random sizes, competing for a third of their memory
    trace = random_trace(seed)
    chosen = windows(trace, FOREVER)
    capacity = float(trace.memory_mb.sum()) / 1024.0 / 3.0
    forecast = replay(trace, chosen, capacity, Eviction.FORECAST, forecast=HISTORY_ONLY)
    policy = replay(trace, chosen, capacity, Eviction.POLICY, forecast=HISTORY_ONLY)
    # Then the default weights, which score log minutes plus log GiB, rank the same way
    np.testing.assert_array_equal(policy.cold_starts, forecast.cold_starts)


def test_policy_weights_change_which_app_is_evicted() -> None:
    # Given the rhythms above, a policy that prefers to evict the app idle longest
    trace = make(RHYTHMS, [1.0, 1.0, 1.0], horizon=70)
    idle_first = [0.0] * len(FEATURES)
    idle_first[4] = -1.0
    policy = Forecast(HISTORY_ONLY.prior, weights=tuple(idle_first))
    result = replay(trace, windows(trace, FOREVER), 2.0, Eviction.POLICY, forecast=policy)
    # Then at minute 41 apps 0 and 1 tie on idleness, the lower index goes, and returns cold
    assert result.cold_starts.tolist() == [2, 2, 1]


def test_policy_needs_one_weight_per_feature() -> None:
    trace = make([(0, 0), (0, 1)], [1.0])
    short = Forecast(HISTORY_ONLY.prior, weights=(1.0,))
    with pytest.raises(WindowsShapeError):
        _ = replay(trace, windows(trace, 1), 1.0, Eviction.POLICY, forecast=short)
