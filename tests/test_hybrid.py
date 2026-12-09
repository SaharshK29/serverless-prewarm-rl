"""Hybrid histogram decisions: hand-computed, causal, and equal to a naive reference."""

from typing import TYPE_CHECKING

import numpy as np
import pytest

from prewarm.hybrid import HistogramConfig, HistogramConfigError, HybridHistogram
from prewarm.trace import Trace

if TYPE_CHECKING:
    from numpy.typing import NDArray

STANDARD = (0, 240)


def make(app: list[int], minute: list[int], count: list[int] | None = None) -> Trace:
    return Trace(
        app=np.array(app, dtype=np.int32),
        minute=np.array(minute, dtype=np.int32),
        count=np.array(count or [1] * len(app), dtype=np.int64),
        memory_mb=np.full(max(app) + 1, 128.0),
        horizon=20_000,
    )


def decide(trace: Trace, config: HistogramConfig | None = None) -> list[tuple[int, int]]:
    windows = HybridHistogram(config or HistogramConfig()).decide(trace)
    return [
        (windows.pre_warm.item(i), windows.keep_alive.item(i)) for i in range(len(trace.app))
    ]


def random_trace(seed: int) -> Trace:
    # Six apps at very different rates, so every regime is exercised.
    rng = np.random.default_rng(seed)
    minutes = [np.cumsum(rng.geometric(1 / mean, size=60)) for mean in (1, 3, 20, 90, 200, 300)]
    n = sum(len(m) for m in minutes)
    return Trace(
        app=np.repeat(np.arange(6, dtype=np.int32), 60),
        minute=np.concatenate(minutes).astype(np.int32),
        count=np.where(rng.random(n) < 0.1, rng.integers(2, 6, size=n), 1).astype(np.int64),
        memory_mb=np.full(6, 128.0),
        horizon=100_000,
    )


def reference(trace: Trace, config: HistogramConfig) -> list[tuple[int, int]]:
    """Recompute every decision from scratch out of the app's sorted idle times."""
    decisions: list[tuple[int, int]] = []
    for i in range(len(trace.app)):
        mine = slice(int(np.searchsorted(trace.app, trace.app.item(i))), i + 1)
        gaps = np.diff(trace.minute[mine])
        repeats = int(np.sum(trace.count[mine] - 1))
        inside: NDArray[np.int64] = np.sort(
            np.concatenate([np.zeros(repeats, dtype=np.int64), gaps[gaps < 240]])
        )
        bins = np.bincount(inside, minlength=240)
        n = len(inside)
        outside = int(np.sum(gaps >= 240))
        if n == 0 or outside > n or np.std(bins) / np.mean(bins) < config.cv_threshold:
            decisions.append(STANDARD)
            continue
        # Nearest-rank percentiles, with -(-a // b) as integer ceiling division.
        head = inside.item(max(-(-5 * n // 100), 1) - 1)
        tail = inside.item(-(-99 * n // 100) - 1) + 1
        start = head * 9 // 10
        decisions.append((start, -(-tail * 11 // 10) - start))
    return decisions


def test_an_app_without_history_gets_the_standard_keep_alive() -> None:
    # Given a single invocation, so no idle time has been observed
    trace = make(app=[0], minute=[5])
    # When the policy decides
    # Then it stays loaded for the whole 4-hour range
    assert decide(trace) == [STANDARD]


def test_a_regular_app_is_unloaded_and_reloaded_around_its_period() -> None:
    # Given an app that fires every 60 minutes
    trace = make(app=[0, 0, 0], minute=[0, 60, 120])
    # When the policy decides
    # Then it reloads at floor(0.9 * 60) = 54 and unloads at ceil(1.1 * 61) = 68
    assert decide(trace) == [STANDARD, (54, 14), (54, 14)]


def test_a_margin_landing_on_a_whole_minute_is_not_rounded_past_it() -> None:
    # Given a 49-minute idle time, whose tail edge is 50
    trace = make(app=[0, 0], minute=[0, 49])
    # When the policy decides
    # Then it unloads at exactly 55; in floats ceil(50 * 1.1) would give 56
    assert decide(trace)[1] == (44, 11)


def test_a_head_that_rounds_to_zero_never_unloads() -> None:
    # Given an app that fires every minute
    trace = make(app=[0, 0], minute=[0, 1])
    # When the policy decides
    # Then floor(0.9 * 1) = 0 keeps it loaded, until ceil(1.1 * 2) = 3
    assert decide(trace)[1] == (0, 3)


def test_invocations_sharing_a_minute_count_as_zero_idle_time() -> None:
    # Given two invocations in minute 0 and one an hour later
    trace = make(app=[0, 0], minute=[0, 60], count=[2, 1])
    # When the policy decides
    # Then the zero idle time pins the head at 0, so the app is not unloaded
    assert decide(trace) == [(0, 2), (0, 68)]


def test_mostly_out_of_bounds_idle_times_fall_back_to_standard() -> None:
    # Given idle times of 240 (out of bounds), 60, then 300 (out of bounds)
    trace = make(app=[0] * 4, minute=[0, 240, 300, 600])
    # When the policy decides
    # Then only the 1-in, 1-out event trusts the histogram
    assert decide(trace) == [STANDARD, STANDARD, (54, 14), STANDARD]


def test_a_flat_histogram_is_not_representative() -> None:
    # Given a 4-bin histogram holding one idle time each of 1, 2 and 3 minutes
    trace = make(app=[0] * 4, minute=[0, 1, 3, 6])
    # When the threshold is CV >= 1 (observed CVs: 1.73, 1.0, 0.58)
    decisions = decide(trace, HistogramConfig(range_minutes=4, cv_threshold=1.0))
    # Then the last, flattest histogram reverts to the 4-minute standard
    assert decisions == [(0, 4), (0, 3), (0, 4), (0, 4)]


def test_too_few_observations_fall_back_to_standard() -> None:
    # Given an hourly app and a minimum of two observed idle times
    trace = make(app=[0] * 3, minute=[0, 60, 120])
    # When the policy decides
    # Then the histogram is used only from the second idle time on
    assert decide(trace, HistogramConfig(min_observations=2)) == [STANDARD, STANDARD, (54, 14)]


def test_history_does_not_leak_between_apps() -> None:
    # Given an hourly app followed by an app with one invocation
    trace = make(app=[0, 0, 1], minute=[0, 60, 90])
    # When the policy decides
    # Then the second app starts from no history
    assert decide(trace)[2] == STANDARD


def test_decisions_do_not_depend_on_the_future() -> None:
    # Given a trace and the same trace cut at minute 1500
    full = random_trace(seed=1)
    cut = full.first(1500)
    # When both are decided
    whole = [d for i, d in enumerate(decide(full)) if full.minute.item(i) < 1500]
    # Then every decision before the cut is identical
    assert decide(cut) == whole


@pytest.mark.parametrize("seed", range(5))
def test_the_compiled_kernel_matches_a_naive_reference(seed: int) -> None:
    # Given random apps spanning busy to mostly out of bounds
    trace = random_trace(seed)
    config = HistogramConfig(cv_threshold=3.0)
    # When decided incrementally
    # Then every window equals one recomputed from scratch
    assert decide(trace, config) == reference(trace, config)


@pytest.mark.parametrize(
    "config",
    [
        HistogramConfig(range_minutes=0),
        HistogramConfig(tail_percentile=101),
        HistogramConfig(head_percentile=99, tail_percentile=5),
        HistogramConfig(margin_percent=-1),
    ],
)
def test_a_configuration_the_kernel_cannot_run_is_rejected(config: HistogramConfig) -> None:
    # Given a configuration that would index outside the histogram or invert it
    # When the policy is constructed
    with pytest.raises(HistogramConfigError) as caught:
        _ = HybridHistogram(config)
    # Then it is refused before any compiled code runs
    assert caught.value.config == config
