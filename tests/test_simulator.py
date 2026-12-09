"""Replay semantics, checked against hand-computed traces.

Conventions under test (see docs/simulator.md):
- an app's first-ever invocation is cold;
- only the first invocation in an active minute can be cold;
- after an invocation the app is unloaded, reloaded `pre_warm` minutes later,
  and held for `keep_alive` minutes; a gap g is warm iff
  pre_warm <= g <= pre_warm + keep_alive;
- memory is wasted while loaded and idle, truncated at the trace horizon.
"""

import numpy as np
import pytest

from prewarm.policy import FixedKeepAlive, Windows, WindowsDefect, WindowsShapeError
from prewarm.simulator import Scoring, simulate
from prewarm.trace import Trace


def make(app: list[int], minute: list[int], count: list[int], horizon: int = 100) -> Trace:
    return Trace(
        app=np.array(app, dtype=np.int32),
        minute=np.array(minute, dtype=np.int32),
        count=np.array(count, dtype=np.int64),
        memory_mb=np.full(max(app) + 1, 128.0),
        horizon=horizon,
    )


def windows(pre_warm: list[int], keep_alive: list[int]) -> Windows:
    return Windows(
        pre_warm=np.array(pre_warm, dtype=np.int32),
        keep_alive=np.array(keep_alive, dtype=np.int32),
    )


def test_fixed_keep_alive_counts_cold_starts_and_waste_by_hand() -> None:
    # Given one app active at minutes 0, 5, 20 with 3, 1, 2 invocations
    trace = make(app=[0, 0, 0], minute=[0, 5, 20], count=[3, 1, 2])
    # When replayed under a 10-minute keep-alive
    result = simulate(trace, FixedKeepAlive(keep_alive=10).decide(trace))
    # Then minute 0 is cold (first ever), 5 is warm (gap 5), 20 is cold (gap 15),
    # and waste is min(5,10) + min(15,10) + min(80,10) = 25 app-minutes
    assert result.invocations.tolist() == [6]
    assert result.cold_starts.tolist() == [2]
    assert result.wasted_minutes.tolist() == [25]


def test_a_gap_exactly_equal_to_keep_alive_is_warm() -> None:
    # Given invocations exactly 10 minutes apart
    trace = make(app=[0, 0], minute=[0, 10], count=[1, 1])
    # When replayed under a 10-minute keep-alive
    result = simulate(trace, FixedKeepAlive(keep_alive=10).decide(trace))
    # Then only the first-ever invocation is cold
    assert result.cold_starts.tolist() == [1]


def test_a_gap_one_minute_past_keep_alive_is_cold() -> None:
    # Given invocations 11 minutes apart
    trace = make(app=[0, 0], minute=[0, 11], count=[1, 1])
    # When replayed under a 10-minute keep-alive
    result = simulate(trace, FixedKeepAlive(keep_alive=10).decide(trace))
    # Then both are cold
    assert result.cold_starts.tolist() == [2]


def test_pre_warming_hits_misses_early_and_misses_late() -> None:
    # Given gaps of 12 (inside [10, 15]), 8 (before reload) and 20 (after expiry)
    trace = make(app=[0, 0, 0, 0], minute=[0, 12, 20, 40], count=[1, 1, 1, 1])
    # When each decision pre-warms at 10 and holds for 5
    result = simulate(trace, windows(pre_warm=[10] * 4, keep_alive=[5] * 4))
    # Then 0 cold (first), 12 warm, 20 cold (early), 40 cold (late);
    # waste is 2 (loaded 10..12) + 0 (never reloaded) + 5 + 5 (last, horizon far)
    assert result.cold_starts.tolist() == [3]
    assert result.wasted_minutes.tolist() == [12]


def test_app_boundaries_do_not_leak_between_apps() -> None:
    # Given app 0 at minute 0 and app 1 at minute 3
    trace = make(app=[0, 1], minute=[0, 3], count=[1, 1])
    # When replayed under a 10-minute keep-alive
    result = simulate(trace, FixedKeepAlive(keep_alive=10).decide(trace))
    # Then app 1's first invocation is cold despite app 0 being warm at minute 3
    assert result.cold_starts.tolist() == [1, 1]
    assert result.wasted_minutes.tolist() == [10, 10]


def test_waste_is_truncated_at_the_trace_horizon() -> None:
    # Given a last invocation 5 minutes before the trace ends
    trace = make(app=[0], minute=[95], count=[1], horizon=100)
    # When replayed under a 10-minute keep-alive
    result = simulate(trace, FixedKeepAlive(keep_alive=10).decide(trace))
    # Then only the 5 minutes inside the trace are charged
    assert result.wasted_minutes.tolist() == [5]


def test_zero_keep_alive_makes_every_active_minute_cold() -> None:
    # Given consecutive active minutes
    trace = make(app=[0, 0, 0], minute=[0, 1, 2], count=[4, 4, 4])
    # When nothing is ever kept warm
    result = simulate(trace, FixedKeepAlive(keep_alive=0).decide(trace))
    # Then each active minute pays one cold start and nothing is wasted
    assert result.cold_starts.tolist() == [3]
    assert result.wasted_minutes.tolist() == [0]


def test_cold_start_rate_is_cold_starts_over_invocations() -> None:
    # Given the hand-computed trace from the first test
    trace = make(app=[0, 0, 0], minute=[0, 5, 20], count=[3, 1, 2])
    # When replayed under a 10-minute keep-alive
    result = simulate(trace, FixedKeepAlive(keep_alive=10).decide(trace))
    # Then the rate is 2 cold of 6
    assert result.cold_start_rate().tolist() == pytest.approx([2 / 6])


def test_replay_is_deterministic() -> None:
    # Given the same trace and policy
    trace = make(app=[0, 0, 1, 1], minute=[0, 7, 1, 30], count=[2, 1, 5, 1])
    policy = FixedKeepAlive(keep_alive=10)
    # When replayed twice
    first = simulate(trace, policy.decide(trace))
    second = simulate(trace, policy.decide(trace))
    # Then the result digests are identical
    assert first.digest() == second.digest()


def test_different_outcomes_produce_different_digests() -> None:
    # Given one trace under two policies that score it differently
    trace = make(app=[0, 0], minute=[0, 7], count=[1, 1])
    # When both are replayed
    short = simulate(trace, FixedKeepAlive(keep_alive=5).decide(trace))
    long = simulate(trace, FixedKeepAlive(keep_alive=10).decide(trace))
    # Then the digests differ
    assert short.digest() != long.digest()


def test_windows_misaligned_with_the_trace_are_rejected() -> None:
    # Given a three-event trace and windows for only two events
    trace = make(app=[0, 0, 0], minute=[0, 5, 20], count=[1, 1, 1])
    # When replayed
    with pytest.raises(WindowsShapeError) as caught:
        _ = simulate(trace, windows(pre_warm=[0, 0], keep_alive=[10, 10]))
    # Then the mismatch is reported instead of silently broadcasting
    assert caught.value.defect is WindowsDefect.MISALIGNED


def test_negative_windows_are_rejected() -> None:
    # Given a negative keep-alive
    # When the windows are constructed
    with pytest.raises(WindowsShapeError) as caught:
        _ = windows(pre_warm=[0], keep_alive=[-1])
    # Then they are rejected, since negative residency is meaningless
    assert caught.value.defect is WindowsDefect.NEGATIVE


def strict(gap: int, pre_warm: int, keep_alive: int) -> tuple[int, int]:
    """Return (second arrival is cold, waste before it) for one gap under strict rules."""
    trace = make(app=[0, 0], minute=[0, gap], count=[1, 1], horizon=gap + 1)
    result = simulate(trace, windows([pre_warm] * 2, [keep_alive] * 2), Scoring(strict=True))
    # The first arrival is always cold and the last event always wastes 1 minute.
    return int(result.cold_starts.item(0)) - 1, int(result.wasted_minutes.item(0)) - 1


@pytest.mark.parametrize(
    ("gap", "pre_warm", "keep_alive", "expected"),
    [
        (1, 1, 0, (1, 1)),  # the minute-binning exploit: no longer warm, nor free
        (1, 0, 2, (0, 1)),
        (10, 0, 10, (1, 10)),  # could really be 10.9 minutes
        (10, 0, 11, (0, 10)),
        (60, 60, 2, (1, 1)),  # could really arrive at 59.1, before the reload
        (60, 59, 2, (0, 2)),
        (60, 70, 5, (1, 1)),  # arrives before the reload
        (60, 20, 5, (1, 6)),  # arrives after the unload
        (5, 0, 0, (1, 1)),  # never less than the first minute
    ],
)
def test_strict_rules_credit_only_certain_hits(
    gap: int, pre_warm: int, keep_alive: int, expected: tuple[int, int]
) -> None:
    # Given two invocations `gap` minutes apart
    # When replayed under strict rules
    # Then the second is warm only if loaded for all of (gap - 1, gap + 1)
    assert strict(gap, pre_warm, keep_alive) == expected


def test_only_events_from_the_scoring_start_are_charged() -> None:
    # Given an app at minutes 0, 5 and 20, and one seen only at minute 1
    trace = make(app=[0, 0, 0, 1], minute=[0, 5, 20, 1], count=[3, 1, 2, 4])
    # When only minutes from 5 on are scored
    result = simulate(
        trace, FixedKeepAlive(keep_alive=10).decide(trace), Scoring(scored_from=5)
    )
    # Then minute 5 is still warm thanks to minute 0, which itself is free
    assert result.invocations.tolist() == [3, 0]
    assert result.cold_starts.tolist() == [1, 0]
    assert result.wasted_minutes.tolist() == [20, 0]
