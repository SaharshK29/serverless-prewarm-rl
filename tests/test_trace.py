"""The Trace refuses to exist in any state the simulator could misread."""

import numpy as np
import pytest

from prewarm.trace import Invariant, Trace, TraceInvariantError


def make(app: list[int], minute: list[int], count: list[int], horizon: int = 100) -> Trace:
    return Trace(
        app=np.array(app, dtype=np.int32),
        minute=np.array(minute, dtype=np.int32),
        count=np.array(count, dtype=np.int64),
        memory_mb=np.full(max(app) + 1, 128.0),
        horizon=horizon,
    )


def broken_invariant(app: list[int], minute: list[int], count: list[int]) -> Invariant:
    with pytest.raises(TraceInvariantError) as caught:
        _ = make(app=app, minute=minute, count=count)
    return caught.value.invariant


def test_a_well_formed_trace_is_accepted_and_frozen() -> None:
    # Given two apps with sorted, positive, in-range events
    trace = make(app=[0, 0, 1], minute=[0, 5, 2], count=[1, 2, 3])
    # When a caller tries to mutate an event array
    # Then numpy refuses, so no policy can rewrite history mid-run
    with pytest.raises(ValueError, match="read-only"):
        trace.minute[0] = 9


def test_events_out_of_order_within_an_app_are_rejected() -> None:
    # Given an app whose minutes go backwards
    # When the trace is constructed
    # Then ordering is the invariant reported, since idle times would go negative
    assert broken_invariant(app=[0, 0], minute=[5, 3], count=[1, 1]) is Invariant.ORDERED


def test_a_repeated_minute_within_an_app_is_rejected() -> None:
    # Given two events in one minute of one app (should have been summed)
    # When the trace is constructed
    # Then ordering is reported, since a zero idle time is a parsing bug
    assert broken_invariant(app=[0, 0], minute=[4, 4], count=[1, 1]) is Invariant.ORDERED


def test_apps_out_of_order_are_rejected() -> None:
    # Given events not grouped in ascending app order
    # When the trace is constructed
    # Then ordering is reported, since per-app segmentation depends on it
    assert broken_invariant(app=[1, 0], minute=[0, 0], count=[1, 1]) is Invariant.ORDERED


def test_a_zero_count_event_is_rejected() -> None:
    # Given an event recording no invocations
    # When the trace is constructed
    # Then it is rejected, since it would otherwise be scored as a cold start
    assert broken_invariant(app=[0], minute=[0], count=[0]) is Invariant.POSITIVE_COUNT


def test_an_event_at_the_horizon_is_rejected() -> None:
    # Given an event at minute 100 of a 100-minute trace
    # When the trace is constructed
    # Then it is rejected, since the trace has already ended
    assert broken_invariant(app=[0], minute=[100], count=[1]) is Invariant.WITHIN_HORIZON


def test_an_app_with_no_events_is_rejected() -> None:
    # Given memory for three apps but events only for apps 0 and 2
    # When the trace is constructed
    with pytest.raises(TraceInvariantError) as caught:
        _ = Trace(
            app=np.array([0, 2], dtype=np.int32),
            minute=np.array([0, 0], dtype=np.int32),
            count=np.array([1, 1], dtype=np.int64),
            memory_mb=np.full(3, 128.0),
            horizon=100,
        )
    # Then it is rejected, since a silent app would report a 0/0 cold-start rate
    assert caught.value.invariant is Invariant.ALL_APPS_PRESENT


def test_digest_is_stable_and_sensitive_to_content() -> None:
    # Given two identical traces and one differing by a single count
    a = make(app=[0, 0], minute=[0, 5], count=[1, 2])
    b = make(app=[0, 0], minute=[0, 5], count=[1, 2])
    c = make(app=[0, 0], minute=[0, 5], count=[1, 3])
    # When their digests are compared
    # Then equal content hashes equal, and any change is detected
    assert a.digest() == b.digest()
    assert a.digest() != c.digest()


def test_first_keeps_only_events_before_the_cut_and_renumbers_apps() -> None:
    # Given three apps, the middle one active only after minute 50
    trace = Trace(
        app=np.array([0, 0, 1, 2], dtype=np.int32),
        minute=np.array([0, 50, 60, 49], dtype=np.int32),
        count=np.array([1, 2, 3, 4], dtype=np.int64),
        memory_mb=np.array([128.0, 256.0, 512.0]),
        horizon=100,
    )
    # When cut to the first 50 minutes
    cut = trace.first(50)
    # Then minute 50 is excluded, app 1 is gone, and app 2 keeps its own memory
    assert cut.app.tolist() == [0, 1]
    assert cut.minute.tolist() == [0, 49]
    assert cut.count.tolist() == [1, 4]
    assert cut.memory_mb.tolist() == [128.0, 512.0]
    assert cut.horizon == 50


def test_first_beyond_the_horizon_is_the_whole_trace() -> None:
    # Given a 100-minute trace
    trace = make(app=[0], minute=[5], count=[1])
    # When cut to more minutes than it has
    # Then nothing changes, since silence past the data was never observed
    assert trace.first(500) is trace
