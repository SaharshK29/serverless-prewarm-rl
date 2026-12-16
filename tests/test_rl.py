"""Evolution strategies for eviction: sampling, training and held-out scoring."""

import random

import numpy as np
import pytest

from prewarm.evaluate import compare_rl
from prewarm.learned import GapPrior, ShadowPriced
from prewarm.pool import FEATURES, FORECAST_WEIGHTS
from prewarm.rl import (
    EXPONENTS,
    TrainedPolicy,
    TrainingConfig,
    exponent_weights,
    sample_apps,
    train_eviction,
    tune_exponent,
)
from prewarm.trace import Trace
from prewarm.units import MINUTES_PER_DAY

QUICK = TrainingConfig(app_fraction=1.0, iterations=2, pairs=2, workers=2)


def busy(days: int = 3, n_apps: int = 12) -> Trace:
    """Apps on assorted periods, with some random calls, competing for memory."""
    rng = random.Random(7)  # noqa: S311
    horizon = days * MINUTES_PER_DAY
    events: set[tuple[int, int]] = set()
    for a in range(n_apps):
        period = (2, 5, 13, 31, 60, 180)[a % 6]
        events |= {(a, m) for m in range(a % period, horizon, period)}
        events |= {(a, rng.randrange(horizon)) for _ in range(40)}
    ordered = sorted(events)
    return Trace(
        app=np.array([a for a, _ in ordered], dtype=np.int32),
        minute=np.array([m for _, m in ordered], dtype=np.int32),
        count=np.ones(len(ordered), dtype=np.int64),
        memory_mb=np.array([rng.uniform(128.0, 1024.0) for _ in range(n_apps)]),
        horizon=horizon,
    )


def test_sampling_every_app_changes_nothing() -> None:
    trace = busy()
    sample = sample_apps(trace, 1.0, seed=0)
    np.testing.assert_array_equal(sample.app, trace.app)
    np.testing.assert_array_equal(sample.minute, trace.minute)
    np.testing.assert_array_equal(sample.memory_mb, trace.memory_mb)


def test_a_sample_keeps_whole_apps_and_renumbers_them() -> None:
    # Given half of the apps
    trace = busy()
    sample = sample_apps(trace, 0.5, seed=3)
    # Then the apps are numbered 0..k-1, and each has every event it had before
    assert 0 < sample.n_apps < trace.n_apps
    np.testing.assert_array_equal(np.unique(sample.app), np.arange(sample.n_apps))
    # Sizes are distinct, so they identify the kept apps
    kept = np.isin(trace.memory_mb, sample.memory_mb)
    np.testing.assert_array_equal(np.bincount(sample.app), np.bincount(trace.app)[kept])


def test_a_sample_is_never_empty() -> None:
    sample = sample_apps(busy(), 0.0, seed=0)
    assert sample.n_apps == 1


@pytest.fixture(scope="module")
def trained_twice() -> tuple[TrainedPolicy, TrainedPolicy]:
    trace = busy()
    prior = GapPrior.fit(trace)
    windows = ShadowPriced(prior, 3.0)
    return (
        train_eviction(trace, windows, 2.0, prior, QUICK),
        train_eviction(trace, windows, 2.0, prior, QUICK),
    )


def test_training_keeps_the_best_policy_it_tried(
    trained_twice: tuple[TrainedPolicy, TrainedPolicy],
) -> None:
    first, second = trained_twice
    assert first == second, "training is deterministic"
    assert len(first.weights) == len(FEATURES)
    assert float(np.linalg.norm(first.weights)) == pytest.approx(1.0)
    assert first.best <= first.start
    assert [step.iteration for step in first.steps] == [1, 2]
    bests = [step.best for step in first.steps]
    assert bests == sorted(bests, reverse=True)
    assert bests[-1] == first.best


def test_an_exponent_scales_only_the_predicted_minutes() -> None:
    assert exponent_weights(1.0) == FORECAST_WEIGHTS
    halved = dict(zip(FEATURES, exponent_weights(0.5), strict=True))
    assert halved.pop("log predicted minutes to next call, 75th percentile") == -0.5
    assert halved.pop("log GiB") == -1.0
    assert not any(halved.values())


def test_the_exponent_is_tuned_on_the_replay_the_policy_trains_on(
    trained_twice: tuple[TrainedPolicy, TrainedPolicy],
) -> None:
    trace = busy()
    prior = GapPrior.fit(trace)
    tuned = tune_exponent(trace, ShadowPriced(prior, 3.0), 2.0, prior, QUICK)
    tried = dict(tuned.tried)
    assert tuple(tried) == EXPONENTS
    # Exponent 1 is forecast eviction, where training starts
    assert tried[1.0] == trained_twice[0].start
    assert tried[tuned.exponent] == min(tried.values())


def test_the_trained_policy_is_scored_against_exponent_forecast_and_hindsight() -> None:
    trace = busy()
    trained, tuned, comparison = compare_rl(
        trace, 2 * MINUTES_PER_DAY, 2.0, shadow_price=3.0, config=QUICK
    )
    policy, exponent, forecast, hindsight = comparison.scores
    assert policy.policy.endswith("+ RL policy")
    assert exponent.policy.endswith(f"+ exponent {tuned.exponent:g}")
    assert forecast.policy.endswith("+ forecast")
    assert hindsight.policy.endswith("hindsight (reads the future)")
    assert policy.learned_reduction_pct.estimate == 0.0
    assert len(trained.weights) == len(FEATURES)
