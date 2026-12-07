"""Behaviour of the cost model that every policy is scored against."""

import pytest
from pydantic import ValidationError

from prewarm.cost import CostModel
from prewarm.units import SECONDS_PER_HOUR, Mebibytes, Seconds

# Deliberately round synthetic prices, not a real rate card: these exist so the
# arithmetic is checkable by hand. Real profiles live in profiles/ with sources.
PROFILE = CostModel(
    name="synthetic",
    source_url="https://example.invalid/rate-card",
    usd_per_gib_second=0.001,
    usd_per_request=0.01,
    usd_per_warm_gib_second=0.0001,
    usd_per_cold_start_second=1.0,
)

ONE_GIB = Mebibytes(1024)
HALF_GIB = Mebibytes(512)
ONE_HOUR = Seconds(SECONDS_PER_HOUR)


def test_warm_cost_prices_a_full_idle_hour() -> None:
    # Given a 1 GiB instance held warm for an hour at $0.0001 per GiB-second
    # When the warm cost is computed
    actual = PROFILE.warm_cost(ONE_GIB, ONE_HOUR)
    # Then it is 1 GiB * 3600 s * 0.0001 = $0.36
    assert actual == pytest.approx(0.36)


def test_warm_cost_halves_when_memory_halves() -> None:
    # Given the same idle hour at half the memory
    # When both warm costs are computed
    full = PROFILE.warm_cost(ONE_GIB, ONE_HOUR)
    half = PROFILE.warm_cost(HALF_GIB, ONE_HOUR)
    # Then cost scales linearly with the memory reservation
    assert half == pytest.approx(full / 2)


def test_invocation_cost_adds_flat_fee_to_metered_compute() -> None:
    # Given a 100 ms request on a 1 GiB instance
    # When the invocation cost is computed
    actual = PROFILE.invocation_cost(ONE_GIB, Seconds(0.1))
    # Then it is the $0.01 request fee plus 0.1 GiB-s of compute at $0.001
    assert actual == pytest.approx(0.0101)


def test_invocation_cost_is_the_flat_fee_for_an_instant_request() -> None:
    # Given a request that consumes no measurable compute
    # When the invocation cost is computed
    actual = PROFILE.invocation_cost(ONE_GIB, Seconds(0.0))
    # Then only the flat per-request fee is charged
    assert actual == pytest.approx(0.01)


def test_cold_start_cost_scales_with_added_latency() -> None:
    # Given a cold start that adds 250 ms of user-visible latency
    # When the penalty is computed at $1.00 per cold-start second
    actual = PROFILE.cold_start_cost(Seconds(0.25))
    # Then the operator is charged $0.25 of notional latency cost
    assert actual == pytest.approx(0.25)


def test_profile_rejects_a_negative_price() -> None:
    # Given a rate card whose keep-warm price is negative
    priced = PROFILE.model_dump() | {"usd_per_warm_gib_second": -1.0}
    # When it is validated
    # Then it is rejected, rather than paying the operator to sit idle
    with pytest.raises(ValidationError):
        _ = CostModel.model_validate(priced)


def test_profile_rejects_an_unknown_field() -> None:
    # Given a rate card carrying a price the model does not understand
    priced = PROFILE.model_dump() | {"usd_per_gigabyte_hour": 1.0}
    # When it is validated
    # Then it is rejected, so a typo in a profile cannot be silently ignored
    with pytest.raises(ValidationError):
        _ = CostModel.model_validate(priced)


def test_profile_requires_a_source_for_its_prices() -> None:
    # Given a rate card with no provenance
    priced = PROFILE.model_dump() | {"source_url": ""}
    # When it is validated
    # Then it is rejected, because an unsourced price is not a price
    with pytest.raises(ValidationError):
        _ = CostModel.model_validate(priced)


def test_profile_is_immutable() -> None:
    # Given a validated profile
    # When a price is reassigned
    # Then the model refuses, so a run cannot change its own cost basis midway
    with pytest.raises(ValidationError):
        PROFILE.usd_per_request = 0.02
