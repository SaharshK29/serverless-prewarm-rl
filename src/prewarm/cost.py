"""The cost model that both baselines and learned policies are scored against.

This module is the project's single source of economic truth. A policy is only
better than another if it is cheaper under a `CostModel`, so every number in a
profile must be traceable to a published rate card -- which is why
`source_url` is a required field rather than documentation.
"""

from typing import Annotated, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from prewarm.units import Mebibytes, Seconds, Usd, gibibyte_seconds

NonNegativeUsd = Annotated[float, Field(ge=0.0)]
NonEmptyStr = Annotated[str, Field(min_length=1)]


class CostModel(BaseModel):
    """Platform prices plus the operator's valuation of user-visible latency.

    The `usd_per_*` price fields are vendor facts, sourced from `source_url`.
    `usd_per_cold_start_second` is not a vendor price: it is the operator's own
    valuation of latency, and it is the single knob that decides how
    aggressively any policy should trade money for warmth. Making it explicit
    keeps that judgement out of the policy and in the configuration.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    name: NonEmptyStr
    source_url: NonEmptyStr

    usd_per_gib_second: NonNegativeUsd
    """Metered compute while a request is actually executing."""

    usd_per_request: NonNegativeUsd
    """Flat per-invocation fee, independent of duration."""

    usd_per_warm_gib_second: NonNegativeUsd
    """Price of memory held by an idle, pre-warmed instance."""

    usd_per_cold_start_second: NonNegativeUsd
    """Operator-chosen penalty for each second of cold-start latency."""

    def warm_cost(self, memory: Mebibytes, duration: Seconds) -> Usd:
        """Return the cost of holding one idle instance warm for `duration`."""
        return Usd(gibibyte_seconds(memory, duration) * self.usd_per_warm_gib_second)

    def invocation_cost(self, memory: Mebibytes, billed: Seconds) -> Usd:
        """Return the cost of serving one request: flat fee plus metered compute."""
        compute = gibibyte_seconds(memory, billed) * self.usd_per_gib_second
        return Usd(self.usd_per_request + compute)

    def cold_start_cost(self, added_latency: Seconds) -> Usd:
        """Return the penalty charged for the extra latency a cold start inflicts."""
        return Usd(added_latency * self.usd_per_cold_start_second)
