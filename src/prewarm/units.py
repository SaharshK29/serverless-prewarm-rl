"""Branded primitives and unit conversions for serverless cost accounting.

Every quantity in this project carries its unit in its type. `Seconds` is not
interchangeable with a raw float, and money is never a bare number. A mistaken
unit here produces a reward function that silently optimises the wrong
objective, which no test would catch.
"""

from typing import Final, NewType

# Money. float64 is deliberate: the simulator aggregates billions of
# sub-microdollar amounts, where Decimal is far slower and no more correct for
# what is explicitly a cost *estimate* rather than a ledger.
Usd = NewType("Usd", float)

Seconds = NewType("Seconds", float)

# Platforms bill memory in binary units and advertise it in decimal ones. We
# keep binary internally and convert only at the boundary.
Mebibytes = NewType("Mebibytes", int)
GibibyteSeconds = NewType("GibibyteSeconds", float)

MEBIBYTES_PER_GIBIBYTE: Final = 1024.0
SECONDS_PER_MINUTE: Final = 60.0
SECONDS_PER_HOUR: Final = 3600.0
MINUTES_PER_DAY: Final = 1440


def gibibyte_seconds(memory: Mebibytes, duration: Seconds) -> GibibyteSeconds:
    """Convert a memory allocation held for a duration into billable GiB-seconds."""
    return GibibyteSeconds(memory / MEBIBYTES_PER_GIBIBYTE * duration)
