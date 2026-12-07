"""Keep-warm policies and the per-event windows they emit.

After every active minute of an app, a policy chooses two windows, both in
minutes: `pre_warm` (how long to stay unloaded before reloading) and
`keep_alive` (how long to stay loaded after that). This is exactly the
decision space of Shahrad et al. (ATC 2020); a fixed keep-alive is the special
case pre_warm = 0.

Causality is the policy's contract: the decision for event i may use only
events 0..i of the same app. The simulator cannot check this, so every policy's
tests must.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from prewarm.trace import Trace


class WindowsDefect(StrEnum):
    """Ways a set of windows can be unusable."""

    SHAPE = "pre_warm and keep_alive are equal-length vectors"
    NEGATIVE = "windows are non-negative"
    MISALIGNED = "one window per trace event"


class WindowsShapeError(Exception):
    """Windows are malformed or do not align with the trace they score."""

    def __init__(self, defect: WindowsDefect) -> None:
        """Record why the windows were rejected."""
        super().__init__(f"invalid windows: {defect}")
        self.defect: WindowsDefect = defect


@dataclass(frozen=True, slots=True, eq=False)
class Windows:
    """One (pre_warm, keep_alive) decision per trace event, in minutes."""

    pre_warm: NDArray[np.int32]
    keep_alive: NDArray[np.int32]

    def __post_init__(self) -> None:
        """Reject mismatched or negative windows."""
        if self.pre_warm.ndim != 1 or len(self.pre_warm) != len(self.keep_alive):
            raise WindowsShapeError(WindowsDefect.SHAPE)
        if not bool(np.all(self.pre_warm >= 0) and np.all(self.keep_alive >= 0)):
            raise WindowsShapeError(WindowsDefect.NEGATIVE)


class Policy(Protocol):
    """Anything that maps a trace to one decision per event."""

    @property
    def name(self) -> str:
        """Stable identifier used in reports."""
        ...

    def decide(self, trace: Trace) -> Windows:
        """Return causal windows for every event in `trace`."""
        ...


@dataclass(frozen=True, slots=True)
class FixedKeepAlive:
    """Hold every app loaded for a constant time after each invocation.

    `keep_alive=10` is the OpenWhisk default and the comparison floor used
    throughout the keep-alive literature.
    """

    keep_alive: int

    @property
    def name(self) -> str:
        """Identifier such as `fixed-10min`."""
        return f"fixed-{self.keep_alive}min"

    def decide(self, trace: Trace) -> Windows:
        """Emit the same window after every event; trivially causal."""
        n = len(trace.app)
        return Windows(
            pre_warm=np.zeros(n, dtype=np.int32),
            keep_alive=np.full(n, self.keep_alive, dtype=np.int32),
        )
