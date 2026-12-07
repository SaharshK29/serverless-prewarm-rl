"""Vectorized trace replay: cold starts and wasted residency per app.

Semantics, following Shahrad et al. (ATC 2020) and documented in
docs/simulator.md:

- Time is in whole minutes; execution time is taken as zero, the paper's
  conservative assumption, so idle time equals the gap between active minutes.
- An app's first-ever invocation is cold. Within an active minute only the
  first invocation can be cold; the rest find the app already loaded.
- After event i the app unloads, reloads at +pre_warm and stays loaded for
  keep_alive. The next active minute, g minutes later, is warm iff
  pre_warm <= g <= pre_warm + keep_alive.
- Wasted residency is loaded-and-idle time: 0 if the next arrival beats the
  reload, else min(g - pre_warm, keep_alive). After an app's last event, g runs
  to the horizon, so waste is truncated at the end of the trace.

There is no randomness anywhere in replay, so identical inputs give
bit-identical outputs; `digest()` makes that checkable.
"""

import hashlib
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from prewarm.policy import Windows, WindowsDefect, WindowsShapeError
from prewarm.trace import Trace


@dataclass(frozen=True, slots=True, eq=False)
class SimulationResult:
    """Per-app outcome of replaying one policy over one trace."""

    invocations: NDArray[np.int64]
    cold_starts: NDArray[np.int64]
    wasted_minutes: NDArray[np.int64]

    def cold_start_rate(self) -> NDArray[np.float64]:
        """Fraction of each app's invocations that were cold."""
        return self.cold_starts / self.invocations

    def digest(self) -> str:
        """Return a sha256 over every per-app outcome, for replay identity."""
        h = hashlib.sha256()
        for array in (self.invocations, self.cold_starts, self.wasted_minutes):
            h.update(np.ascontiguousarray(array).data)
        return h.hexdigest()


def simulate(trace: Trace, windows: Windows) -> SimulationResult:
    """Replay `trace` under `windows` and score every app."""
    n = len(trace.app)
    if len(windows.pre_warm) != n:
        raise WindowsShapeError(WindowsDefect.MISALIGNED)

    last = np.empty(n, dtype=np.bool_)
    last[:-1] = trace.app[1:] != trace.app[:-1]
    last[-1] = True
    first = np.empty(n, dtype=np.bool_)
    first[0] = True
    first[1:] = last[:-1]

    # Minutes until the same app's next active minute; after its last, to the horizon.
    gap = np.empty(n, dtype=np.int32)
    gap[:-1] = trace.minute[1:] - trace.minute[:-1]
    gap[last] = trace.horizon - trace.minute[last]

    pre_warm, keep_alive = windows.pre_warm, windows.keep_alive
    reloaded = gap >= pre_warm
    warm_next = reloaded & (gap <= pre_warm + keep_alive) & ~last
    wasted = np.where(reloaded, np.minimum(gap - pre_warm, keep_alive), 0)

    cold = np.empty(n, dtype=np.bool_)
    cold[0] = True
    cold[1:] = ~warm_next[:-1]

    starts = np.flatnonzero(first)
    return SimulationResult(
        invocations=np.add.reduceat(trace.count, starts),
        cold_starts=np.add.reduceat(cold.astype(np.int64), starts),
        wasted_minutes=np.add.reduceat(wasted.astype(np.int64), starts),
    )
