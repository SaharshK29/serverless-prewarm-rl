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

Those are the paper's rules. Minute binning makes them exploitable: an app that
fires every minute could unload, reload at minute 1, and score as always warm
with nothing wasted. `Scoring(strict=True)` removes that free lunch by
crediting only what is certain at minute resolution, for every policy alike:

- an app stays loaded for at least 1 minute after each active minute, so
  invocations sharing a minute really do find it loaded;
- a gap of g minutes can be anything in (g - 1, g + 1), so it is warm only if
  the app is loaded for that whole interval.

There is no randomness anywhere in replay, so identical inputs give
bit-identical outputs; `digest()` makes that checkable.
"""

import hashlib
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from prewarm.policy import Windows, WindowsDefect, WindowsShapeError
from prewarm.trace import Trace


@dataclass(frozen=True, slots=True)
class Scoring:
    """Which replay rules apply, and from which minute outcomes are counted.

    Events before `scored_from` still shape every policy's history. They are
    just not charged, which is what makes a held-out week possible.
    """

    strict: bool = False
    scored_from: int = 0


PAPER_SCORING: Final = Scoring()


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


def _paper_rules(
    gap: NDArray[np.int32], windows: Windows
) -> tuple[NDArray[np.bool_], NDArray[np.int32]]:
    """Return (next arrival is warm, wasted minutes) per event, as the paper counts."""
    pre_warm, keep_alive = windows.pre_warm, windows.keep_alive
    reloaded = gap >= pre_warm
    warm = reloaded & (gap <= pre_warm + keep_alive)
    return warm, np.where(reloaded, np.minimum(gap - pre_warm, keep_alive), 0)


def _strict_rules(
    gap: NDArray[np.int32], windows: Windows
) -> tuple[NDArray[np.bool_], NDArray[np.int32]]:
    """Return the same pair, crediting only what is certain at minute resolution."""
    reload = np.maximum(windows.pre_warm, 1)
    unload = windows.pre_warm + windows.keep_alive
    # A reload by minute 1 meets the mandatory first minute, so there is no gap in cover.
    covered = (gap > reload) | (reload <= 1)
    warm = covered & (gap < unload)
    return warm, 1 + np.maximum(np.minimum(gap, unload) - reload, 0)


def simulate(
    trace: Trace, windows: Windows, scoring: Scoring = PAPER_SCORING
) -> SimulationResult:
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

    rules = _strict_rules if scoring.strict else _paper_rules
    warm_next, wasted = rules(gap, windows)

    cold = np.empty(n, dtype=np.bool_)
    cold[0] = True
    cold[1:] = ~warm_next[:-1] | last[:-1]

    scored = trace.minute >= scoring.scored_from
    starts = np.flatnonzero(first)
    return SimulationResult(
        invocations=np.add.reduceat(trace.count * scored, starts),
        cold_starts=np.add.reduceat((cold & scored).astype(np.int64), starts),
        wasted_minutes=np.add.reduceat(wasted.astype(np.int64) * scored, starts),
    )
