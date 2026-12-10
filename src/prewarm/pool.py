"""Replay with one shared memory pool, where keeping one app warm can evict another.

`simulate` scores every app on its own, as if memory were unlimited. Here all
apps share `capacity_gib`. Each app follows its policy's windows, and a load
that does not fit evicts loaded apps chosen by an eviction rule. Semantics:

- The strict rules of `prewarm.simulator`. With unlimited capacity this replay
  gives exactly the cold starts of `simulate(..., Scoring(strict=True))`.
- Within a minute, every arrival is scored before any load or eviction, and an
  app invoked this minute is never evicted this minute. If the apps in use
  alone exceed the pool, they load anyway, the excess is reported as
  overflow, and the pool is shrunk back to capacity when the minute ends. No
  invocation is ever refused.
- A scheduled reload is a prediction, not a request: it evicts only apps of
  lower priority, and is skipped if it still does not fit.
- An evicted app reloads only on its next arrival or its next scheduled reload.

Arrivals do not react to what is loaded, so replay is still exact. But one
app's window now changes another's outcome, so per-app costs no longer add up
independently, and the policy is a coordinated control problem.
"""

import heapq
from dataclasses import dataclass
from enum import IntEnum
from typing import Final

import numpy as np
from numba import njit
from numpy.typing import NDArray

from prewarm.arrays import FloatVector, IntVector, Vector
from prewarm.policy import Windows, WindowsDefect, WindowsShapeError
from prewarm.trace import Trace
from prewarm.units import MEBIBYTES_PER_GIBIBYTE

FOREVER: Final = 1 << 30
"""A keep-alive at least this long never expires."""

# Compiled code compares plain ints.
_LRU: Final = 0
_GDSF: Final = 1
_PRIORITY: Final = 2


class Eviction(IntEnum):
    """Which loaded app makes room: always the one of lowest priority."""

    LRU = _LRU
    """Priority is the minute of the last invocation."""
    GDSF = _GDSF
    """Greedy-Dual-Size-Frequency, as in FaasCache (Fuerst & Sharma, ASPLOS 2021).

    Priority is clock + invocations since loaded / GiB; the clock rises to each
    evicted priority, so apps idle since long ago fall behind.
    """
    PRIORITY = _PRIORITY
    """Priority is given per event, fixed until the app's next invocation."""


@dataclass(frozen=True, slots=True, eq=False)
class PoolResult:
    """Outcome of replaying one policy against one shared pool."""

    invocations: NDArray[np.int64]
    """Per app, counted from `scored_from`."""
    cold_starts: NDArray[np.int64]
    """Per app, counted from `scored_from`."""
    mean_gib: float
    """Average memory in the pool over the whole trace."""
    overflow_gib_minutes: float
    """GiB above capacity at each minute's peak, which only apps in use can
    force, summed over minutes."""


# Coverage cannot trace compiled code; tests/test_pool.py checks behaviour.
@njit
def _filled(size: int, value: float) -> FloatVector:  # pragma: no cover
    """Return a new float array, typed as compiled kernels see it."""
    return np.full(size, value)


@njit
def _set(tree: FloatVector, leaves: int, app: int, value: float) -> None:  # pragma: no cover
    """Set an app's priority in the min-tree and repair its ancestors."""
    k = app + leaves
    tree[k] = value
    k >>= 1
    while k:
        tree[k] = min(tree[2 * k], tree[2 * k + 1])
        k >>= 1


@njit
def _lowest(tree: FloatVector, leaves: int) -> int:  # pragma: no cover
    """Return the app of lowest priority."""
    k = 1
    while k < leaves:
        k = 2 * k if tree[2 * k] <= tree[2 * k + 1] else 2 * k + 1
    return k - leaves


@njit
def _evict_lowest(
    tree: FloatVector,
    leaves: int,
    loaded: Vector[bool],
    version: IntVector,
    frequency: FloatVector,
) -> tuple[int, float]:  # pragma: no cover
    """Unload the evictable app of lowest priority; return it and its priority."""
    b = _lowest(tree, leaves)
    priority = tree[leaves + b]
    loaded[b] = False
    version[b] += 1
    frequency[b] = 0.0
    _set(tree, leaves, b, np.inf)
    return b, priority


@njit
def _replay(  # noqa: C901, PLR0912, PLR0913, PLR0915, PLR0917
    order: IntVector,
    app: IntVector,
    minute: IntVector,
    count: IntVector,
    gib: FloatVector,
    pre_warm: IntVector,
    keep_alive: IntVector,
    priority: FloatVector,
    eviction: int,
    capacity: float,
    horizon: int,
    scored_from: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64], float, float]:  # pragma: no cover
    """Event-driven replay, one minute at a time; `order` sorts events by minute."""
    n_apps = len(gib)
    leaves = 1
    while leaves < n_apps:
        leaves *= 2
    # Loaded apps that may be evicted hold their priority here; the rest hold inf.
    tree = _filled(2 * leaves, np.inf)
    loaded = np.zeros(n_apps, dtype=np.bool_)
    loaded_at = np.zeros(n_apps, dtype=np.int64)
    # Each new decision bumps the app's version, cancelling its pending timers.
    version = np.zeros(n_apps, dtype=np.int64)
    current = _filled(n_apps, 0.0)
    frequency = np.zeros(n_apps)
    reload_keep = np.zeros(n_apps, dtype=np.int64)
    invocations = np.zeros(n_apps, dtype=np.int64)
    cold = np.zeros(n_apps, dtype=np.int64)
    # Timers are (minute, app, version); the seed entries only fix the element type.
    unloads = [(0, 0, 0)]
    reloads = [(0, 0, 0)]
    unloads.clear()
    reloads.clear()
    used = clock = gib_minutes = overflow = 0.0
    j = 0
    for t in range(horizon):
        gib_minutes += used
        while len(unloads) > 0 and unloads[0][0] <= t:
            _due, a, v = heapq.heappop(unloads)
            if v == version[a] and loaded[a]:
                loaded[a] = False
                used -= gib[a]
                _set(tree, leaves, a, np.inf)

        first = j
        while j < len(order) and minute[order[j]] == t:
            i = order[j]
            a = app[i]
            _set(tree, leaves, a, np.inf)
            if t >= scored_from:
                invocations[a] += count[i]
                if not (loaded[a] and loaded_at[a] < t):
                    cold[a] += 1
            j += 1

        for q in range(first, j):
            i = order[q]
            a = app[i]
            if not loaded[a]:
                while used + gib[a] > capacity and tree[1] < np.inf:
                    b, lowest = _evict_lowest(tree, leaves, loaded, version, frequency)
                    used -= gib[b]
                    if eviction == _GDSF:
                        clock = lowest
                loaded[a] = True
                used += gib[a]
                loaded_at[a] = t
            version[a] += 1
            wait, keep = pre_warm[i], keep_alive[i]
            if wait <= 1:
                if keep < FOREVER:
                    heapq.heappush(unloads, (t + max(wait + keep, 1), a, version[a]))
            else:
                heapq.heappush(unloads, (t + 1, a, version[a]))
                heapq.heappush(reloads, (t + wait, a, version[a]))
                reload_keep[a] = keep
            if eviction == _LRU:
                current[a] = t
            elif eviction == _GDSF:
                frequency[a] += count[i]
                current[a] = clock + frequency[a] / gib[a]
            else:
                current[a] = priority[i]

        # Apps in use may exceed the pool for this minute only, then become evictable.
        overflow += max(used - capacity, 0.0)
        for q in range(first, j):
            a = app[order[q]]
            _set(tree, leaves, a, current[a])
        while used > capacity and tree[1] < np.inf:
            b, lowest = _evict_lowest(tree, leaves, loaded, version, frequency)
            used -= gib[b]
            if eviction == _GDSF:
                clock = lowest

        while len(reloads) > 0 and reloads[0][0] <= t:
            _due, a, v = heapq.heappop(reloads)
            if v != version[a] or loaded[a]:
                continue
            while used + gib[a] > capacity and tree[1] < current[a]:
                b, lowest = _evict_lowest(tree, leaves, loaded, version, frequency)
                used -= gib[b]
                if eviction == _GDSF:
                    clock = lowest
            if used + gib[a] <= capacity:
                loaded[a] = True
                used += gib[a]
                loaded_at[a] = t
                _set(tree, leaves, a, current[a])
                if reload_keep[a] < FOREVER:
                    heapq.heappush(unloads, (t + reload_keep[a], a, version[a]))
    return invocations, cold, gib_minutes, overflow


def replay(  # noqa: PLR0913
    trace: Trace,
    windows: Windows,
    capacity_gib: float,
    eviction: Eviction,
    *,
    priority: NDArray[np.float64] | None = None,
    scored_from: int = 0,
) -> PoolResult:
    """Replay `trace` under `windows` with every app sharing `capacity_gib`.

    `priority` gives one value per event and is required by, and used only
    by, `Eviction.PRIORITY`.
    """
    n = len(trace.app)
    if len(windows.pre_warm) != n:
        raise WindowsShapeError(WindowsDefect.MISALIGNED)
    if eviction == Eviction.PRIORITY:
        if priority is None or len(priority) != n:
            raise WindowsShapeError(WindowsDefect.MISALIGNED)
    else:
        priority = np.zeros(n)
    invocations, cold, gib_minutes, overflow = _replay(
        np.argsort(trace.minute, kind="stable"),
        # int64 throughout keeps every timer tuple one type.
        trace.app.astype(np.int64),
        trace.minute,
        trace.count,
        trace.memory_mb / MEBIBYTES_PER_GIBIBYTE,
        windows.pre_warm,
        windows.keep_alive,
        priority,
        int(eviction),
        capacity_gib,
        trace.horizon,
        scored_from,
    )
    return PoolResult(
        invocations=invocations,
        cold_starts=cold,
        mean_gib=gib_minutes / trace.horizon,
        overflow_gib_minutes=overflow,
    )


def next_arrival(trace: Trace) -> NDArray[np.float64]:
    """Return, per event, minus the minute of its app's next arrival.

    As an `Eviction.PRIORITY` this evicts the app needed furthest in the future,
    Belady's rule. It reads the future, so it is a bound, not a policy.
    """
    after = np.full(len(trace.app), float(1 << 40))
    after[:-1] = np.where(np.equal(trace.app[1:], trace.app[:-1]), trace.minute[1:], after[:-1])
    return -after
