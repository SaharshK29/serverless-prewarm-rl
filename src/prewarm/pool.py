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
- An evicted app stays out until its next arrival, which cancels any reload it
  had scheduled.
- `Eviction.FORECAST` and `Eviction.HINDSIGHT` revise an idle app's priority
  after 1, 2, 4, ... minutes of idleness, while it stays loaded.

Arrivals do not react to what is loaded, so replay is still exact. But one
app's window now changes another's outcome, so per-app costs no longer add up
independently, and the policy is a coordinated control problem.
"""

import heapq
from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
from typing import Final

import numpy as np
from numba import njit
from numpy.typing import NDArray

from prewarm.arrays import FloatMatrix, FloatVector, IntVector, Vector
from prewarm.learned import (
    EDGES,
    NEVER,
    PRIOR_WEIGHT,
    RESCALE_ABOVE,
    RETENTION,
    GapPrior,
    bin_of_gap,
)
from prewarm.policy import Windows, WindowsDefect, WindowsShapeError
from prewarm.trace import Trace
from prewarm.units import MEBIBYTES_PER_GIBIBYTE

FOREVER: Final = 1 << 30
"""A keep-alive at least this long never expires."""

FORECAST_QUANTILE: Final = 0.75
"""Which quantile of the next gap `Eviction.FORECAST` plans for; chosen on
days 6-7 of week 1 against the median."""

_BEYOND: Final = 30_000
"""Minutes assumed until a call the forecast expects never to come."""
_REVISE_UNTIL: Final = 10_080
"""Idle minutes after which priorities stop being revised: the last gap bin."""

# Compiled code compares plain ints.
_LRU: Final = 0
_GDSF: Final = 1
_PRIORITY: Final = 2
_FORECAST: Final = 3
_HINDSIGHT: Final = 4
_POLICY: Final = 5

FEATURES: Final = (
    "log predicted minutes to next call, median",
    "log predicted minutes to next call, 75th percentile",
    "log predicted minutes to next call, 90th percentile",
    "log GiB",
    "log(1 + minutes idle)",
    "chance of a call within 10 minutes",
    "log(1 + gaps seen, faded)",
    "log(1 + minutes until the window unloads), up to a week",
)
"""What `Eviction.POLICY` scores an idle app on; all come from its own past."""
FORECAST_WEIGHTS: Final = (0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0)
"""Policy weights that rank exactly as `Eviction.FORECAST` does."""
_WEEK: Final = 10_080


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
    FORECAST = _FORECAST
    """Priority is minus the predicted minutes until the app's next call, times
    its GiB: the app that frees the most memory for the longest goes first.

    The prediction is a quantile of the next gap given how long the app has
    already been idle, from the app's fading gap history and a shared prior,
    as in `prewarm.learned`. It is learned online during replay, and it is
    revised as the app sits idle.
    """
    HINDSIGHT = _HINDSIGHT
    """As `FORECAST`, with the true minutes until the next call.

    It reads the future, so it is a reference, not a policy. With unequal
    sizes it is not a proven optimum either.
    """
    POLICY = _POLICY
    """Priority is a weighted sum of `FEATURES`, revised as `FORECAST` is.

    The weights are what reinforcement learning tunes; `FORECAST_WEIGHTS`
    reproduces `FORECAST`.
    """


class ForecastMissingError(Exception):
    """`Eviction.FORECAST` or `Eviction.POLICY` was asked for without a `Forecast`."""

    def __init__(self) -> None:
        """Say what is missing."""
        super().__init__("forecast and policy eviction need a Forecast to predict from")


@dataclass(frozen=True, slots=True, eq=False)
class Forecast:
    """What `Eviction.FORECAST` and `Eviction.POLICY` predict next calls from."""

    prior: GapPrior
    quantile: float = FORECAST_QUANTILE
    """Used by `Eviction.FORECAST`."""
    weights: tuple[float, ...] = FORECAST_WEIGHTS
    """One per `FEATURES`, used by `Eviction.POLICY`."""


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
def _matrix(rows: int, columns: int) -> FloatMatrix:  # pragma: no cover
    """Return a new zero matrix, typed as compiled kernels see it."""
    return np.zeros((rows, columns))


@njit
def _ints(size: int, value: int) -> IntVector:  # pragma: no cover
    """Return a new int64 array, typed as compiled kernels see it."""
    return np.full(size, value, dtype=np.int64)


@njit
def _remaining(  # noqa: PLR0913, PLR0917
    history: FloatMatrix,
    row: int,
    newest: float,
    prior: FloatVector,
    idle: int,
    quantile: float,
) -> float:  # pragma: no cover
    """Return the predicted minutes until the next call, after `idle` minutes idle."""
    weight = PRIOR_WEIGHT * newest
    above = history[row, NEVER] + weight * prior[NEVER]
    for b in range(NEVER):
        if EDGES[b] > idle:
            above += history[row, b] + weight * prior[b]
    target = quantile * above
    seen = 0.0
    for b in range(NEVER):
        if EDGES[b] > idle:
            seen += history[row, b] + weight * prior[b]
            if seen >= target:
                return float(EDGES[b] - idle)
    return float(_BEYOND - idle)


@njit
def _features(  # noqa: PLR0913, PLR0917
    history: FloatMatrix,
    row: int,
    newest: float,
    prior: FloatVector,
    idle: int,
    gib: float,
    window_left: int,
    out: FloatVector,
) -> None:  # pragma: no cover
    """Fill `out` with an idle app's `FEATURES`, in one pass over its gap bins."""
    weight = PRIOR_WEIGHT * newest
    above = history[row, NEVER] + weight * prior[NEVER]
    evidence = history[row, NEVER]
    for b in range(NEVER):
        evidence += history[row, b]
        if EDGES[b] > idle:
            above += history[row, b] + weight * prior[b]
    median = upper = top = float(_BEYOND - idle)
    seen = soon = 0.0
    for b in range(1, NEVER):
        if EDGES[b] > idle:
            mass = history[row, b] + weight * prior[b]
            seen += mass
            if EDGES[b - 1] < idle + 10:
                soon += mass
            # Each quantile is the first bin whose cumulative mass reaches it.
            if seen >= 0.5 * above and median == _BEYOND - idle:
                median = float(EDGES[b] - idle)
            if seen >= FORECAST_QUANTILE * above and upper == _BEYOND - idle:
                upper = float(EDGES[b] - idle)
            if seen >= 0.9 * above and top == _BEYOND - idle:
                top = float(EDGES[b] - idle)
    out[0] = np.log(median)
    out[1] = np.log(upper)
    out[2] = np.log(top)
    out[3] = np.log(gib)
    out[4] = np.log1p(idle)
    out[5] = soon / above if above > 0.0 else 0.0
    out[6] = np.log1p(evidence / newest)
    out[7] = np.log1p(min(window_left, _WEEK))


@njit
def _idle_priority(  # noqa: PLR0913, PLR0917
    eviction: int,
    history: FloatMatrix,
    app: int,
    newest: float,
    prior: FloatVector,
    quantile: float,
    idle: int,
    upcoming: float,
    now: int,
    gib: float,
    window_left: int,
    weights: FloatVector,
    features: FloatVector,
) -> float:  # pragma: no cover
    """Return an idle app's priority under FORECAST, HINDSIGHT or POLICY."""
    if eviction == _HINDSIGHT:
        return -(upcoming - now) * gib
    if eviction == _FORECAST:
        return -_remaining(history, app, newest, prior, idle, quantile) * gib
    _features(history, app, newest, prior, idle, gib, window_left, features)
    score = 0.0
    for k in range(len(weights)):
        score += weights[k] * features[k]
    return score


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


# No GIL, so independent replays can run on threads at once.
@njit(nogil=True)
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
    prior: FloatVector,
    bin_of: IntVector,
    quantile: float,
    weights: FloatVector,
) -> tuple[NDArray[np.int64], NDArray[np.int64], float, float]:  # pragma: no cover
    """Event-driven replay, one minute at a time; `order` sorts events by minute.

    For `HINDSIGHT`, `priority` holds each event's true next call.
    """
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
    reload_keep = _ints(n_apps, 0)
    invocations = np.zeros(n_apps, dtype=np.int64)
    cold = np.zeros(n_apps, dtype=np.int64)
    # Forecast state: each app's fading gap history, as in prewarm.learned.
    revising = eviction >= _FORECAST  # FORECAST, HINDSIGHT or POLICY
    learning = eviction in (_FORECAST, _POLICY)
    history = _matrix(n_apps if learning else 1, NEVER + 1)
    newest = _filled(n_apps, 1.0)
    last = _ints(n_apps, -1)
    upcoming = _filled(n_apps, 0.0)
    unload_at = _ints(n_apps, 0)
    features = _filled(len(FEATURES), 0.0)
    # Timers are (minute, app, version); the seed entries only fix the element type.
    unloads = [(0, 0, 0)]
    reloads = [(0, 0, 0)]
    revisions = [(0, 0, 0)]
    unloads.clear()
    reloads.clear()
    revisions.clear()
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
                unload_at[a] = t + max(wait + keep, 1) if keep < FOREVER else t + FOREVER
                if keep < FOREVER:
                    heapq.heappush(unloads, (unload_at[a], a, version[a]))
            else:
                unload_at[a] = t + 1
                heapq.heappush(unloads, (t + 1, a, version[a]))
                heapq.heappush(reloads, (t + wait, a, version[a]))
                reload_keep[a] = keep
            if revising:
                if learning and last[a] >= 0:
                    newest[a] /= RETENTION
                    history[a, bin_of[t - last[a]]] += newest[a]
                    if newest[a] > RESCALE_ABOVE:
                        for b in range(NEVER + 1):
                            history[a, b] /= newest[a]
                        newest[a] = 1.0
                last[a] = t
                upcoming[a] = priority[i]
                current[a] = _idle_priority(
                    eviction,
                    history,
                    a,
                    newest[a],
                    prior,
                    quantile,
                    0,
                    upcoming[a],
                    t,
                    gib[a],
                    unload_at[a] - t,
                    weights,
                    features,
                )
                heapq.heappush(revisions, (t + 1, a, version[a]))
            elif eviction == _LRU:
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

        # An idle app's priority is revised after 1, 2, 4, ... idle minutes.
        while len(revisions) > 0 and revisions[0][0] <= t:
            _due, a, v = heapq.heappop(revisions)
            if v != version[a] or not loaded[a]:
                continue
            idle = t - last[a]
            current[a] = _idle_priority(
                eviction,
                history,
                a,
                newest[a],
                prior,
                quantile,
                idle,
                upcoming[a],
                t,
                gib[a],
                unload_at[a] - t,
                weights,
                features,
            )
            _set(tree, leaves, a, current[a])
            if idle < _REVISE_UNTIL:
                heapq.heappush(revisions, (last[a] + 2 * idle, a, v))

        while len(reloads) > 0 and reloads[0][0] <= t:
            _due, a, v = heapq.heappop(reloads)
            if v != version[a] or loaded[a]:
                continue
            if revising:
                current[a] = _idle_priority(
                    eviction,
                    history,
                    a,
                    newest[a],
                    prior,
                    quantile,
                    t - last[a],
                    upcoming[a],
                    t,
                    gib[a],
                    reload_keep[a],
                    weights,
                    features,
                )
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
                unload_at[a] = t + reload_keep[a]
                if reload_keep[a] < FOREVER:
                    heapq.heappush(unloads, (unload_at[a], a, version[a]))
                if revising:
                    heapq.heappush(
                        revisions, (last[a] + 2 * max(t - last[a], 1), a, version[a])
                    )
    return invocations, cold, gib_minutes, overflow


def replay(  # noqa: PLR0913
    trace: Trace,
    windows: Windows,
    capacity_gib: float,
    eviction: Eviction,
    *,
    priority: NDArray[np.float64] | None = None,
    forecast: Forecast | None = None,
    scored_from: int = 0,
) -> PoolResult:
    """Replay `trace` under `windows` with every app sharing `capacity_gib`.

    `priority` gives one value per event and is required by, and used only
    by, `Eviction.PRIORITY`. `forecast` is required by, and used only by,
    `Eviction.FORECAST`.
    """
    n = len(trace.app)
    if len(windows.pre_warm) != n:
        raise WindowsShapeError(WindowsDefect.MISALIGNED)
    if eviction == Eviction.PRIORITY:
        if priority is None or len(priority) != n:
            raise WindowsShapeError(WindowsDefect.MISALIGNED)
    elif eviction == Eviction.HINDSIGHT:
        priority = -next_arrival(trace)
    else:
        priority = np.zeros(n)
    if eviction in {Eviction.FORECAST, Eviction.POLICY}:
        if forecast is None:
            raise ForecastMissingError
        prior, bin_of = forecast.prior.probability, bin_of_gap(trace)
    else:
        prior, bin_of = np.zeros(NEVER + 1), np.zeros(1, dtype=np.int64)
    quantile = FORECAST_QUANTILE if forecast is None else forecast.quantile
    weights = np.array(FORECAST_WEIGHTS if forecast is None else forecast.weights)
    if len(weights) != len(FEATURES):
        raise WindowsShapeError(WindowsDefect.MISALIGNED)
    order, app = _by_minute(trace)
    invocations, cold, gib_minutes, overflow = _replay(
        order,
        app,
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
        prior,
        bin_of,
        quantile,
        weights,
    )
    return PoolResult(
        invocations=invocations,
        cold_starts=cold,
        mean_gib=gib_minutes / trace.horizon,
        overflow_gib_minutes=overflow,
    )


@lru_cache(maxsize=2)
def _by_minute(trace: Trace) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return events in minute order and app ids as int64, shared by replays of `trace`.

    int64 throughout keeps every timer tuple one type in compiled code.
    """
    return np.argsort(trace.minute, kind="stable"), trace.app.astype(np.int64)


def next_arrival(trace: Trace) -> NDArray[np.float64]:
    """Return, per event, minus the minute of its app's next arrival.

    As an `Eviction.PRIORITY` this evicts the app needed furthest in the future,
    Belady's rule. It reads the future, so it is a bound, not a policy.
    """
    after = np.full(len(trace.app), float(1 << 40))
    after[:-1] = np.where(np.equal(trace.app[1:], trace.app[:-1]), trace.minute[1:], after[:-1])
    return -after
