"""The replayable trace: per-app invocation minutes, validated once at the boundary.

A `Trace` is the simulator's only input. It holds one event per (app, minute)
with at least one invocation, grouped by app and sorted by minute. Every
invariant the replay relies on is checked in `__post_init__`, and the arrays
are then made read-only, so no policy can rewrite history mid-run.
"""

import hashlib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, ClassVar, Final

import numpy as np
import polars as pl
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

EVENTS_FILE: Final = "events.parquet"
APPS_FILE: Final = "apps.parquet"
MANIFEST_FILE: Final = "manifest.json"

Sha256Hex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Count = Annotated[int, Field(ge=0)]


class Invariant(StrEnum):
    """Every property of a trace that the replay silently relies on."""

    EQUAL_LENGTH = "event arrays are non-empty and equal length"
    POSITIVE_COUNT = "every event has a positive count"
    WITHIN_HORIZON = "every minute lies in [0, horizon)"
    ORDERED = "events grouped by app, minutes strictly increasing"
    ALL_APPS_PRESENT = "every app in 0..n_apps-1 has at least one event"
    MATCHES_MANIFEST = "parquet row counts match the manifest"


class TraceInvariantError(Exception):
    """A trace violated an invariant the simulator depends on."""

    def __init__(self, invariant: Invariant) -> None:
        """Record which invariant failed."""
        super().__init__(f"trace invariant violated: {invariant}")
        self.invariant: Invariant = invariant


class Manifest(BaseModel):
    """Provenance and totals for a processed trace directory."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    dataset: str
    source_archive: str
    source_sha256: Sha256Hex
    prewarm_version: str
    horizon_minutes: Annotated[int, Field(gt=0)]
    n_apps: Count
    n_events: Count
    n_invocations: Count
    n_apps_memory_imputed: Count


@dataclass(frozen=True, slots=True, eq=False)
class Trace:
    """Per-app active minutes, the counts in them, and each app's memory size.

    Events are grouped by `app` (0..n_apps-1, every app present) and strictly
    increasing in `minute` within an app. `horizon` is the trace length in
    minutes; every event lies in [0, horizon).
    """

    app: NDArray[np.int32]
    minute: NDArray[np.int32]
    count: NDArray[np.int64]
    memory_mb: NDArray[np.float64]
    horizon: int

    def __post_init__(self) -> None:
        """Reject any trace the replay would misread, then freeze its arrays."""
        n = len(self.app)
        if n == 0 or len(self.minute) != n or len(self.count) != n:
            raise TraceInvariantError(Invariant.EQUAL_LENGTH)
        if not bool(np.all(self.count > 0)):
            raise TraceInvariantError(Invariant.POSITIVE_COUNT)
        if not bool(np.all((self.minute >= 0) & (self.minute < self.horizon))):
            raise TraceInvariantError(Invariant.WITHIN_HORIZON)

        # With every minute in [0, horizon), this key is strictly increasing iff
        # events are grouped by app in ascending order with minutes strictly
        # increasing inside each app.
        key = self.app.astype(np.int64) * self.horizon + self.minute
        if not bool(np.all(key[1:] > key[:-1])):
            raise TraceInvariantError(Invariant.ORDERED)
        # Ascending apps that step by at most 1 from 0 to n_apps-1 cover every app.
        endpoints = np.array([0, len(self.memory_mb) - 1], dtype=np.int32)
        steps_by_one = bool(np.all(self.app[1:] - self.app[:-1] <= 1))
        if not (steps_by_one and np.array_equal(self.app[[0, -1]], endpoints)):
            raise TraceInvariantError(Invariant.ALL_APPS_PRESENT)

        for array in (self.app, self.minute, self.count, self.memory_mb):
            array.flags.writeable = False

    @property
    def n_apps(self) -> int:
        """Number of distinct apps."""
        return len(self.memory_mb)

    def starts(self) -> NDArray[np.int64]:
        """Return each app's first event index, then the number of events."""
        return np.searchsorted(self.app, np.arange(self.n_apps + 1, dtype=np.int32)).astype(
            np.int64
        )

    def first(self, minutes: int) -> "Trace":
        """Return the trace as if recording had stopped after `minutes`.

        Apps with no event before the cut are dropped and the rest renumbered.
        """
        if minutes >= self.horizon:
            return self
        kept = self.minute < minutes
        apps, renumbered = np.unique(self.app[kept], return_inverse=True)
        return Trace(
            app=renumbered.astype(np.int32),
            minute=self.minute[kept],
            count=self.count[kept],
            memory_mb=self.memory_mb[apps],
            horizon=minutes,
        )

    def digest(self) -> str:
        """Return a sha256 over every array and the horizon, for replay identity."""
        h = hashlib.sha256(str(self.horizon).encode())
        for array in (self.app, self.minute, self.count, self.memory_mb):
            h.update(array.dtype.str.encode())
            h.update(np.ascontiguousarray(array).data)
        return h.hexdigest()


def load_trace(directory: Path) -> Trace:
    """Load a processed trace directory written by `prewarm.ingest`."""
    manifest = Manifest.model_validate_json((directory / MANIFEST_FILE).read_text("utf-8"))
    events = pl.read_parquet(directory / EVENTS_FILE, columns=["app", "minute", "count"])
    apps = pl.read_parquet(directory / APPS_FILE, columns=["app", "memory_mb"]).sort("app")
    if events.height != manifest.n_events or apps.height != manifest.n_apps:
        raise TraceInvariantError(Invariant.MATCHES_MANIFEST)
    return Trace(
        app=np.ascontiguousarray(events["app"].to_numpy(), dtype=np.int32),
        minute=np.ascontiguousarray(events["minute"].to_numpy(), dtype=np.int32),
        count=np.ascontiguousarray(events["count"].to_numpy(), dtype=np.int64),
        memory_mb=np.ascontiguousarray(apps["memory_mb"].to_numpy(), dtype=np.float64),
        horizon=manifest.horizon_minutes,
    )
