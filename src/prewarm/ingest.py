"""Build a replayable trace from the Azure Functions 2019 dataset.

Pipeline: verify the raw archive's pinned sha256 -> extract -> collapse each
day's wide per-function minute counts into long (app, minute, count) rows ->
sort -> write parquet plus a manifest recording exactly what was read.

The raw layout is one row per function with 1440 per-minute count columns.
Functions of an app share its memory and residency, so they are summed into
app-minutes: the unit of keep-alive in Shahrad et al. (ATC 2020).
"""

import hashlib
import tarfile
from pathlib import Path
from typing import ClassVar, Final

import polars as pl
from pydantic import BaseModel, ConfigDict, PositiveInt

from prewarm import __version__
from prewarm.trace import APPS_FILE, EVENTS_FILE, MANIFEST_FILE, Manifest, Sha256Hex

DATASET: Final = "AzureFunctionsDataset2019"
ARCHIVE_NAME: Final = "azurefunctions_dataset2019.tar.xz"
ARCHIVE_SHA256: Final = "aff8b3ca7240a41a109e4ee598e0a96e45fcb92e7b8395ac19cb3748cd260d89"
DAYS: Final = 14
MINUTES_PER_DAY: Final = 1440
MINUTE_COLUMNS: Final = tuple(str(m) for m in range(1, MINUTES_PER_DAY + 1))
MEMORY_GLOB: Final = "app_memory_percentiles.anon.d*.csv"


class ChecksumMismatchError(Exception):
    """A raw archive's bytes differ from the pinned checksum."""

    def __init__(self, path: Path, expected: str, actual: str) -> None:
        """Record the file and both digests."""
        super().__init__(f"{path}: sha256 {actual} != pinned {expected}")
        self.path: Path = path
        self.expected: str = expected
        self.actual: str = actual


class Provenance(BaseModel):
    """What a trace was built from: recorded verbatim into its manifest."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    archive: str
    sha256: Sha256Hex
    days: PositiveInt


def verify_archive(path: Path, expected: str) -> None:
    """Raise unless the file's sha256 equals `expected`."""
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ChecksumMismatchError(path, expected, actual)


def _invocations(source: Path, day: int) -> Path:
    """Path of the invocation file for 0-based `day`."""
    return source / f"invocations_per_function_md.anon.d{day + 1:02d}.csv"


def _apps(source: Path, days: int) -> pl.DataFrame:
    """Index every app by its hash in sorted order, with its trigger set."""
    keys = pl.concat(
        [
            pl.scan_csv(_invocations(source, day)).select("HashApp", "Trigger")
            for day in range(days)
        ]
    )
    return (
        keys.group_by("HashApp")
        .agg(pl.col("Trigger").unique().sort().alias("triggers"))
        .sort("HashApp")
        .with_row_index("app")
        .with_columns(pl.col("app").cast(pl.Int32))
        .collect()
    )


def _day_events(source: Path, day: int, index: pl.DataFrame) -> pl.DataFrame:
    """Collapse one day's wide per-function counts into (app, minute, count)."""
    return (
        pl.scan_csv(
            _invocations(source, day),
            schema_overrides=dict.fromkeys(MINUTE_COLUMNS, pl.Int64),
        )
        .select("HashApp", *MINUTE_COLUMNS)
        .unpivot(
            on=list(MINUTE_COLUMNS), index="HashApp", variable_name="column", value_name="count"
        )
        .filter(pl.col("count") > 0)
        .group_by("HashApp", "column")
        .agg(pl.col("count").sum())
        .join(index.lazy(), on="HashApp")
        .select(
            "app",
            (pl.col("column").cast(pl.Int32) - 1 + day * MINUTES_PER_DAY).alias("minute"),
            "count",
        )
        .collect()
    )


def _with_memory(source: Path, apps: pl.DataFrame) -> pl.DataFrame:
    """Attach each app's mean allocated memory, imputing the median where absent."""
    observed = (
        pl.concat(
            [
                pl.scan_csv(path).select(
                    "HashApp", pl.col("AverageAllocatedMb").cast(pl.Float64)
                )
                for path in sorted(source.glob(MEMORY_GLOB))
            ]
        )
        .group_by("HashApp")
        .agg(pl.col("AverageAllocatedMb").mean().alias("memory_mb"))
    )
    return (
        apps.lazy()
        .join(observed, on="HashApp", how="left")
        .with_columns(pl.col("memory_mb").is_null().alias("memory_imputed"))
        .with_columns(pl.col("memory_mb").fill_null(pl.col("memory_mb").median()))
        .sort("app")
        .collect()
    )


def build_trace(source: Path, out: Path, provenance: Provenance) -> Manifest:
    """Build events, apps and manifest under `out` from extracted CSVs in `source`."""
    apps = _apps(source, provenance.days)
    index = apps.select("HashApp", "app")
    events = pl.concat(
        [_day_events(source, day, index) for day in range(provenance.days)]
    ).sort("app", "minute")
    apps = _with_memory(source, apps)

    out.mkdir(parents=True, exist_ok=True)
    events.write_parquet(out / EVENTS_FILE)
    apps.write_parquet(out / APPS_FILE)
    manifest = Manifest(
        dataset=DATASET,
        source_archive=provenance.archive,
        source_sha256=provenance.sha256,
        prewarm_version=__version__,
        horizon_minutes=provenance.days * MINUTES_PER_DAY,
        n_apps=apps.height,
        n_events=events.height,
        n_invocations=int(events.get_column("count").sum()),
        n_apps_memory_imputed=int(apps.get_column("memory_imputed").sum()),
    )
    _ = (out / MANIFEST_FILE).write_text(manifest.model_dump_json(indent=2) + "\n", "utf-8")
    return manifest


def ingest_azure2019(raw_dir: Path, work_dir: Path, out: Path) -> Manifest:
    """Verify, extract and build the 2019 trace. Re-extracts every run, by design."""
    archive = raw_dir / ARCHIVE_NAME
    verify_archive(archive, ARCHIVE_SHA256)
    source = work_dir / "dataset2019"
    source.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:xz") as tar:
        tar.extractall(source, filter="data")
    return build_trace(
        source, out, Provenance(archive=ARCHIVE_NAME, sha256=ARCHIVE_SHA256, days=DAYS)
    )
