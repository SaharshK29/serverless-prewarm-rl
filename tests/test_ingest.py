"""Raw Azure 2019 CSVs become a sorted, app-minute trace with provenance."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from prewarm.ingest import ChecksumMismatchError, Provenance, build_trace, verify_archive
from prewarm.trace import load_trace


def test_build_collapses_functions_into_sorted_app_minutes(
    source: Path, tmp_path: Path, provenance: Provenance
) -> None:
    # Given two days of wide per-function counts
    out = tmp_path / "out"
    # When the trace is built and loaded back
    _ = build_trace(source, out, provenance)
    trace = load_trace(out)
    # Then apps are indexed in hash order (a=0, b=1, c=2), minutes are global
    # across days, and same-minute functions of one app are summed
    assert trace.app.tolist() == [0, 1, 1, 1, 2]
    assert trace.minute.tolist() == [1441, 0, 2, 1440, 1439]
    assert trace.count.tolist() == [4, 7, 1, 1, 7]
    assert trace.horizon == 2 * 1440


def test_build_averages_memory_and_imputes_the_median_for_missing_apps(
    source: Path, tmp_path: Path, provenance: Provenance
) -> None:
    # Given memory for a (100) and b (200, 400) but none for c
    out = tmp_path / "out"
    # When the trace is built
    manifest = build_trace(source, out, provenance)
    trace = load_trace(out)
    # Then b uses its mean, and c gets the median of the observed apps (100, 300)
    assert trace.memory_mb.tolist() == [100.0, 300.0, 200.0]
    assert manifest.n_apps_memory_imputed == 1


def test_manifest_records_provenance_and_totals(
    source: Path, tmp_path: Path, provenance: Provenance
) -> None:
    # Given the synthetic source
    # When the trace is built
    manifest = build_trace(source, tmp_path / "out", provenance)
    # Then the manifest names its input and matches the data it describes
    assert manifest.source_sha256 == "0" * 64
    assert manifest.n_apps == 3
    assert manifest.n_events == 5
    assert manifest.n_invocations == 20


def test_rebuilding_produces_an_identical_trace(
    source: Path, tmp_path: Path, provenance: Provenance
) -> None:
    # Given the same source built twice into different directories
    _ = build_trace(source, tmp_path / "one", provenance)
    _ = build_trace(source, tmp_path / "two", provenance)
    # When both are loaded
    # Then they are bit-identical, despite unpivot's unspecified row order
    assert load_trace(tmp_path / "one").digest() == load_trace(tmp_path / "two").digest()


def test_verify_archive_accepts_the_expected_checksum(tmp_path: Path) -> None:
    # Given a file and its true sha256
    archive = tmp_path / "a.tar.xz"
    _ = archive.write_bytes(b"trace bytes")
    expected = hashlib.sha256(b"trace bytes").hexdigest()
    # When verified
    # Then no error is raised
    verify_archive(archive, expected)


def test_verify_archive_rejects_a_tampered_file(tmp_path: Path) -> None:
    # Given a file that does not match the pinned checksum
    archive = tmp_path / "a.tar.xz"
    _ = archive.write_bytes(b"tampered")
    # When verified
    # Then ingest refuses to build results on unknown bytes
    with pytest.raises(ChecksumMismatchError):
        verify_archive(archive, "0" * 64)


def test_loaded_arrays_use_compact_dtypes(
    source: Path, tmp_path: Path, provenance: Provenance
) -> None:
    # Given a built trace
    _ = build_trace(source, tmp_path / "out", provenance)
    # When loaded
    trace = load_trace(tmp_path / "out")
    # Then event arrays use the compact dtypes the 90M-event real trace needs
    assert trace.app.dtype == np.int32
    assert trace.minute.dtype == np.int32
    assert trace.count.dtype == np.int64
