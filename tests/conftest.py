"""Synthetic Azure-2019-shaped inputs shared by the ingest and CLI tests."""

from pathlib import Path

import pytest

from prewarm.ingest import Provenance, build_trace

MINUTES = [str(m) for m in range(1, 1441)]
OWNER = "o" * 64


def write_invocations(path: Path, rows: list[tuple[str, str, str, dict[int, int]]]) -> None:
    """Write one day in the real file's wide layout: 4 key columns + 1440 minutes."""
    lines = [",".join(["HashOwner", "HashApp", "HashFunction", "Trigger", *MINUTES])]
    for app, function, trigger, hits in rows:
        counts = [str(hits.get(m, 0)) for m in range(1, 1441)]
        lines.append(",".join([OWNER, app, function, trigger, *counts]))
    _ = path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_memory(path: Path, rows: list[tuple[str, float]]) -> None:
    header = "HashOwner,HashApp,SampleCount,AverageAllocatedMb"
    body = [f"{OWNER},{app},10,{mb}" for app, mb in rows]
    _ = path.write_text("\n".join([header, *body]) + "\n", encoding="utf-8")


@pytest.fixture
def source(tmp_path: Path) -> Path:
    # Two days. App "b" has two functions that both fire in minute 1 of day 1,
    # which must collapse into one app-minute. App "a" appears only on day 2.
    # App "c" has no memory samples and must be imputed.
    root = tmp_path / "source"
    root.mkdir()
    write_invocations(
        root / "invocations_per_function_md.anon.d01.csv",
        [
            ("b", "f1", "http", {1: 2, 3: 1}),
            ("b", "f2", "timer", {1: 5}),
            ("c", "f3", "queue", {1440: 7}),
        ],
    )
    write_invocations(
        root / "invocations_per_function_md.anon.d02.csv",
        [("a", "f4", "http", {2: 4}), ("b", "f1", "http", {1: 1})],
    )
    write_memory(root / "app_memory_percentiles.anon.d01.csv", [("a", 100.0), ("b", 200.0)])
    write_memory(root / "app_memory_percentiles.anon.d02.csv", [("b", 400.0)])
    return root


@pytest.fixture
def provenance() -> Provenance:
    return Provenance(archive="synthetic.tar.xz", sha256="0" * 64, days=2)


@pytest.fixture
def processed(source: Path, tmp_path: Path, provenance: Provenance) -> Path:
    out = tmp_path / "processed"
    _ = build_trace(source, out, provenance)
    return out
