"""Every cost profile shipped in profiles/ must parse into the cost model.

This is the guard that keeps a transcription error in a rate card from
silently becoming the basis of a reported result.
"""

import tomllib
from pathlib import Path

import pytest

from prewarm.cost import CostModel

PROFILES_DIR = Path(__file__).resolve().parents[1] / "profiles"
PROFILE_PATHS = sorted(PROFILES_DIR.glob("*.toml"))


def test_at_least_one_profile_is_shipped() -> None:
    # Given the repository as checked out
    # When the profiles directory is listed
    # Then it is not empty, so the test below cannot silently pass on nothing
    assert PROFILE_PATHS


@pytest.mark.parametrize("path", PROFILE_PATHS, ids=[path.stem for path in PROFILE_PATHS])
def test_profile_parses_into_the_cost_model(path: Path) -> None:
    # Given a shipped profile TOML
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    # When it is validated against the cost model
    model = CostModel.model_validate(raw)
    # Then it carries both a name and the source its prices came from
    assert model.name
    assert model.source_url.startswith("https://")
