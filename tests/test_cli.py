"""The CLI surface, including how it fails on a malformed cost profile."""

from pathlib import Path

from typer.testing import CliRunner

from prewarm import __version__
from prewarm.cli import app

runner = CliRunner()
PROFILES_DIR = Path(__file__).resolve().parents[1] / "profiles"
AWS_PROFILE = PROFILES_DIR / "aws-lambda-provisioned-concurrency.toml"


def test_version_prints_the_package_version() -> None:
    # Given the installed package
    # When `prewarm version` runs
    result = runner.invoke(app, ["version"])
    # Then it exits cleanly and reports the version
    assert result.exit_code == 0
    assert __version__ in result.output


def test_cost_prices_a_shipped_profile() -> None:
    # Given the AWS profile that ships with the repository
    # When `prewarm cost` runs against it
    result = runner.invoke(app, ["cost", str(AWS_PROFILE)])
    # Then it renders a priced table
    assert result.exit_code == 0
    assert "Memory" in result.output
    assert "$" in result.output


def test_cost_fails_when_the_profile_is_absent(tmp_path: Path) -> None:
    # Given a path with no profile at it
    # When `prewarm cost` runs
    result = runner.invoke(app, ["cost", str(tmp_path / "absent.toml")])
    # Then it exits non-zero rather than pricing nothing
    assert result.exit_code == 1


def test_cost_fails_when_the_profile_is_not_toml(tmp_path: Path) -> None:
    # Given a file that is not valid TOML
    malformed = tmp_path / "malformed.toml"
    _ = malformed.write_text("this is = = not toml", encoding="utf-8")
    # When `prewarm cost` runs
    result = runner.invoke(app, ["cost", str(malformed)])
    # Then it exits non-zero
    assert result.exit_code == 1


def test_cost_fails_when_a_price_is_missing(tmp_path: Path) -> None:
    # Given a profile that names itself but omits every price
    incomplete = tmp_path / "incomplete.toml"
    _ = incomplete.write_text(
        'name = "incomplete"\nsource_url = "https://example.invalid/rates"\n',
        encoding="utf-8",
    )
    # When `prewarm cost` runs
    result = runner.invoke(app, ["cost", str(incomplete)])
    # Then it exits non-zero instead of defaulting a price to zero
    assert result.exit_code == 1
