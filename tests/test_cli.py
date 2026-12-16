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


def test_simulate_reports_the_pooled_cold_start_rate(processed: Path) -> None:
    # Given the synthetic trace: 20 invocations, of which a 10-minute keep-alive
    # leaves 4 cold (a's first, b's first and post-1438-minute gap, c's first)
    # When `prewarm simulate` replays it
    result = runner.invoke(app, ["simulate", str(processed), "--profile", str(AWS_PROFILE)])
    # Then it names the policy and reports 4 of 20 cold
    assert result.exit_code == 0
    assert "fixed-10min" in result.output
    assert "(20.000%)" in result.output


def test_simulate_fails_on_a_missing_trace(tmp_path: Path) -> None:
    # Given a directory with no processed trace in it
    # When `prewarm simulate` runs
    result = runner.invoke(app, ["simulate", str(tmp_path), "--profile", str(AWS_PROFILE)])
    # Then it exits non-zero rather than replaying nothing
    assert result.exit_code == 1


def test_ingest_refuses_an_archive_with_the_wrong_checksum(tmp_path: Path) -> None:
    # Given an archive whose bytes differ from the pinned sha256
    _ = (tmp_path / "azurefunctions_dataset2019.tar.xz").write_bytes(b"not the dataset")
    # When `prewarm ingest` runs
    result = runner.invoke(
        app, ["ingest", "--raw", str(tmp_path), "--out", str(tmp_path / "o")]
    )
    # Then it refuses before extracting anything
    assert result.exit_code == 1
    assert not (tmp_path / "o").exists()


def test_ingest_fails_when_the_archive_is_absent(tmp_path: Path) -> None:
    # Given a raw directory with no archive
    # When `prewarm ingest` runs
    result = runner.invoke(
        app, ["ingest", "--raw", str(tmp_path), "--out", str(tmp_path / "o")]
    )
    # Then it exits non-zero
    assert result.exit_code == 1


def test_simulate_can_replay_only_the_first_days(processed: Path) -> None:
    # Given the two-day synthetic trace, where app "a" appears only on day 2
    # When only day 1 is replayed
    result = runner.invoke(
        app, ["simulate", str(processed), "--profile", str(AWS_PROFILE), "--days", "1"]
    )
    # Then two apps and their 15 day-1 invocations remain, 2 of them cold
    assert result.exit_code == 0
    assert "on 2 apps" in result.output
    assert "(13.333%)" in result.output


def test_compare_scores_fixed_and_hybrid_policies_together(processed: Path) -> None:
    # Given the synthetic trace
    # When `prewarm compare` runs
    result = runner.invoke(app, ["compare", str(processed), "--profile", str(AWS_PROFILE)])
    # Then both families appear, with waste relative to the 10-minute baseline
    assert result.exit_code == 0
    assert "hybrid-240min" in result.output
    assert "100.0%" in result.output


def test_evaluate_refuses_to_train_on_every_day(processed: Path) -> None:
    # Given the two-day synthetic trace
    # When both days are claimed for training
    result = runner.invoke(
        app, ["evaluate", str(processed), "--profile", str(AWS_PROFILE), "--train-days", "2"]
    )
    # Then it exits non-zero, since nothing would be held out
    assert result.exit_code == 1


def test_evaluate_reports_savings_on_the_held_out_day(processed: Path) -> None:
    # Given the two-day synthetic trace
    # When the first day trains and the second scores
    result = runner.invoke(
        app, ["evaluate", str(processed), "--profile", str(AWS_PROFILE), "--train-days", "1"]
    )
    # Then the learned policy and its baselines are reported
    assert result.exit_code == 0
    assert "learned" in result.output
    assert "break-even" in result.output


def test_pool_refuses_to_train_on_every_day(processed: Path) -> None:
    # Given the two-day synthetic trace, when both days are claimed for training
    result = runner.invoke(
        app, ["pool", "1", "--trace-dir", str(processed), "--train-days", "2"]
    )
    # Then it exits non-zero, since nothing would be held out
    assert result.exit_code == 1


def test_pool_scores_every_policy_for_each_pool_size(processed: Path) -> None:
    # Given the two-day synthetic trace, when two pool sizes are scored on day 2
    result = runner.invoke(
        app, ["pool", "0.1", "10", "--trace-dir", str(processed), "--train-days", "1"]
    )
    # Then each pool gets a table with the learned policy, FaasCache and the bound
    assert result.exit_code == 0
    assert "0.1 GiB pool" in result.output
    assert "10 GiB pool" in result.output
    assert "FaasCache" in result.output
    assert "hindsight" in result.output


def test_rl_trains_a_policy_and_scores_it_on_the_held_out_day(processed: Path) -> None:
    # Given the two-day synthetic trace, one day to train and one to score
    result = runner.invoke(
        app,
        [
            "rl",
            "0.1",
            "--shadow-price",
            "3",
            "--trace-dir",
            str(processed),
            "--train-days",
            "1",
            "--iterations",
            "1",
        ],
    )
    # Then training, the learned weights and the held-out comparison are reported
    assert result.exit_code == 0, result.output
    assert "Control" in result.output
    assert "Learned weights" in result.output
    assert "RL policy" in result.output
    assert "forecast" in result.output
