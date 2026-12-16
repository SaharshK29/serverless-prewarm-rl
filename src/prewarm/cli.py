"""Command-line entry point for the prewarm toolkit."""

import time
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Final

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from prewarm import __version__
from prewarm.cost import CostModel
from prewarm.evaluate import PoolComparison, compare_held_out, compare_pool, compare_rl
from prewarm.hybrid import HistogramConfig, HybridHistogram
from prewarm.ingest import ChecksumMismatchError, ingest_azure2019
from prewarm.policy import FixedKeepAlive, Policy
from prewarm.pool import FEATURES
from prewarm.report import Pricing, Summary, summarize
from prewarm.rl import DEFAULT_TRAINING
from prewarm.simulator import simulate as replay
from prewarm.trace import Trace, TraceInvariantError, load_trace
from prewarm.units import MINUTES_PER_DAY, SECONDS_PER_HOUR, Mebibytes, Seconds, Usd

app = typer.Typer(
    name="prewarm",
    help="Learned keep-warm control for serverless functions.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()

# Memory tiers used for the cost table. Chosen to span the range where the
# warm-versus-cold tradeoff changes character on every major platform.
PRICED_MEMORY_TIERS: Final = (128, 512, 1024, 2048)

# A short request is the honest reference point: the shorter the invocation,
# the more the flat per-request fee and the keep-warm bill dominate.
REFERENCE_REQUEST: Final = Seconds(0.1)

# Below this, a price is indistinguishable from free and ratios are meaningless.
NEGLIGIBLE_USD: Final = Usd(1e-12)

DEFAULT_RAW: Final = Path("data/raw")
DEFAULT_WORK: Final = Path("data/interim")
DEFAULT_TRACE: Final = Path("data/processed/azure2019")
DEFAULT_PROFILE: Final = Path("profiles/aws-lambda-provisioned-concurrency.toml")
MILLISECONDS_PER_SECOND: Final = 1000.0

# The policies `compare` scores. The first is the reference for relative waste.
COMPARED: Final[tuple[Policy, ...]] = (
    *(FixedKeepAlive(keep_alive=k) for k in (10, 20, 60, 120, 240)),
    *(HybridHistogram(HistogramConfig(range_minutes=r)) for r in (60, 120, 180, 240)),
)


def _load_profile(path: Path) -> CostModel:
    """Parse a cost-profile TOML at the trust boundary, or exit with a message."""
    try:
        with path.open("rb") as handle:
            raw = tomllib.load(handle)
    except OSError as exc:
        console.print(f"[red]cannot read profile[/red] {path}: {exc}")
        raise typer.Exit(code=1) from exc
    except tomllib.TOMLDecodeError as exc:
        console.print(f"[red]profile is not valid TOML[/red] {path}: {exc}")
        raise typer.Exit(code=1) from exc

    try:
        return CostModel.model_validate(raw)
    except ValidationError as exc:
        console.print(f"[red]profile does not match the cost model[/red] {path}:\n{exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def version() -> None:
    """Print the installed prewarm version."""
    console.print(__version__)


@app.command()
def cost(
    profile: Annotated[Path, typer.Argument(help="Path to a platform cost-profile TOML.")],
    hours: Annotated[float, typer.Option(help="Idle duration to price, in hours.")] = 1.0,
) -> None:
    """Price idle warmth against invocations, so the reward's two terms are comparable."""
    model = _load_profile(profile)
    idle = Seconds(hours * SECONDS_PER_HOUR)

    table = Table(title=f"{model.name} - the price of warmth over {hours:g}h idle")
    table.add_column("Memory (MiB)", justify="right")
    table.add_column("Idle warm", justify="right")
    table.add_column("One 100ms request", justify="right")
    table.add_column("Idle = N requests", justify="right")

    for tier in PRICED_MEMORY_TIERS:
        memory = Mebibytes(tier)
        warm = model.warm_cost(memory, idle)
        request = model.invocation_cost(memory, REFERENCE_REQUEST)
        equivalent = f"{warm / request:,.0f}" if request > NEGLIGIBLE_USD else "n/a"
        table.add_row(str(tier), f"${warm:.6f}", f"${request:.8f}", equivalent)

    console.print(table)
    console.print(f"[dim]prices sourced from {model.source_url}[/dim]")


@app.command()
def ingest(
    raw: Annotated[Path, typer.Option(help="Directory holding the archive.")] = DEFAULT_RAW,
    work: Annotated[
        Path, typer.Option(help="Scratch directory for extraction.")
    ] = DEFAULT_WORK,
    out: Annotated[Path, typer.Option(help="Processed trace destination.")] = DEFAULT_TRACE,
) -> None:
    """Verify, extract and build the Azure Functions 2019 trace."""
    try:
        manifest = ingest_azure2019(raw, work, out)
    except ChecksumMismatchError as exc:
        console.print(f"[red]refusing to ingest unverified bytes[/red]: {exc}")
        raise typer.Exit(code=1) from exc
    except OSError as exc:
        console.print(f"[red]cannot read the source archive[/red]: {exc}")
        raise typer.Exit(code=1) from exc
    console.print(manifest.model_dump_json(indent=2))


def _load_trace(directory: Path, days: int | None) -> Trace:
    """Load a trace, or its first `days`, or exit with a message naming what is wrong."""
    try:
        trace = load_trace(directory)
        return trace if days is None else trace.first(days * MINUTES_PER_DAY)
    except (OSError, ValidationError, TraceInvariantError) as exc:
        console.print(f"[red]cannot load trace[/red] {directory}: {exc}")
        raise typer.Exit(code=1) from exc


def _render(policy: str, summary: Summary, trace_digest: str) -> None:
    """Print a summary as a two-column table."""
    table = Table(title=f"{policy} on {summary.n_apps:,} apps")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    pooled = 100.0 * summary.cold_starts / summary.invocations
    table.add_row("invocations", f"{summary.invocations:,}")
    table.add_row("cold starts (pooled)", f"{summary.cold_starts:,}  ({pooled:.3f}%)")
    for percentile, pct in summary.cold_start_pct_by_app_percentile:
        table.add_row(f"cold-start % of p{percentile} app", f"{pct:.2f}%")
    table.add_row("wasted residency", f"{summary.wasted_gib_seconds:,.0f} GiB-s")
    table.add_row("keep-warm spend", f"${summary.warm_usd:,.2f}")
    table.add_row("cold-start latency cost", f"${summary.cold_start_usd:,.2f}")
    table.add_row("total", f"${summary.total_usd:,.2f}")
    console.print(table)
    console.print(f"[dim]trace  {trace_digest}\nresult {summary.result_digest}[/dim]")


@app.command()
def simulate(
    trace_dir: Annotated[
        Path, typer.Argument(help="Processed trace directory.")
    ] = DEFAULT_TRACE,
    keep_alive: Annotated[int, typer.Option(min=0, help="Fixed keep-alive, minutes.")] = 10,
    profile: Annotated[Path, typer.Option(help="Cost profile TOML.")] = DEFAULT_PROFILE,
    cold_start_ms: Annotated[
        float, typer.Option(min=0.0, help="Latency each cold start adds (AWS Python ~600).")
    ] = 600.0,
    days: Annotated[
        int | None, typer.Option(min=1, help="Replay only the first N days.")
    ] = None,
) -> None:
    """Replay a fixed keep-alive policy over a trace and price the outcome."""
    pricing = Pricing(
        model=_load_profile(profile),
        cold_start_latency=Seconds(cold_start_ms / MILLISECONDS_PER_SECOND),
    )
    trace = _load_trace(trace_dir, days)
    policy = FixedKeepAlive(keep_alive=keep_alive)
    started = time.perf_counter()
    result = replay(trace, policy.decide(trace))
    elapsed = time.perf_counter() - started
    _render(policy.name, summarize(trace, result, pricing), trace.digest())
    console.print(f"[dim]replayed {len(trace.app):,} events in {elapsed:.2f}s[/dim]")


@app.command()
def compare(
    trace_dir: Annotated[
        Path, typer.Argument(help="Processed trace directory.")
    ] = DEFAULT_TRACE,
    profile: Annotated[Path, typer.Option(help="Cost profile TOML.")] = DEFAULT_PROFILE,
    cold_start_ms: Annotated[
        float, typer.Option(min=0.0, help="Latency each cold start adds (AWS Python ~600).")
    ] = 600.0,
    days: Annotated[
        int, typer.Option(min=1, help="First N days; the ATC 2020 paper used 7.")
    ] = 7,
) -> None:
    """Score every baseline on the same trace with the same metrics."""
    pricing = Pricing(
        model=_load_profile(profile),
        cold_start_latency=Seconds(cold_start_ms / MILLISECONDS_PER_SECOND),
    )
    trace = _load_trace(trace_dir, days)
    summaries = [
        (policy.name, summarize(trace, replay(trace, policy.decide(trace)), pricing))
        for policy in COMPARED
    ]
    reference = summaries[0][1].wasted_app_minutes

    table = Table(title=f"{trace.n_apps:,} apps over {trace.horizon / MINUTES_PER_DAY:g} days")
    table.add_column("Policy")
    for heading in ("Cold starts", "p75 app", "Always cold", "Waste", "Total"):
        table.add_column(heading, justify="right")
    for name, summary in summaries:
        table.add_row(
            name,
            f"{summary.cold_starts:,}",
            f"{dict(summary.cold_start_pct_by_app_percentile)[75]:.2f}%",
            f"{summary.always_cold_app_pct:.2f}%",
            f"{100.0 * summary.wasted_app_minutes / reference:.1f}%" if reference else "n/a",
            f"${summary.total_usd:,.0f}",
        )
    console.print(table)
    console.print(f"[dim]waste is app-minutes relative to {COMPARED[0].name}[/dim]")
    console.print(f"[dim]trace  {trace.digest()}[/dim]")


@app.command()
def evaluate(
    trace_dir: Annotated[
        Path, typer.Argument(help="Processed trace directory.")
    ] = DEFAULT_TRACE,
    profile: Annotated[Path, typer.Option(help="Cost profile TOML.")] = DEFAULT_PROFILE,
    cold_start_ms: Annotated[
        float, typer.Option(min=0.0, help="Latency each cold start adds (AWS Python ~600).")
    ] = 600.0,
    train_days: Annotated[
        int, typer.Option(min=1, help="Fit on the first N days, score on the rest.")
    ] = 7,
) -> None:
    """Score the learned policy on held-out days, across latency valuations."""
    pricing = Pricing(
        model=_load_profile(profile),
        cold_start_latency=Seconds(cold_start_ms / MILLISECONDS_PER_SECOND),
    )
    trace = _load_trace(trace_dir, None)
    split = train_days * MINUTES_PER_DAY
    if split >= trace.horizon:
        console.print(f"[red]no days left to score[/red] after {train_days} training days")
        raise typer.Exit(code=1)
    for comparison in compare_held_out(trace, split, pricing):
        table = Table(title=f"${comparison.usd_per_cold_start_second:g} per cold-start second")
        table.add_column("Policy")
        for heading in ("Cost", "Cold starts", "p75 app", "Learned saves (95% CI)"):
            table.add_column(heading, justify="right")
        for score in comparison.scores:
            saving = score.learned_saving_pct
            table.add_row(
                score.policy,
                f"${score.usd:,.0f}",
                f"{score.cold_starts:,}",
                f"{score.p75_cold_pct:.2f}%",
                f"{saving.estimate:.1f}% [{saving.low:.1f}, {saving.high:.1f}]",
            )
        console.print(table)


def _held_out_split(trace: Trace, train_days: int) -> int:
    """Return the first scored minute, or exit if no day is left to score."""
    split = train_days * MINUTES_PER_DAY
    if split >= trace.horizon:
        console.print(f"[red]no days left to score[/red] after {train_days} training days")
        raise typer.Exit(code=1)
    return split


def _render_pool(comparison: PoolComparison, title: str, horizon: int) -> None:
    """Print one pool's held-out scores, first policy as the reference for cuts."""
    table = Table(title=title)
    table.add_column("Policy")
    reference = comparison.scores[0].policy.split(" + ")[-1]
    for heading in (
        "Cold starts",
        "p75 app",
        "Mean GiB",
        "Overflow",
        f"{reference} cuts (95% CI)",
    ):
        table.add_column(heading, justify="right")
    for score in comparison.scores:
        cut = score.learned_reduction_pct
        table.add_row(
            score.policy,
            f"{score.cold_starts:,}",
            f"{score.p75_cold_pct:.2f}%",
            f"{score.mean_gib:,.0f}",
            f"{score.overflow_gib_minutes / horizon:,.1f}",
            f"{cut.estimate:.1f}% [{cut.low:.1f}, {cut.high:.1f}]",
        )
    console.print(table)


@app.command()
def pool(
    capacity_gib: Annotated[
        list[float],
        typer.Argument(help="Pool sizes to score, GiB of memory shared by all apps."),
    ],
    trace_dir: Annotated[Path, typer.Option(help="Processed trace directory.")] = DEFAULT_TRACE,
    train_days: Annotated[
        int, typer.Option(min=1, help="Tune on the first N days, score on the rest.")
    ] = 7,
    days: Annotated[
        int | None, typer.Option(min=2, help="Use only the first N days of the trace.")
    ] = None,
) -> None:
    """Score policies on held-out days when every app shares one memory pool."""
    trace = _load_trace(trace_dir, days)
    split = _held_out_split(trace, train_days)
    for capacity in capacity_gib:
        comparison = compare_pool(trace, split, capacity)
        title = (
            f"{capacity:g} GiB pool; tuned on training days: shadow price "
            f"{comparison.shadow_price:g} GiB-min, {comparison.eviction} eviction"
        )
        _render_pool(comparison, title, trace.horizon)
    console.print("[dim]overflow is GiB above capacity, averaged over minutes[/dim]")
    console.print(f"[dim]trace  {trace.digest()}[/dim]")


@app.command()
def rl(  # noqa: PLR0913, PLR0917
    capacity_gib: Annotated[float, typer.Argument(help="GiB of memory shared by all apps.")],
    shadow_price: Annotated[
        float,
        typer.Option(
            min=0.0,
            help="GiB-minutes per cold start for the windows; `prewarm pool` tunes one.",
        ),
    ],
    trace_dir: Annotated[Path, typer.Option(help="Processed trace directory.")] = DEFAULT_TRACE,
    train_days: Annotated[
        int, typer.Option(min=1, help="Train on the first N days, score on the rest.")
    ] = 7,
    days: Annotated[
        int | None, typer.Option(min=2, help="Use only the first N days of the trace.")
    ] = None,
    iterations: Annotated[
        int, typer.Option(min=1, help="Evolution-strategies iterations.")
    ] = DEFAULT_TRAINING.iterations,
) -> None:
    """Train an eviction policy by reinforcement learning, then score it on held-out days."""
    trace = _load_trace(trace_dir, days)
    split = _held_out_split(trace, train_days)
    config = replace(DEFAULT_TRAINING, iterations=iterations)
    trained, tuned, comparison = compare_rl(
        trace, split, capacity_gib, shadow_price, config=config
    )

    grid = Table(title="Control: evict by predicted minutes^a x GiB, same training replay")
    for heading in ("a", "Cold starts"):
        grid.add_column(heading, justify="right")
    for exponent, cold in tuned.tried:
        mark = " (chosen)" if exponent == tuned.exponent else ""
        grid.add_row(f"{exponent:g}{mark}", f"{cold:,}")
    console.print(grid)

    progress = Table(title="Training: cold starts on the sampled training apps")
    for heading in ("Iteration", "Center", "Best so far"):
        progress.add_column(heading, justify="right")
    progress.add_row("start", f"{trained.start:,}", f"{trained.start:,}")
    for step in trained.steps:
        progress.add_row(str(step.iteration), f"{step.center:,}", f"{step.best:,}")
    console.print(progress)

    weights = Table(title="Learned weights (forecast eviction is -0.71 on rows 2 and 4)")
    weights.add_column("Feature")
    weights.add_column("Weight", justify="right")
    for feature, weight in zip(FEATURES, trained.weights, strict=True):
        weights.add_row(feature, f"{weight:+.3f}")
    console.print(weights)

    title = f"{capacity_gib:g} GiB pool; shadow price {shadow_price:g} GiB-min, held-out days"
    _render_pool(comparison, title, trace.horizon)
    console.print(f"[dim]trace  {trace.digest()}[/dim]")
