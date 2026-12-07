"""Command-line entry point for the prewarm toolkit."""

import tomllib
from pathlib import Path
from typing import Annotated, Final

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from prewarm import __version__
from prewarm.cost import CostModel
from prewarm.units import SECONDS_PER_HOUR, Mebibytes, Seconds, Usd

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
