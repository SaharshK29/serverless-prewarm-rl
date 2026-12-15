r"""Cross-check prewarm's GDSF pool replay against faascache-sim's GD scheduler.

faascache-sim is the FaasCache authors' simulator (Fuerst & Sharma, ASPLOS
2021). Both run the same synthetic traces: one call per minute, Zipf-like
popularity, every app kept until evicted, and one cold-start cost for all.

They differ in two ways, and this script measures each:

- On a miss, faascache-sim evicts until it has freed the new container's
  whole size, even when part of that is already free. prewarm evicts only
  until the new app fits. `EvictToFit` switches faascache-sim to that rule.
- Equal priorities are common when sizes are equal. prewarm breaks ties by
  app index, so the traces shuffle which index gets which popularity.

With both differences removed the two agree to within a fraction of a percent.

Usage, after reading the files it imports (`LambdaScheduler.py`,
`Container.py`, `LambdaData.py`, `TraceGen.py`):

    git clone https://github.com/aFuerst/faascache-sim /tmp/faascache-sim
    git -C /tmp/faascache-sim checkout 25110b6f378cdc0384adc712d7885509ecd1450e
    uv run --with pandas --with scipy python -I scripts/crosscheck_faascache.py \
        /tmp/faascache-sim/code/split /tmp/faascache-logs
"""

import heapq
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

from prewarm.policy import Windows
from prewarm.pool import FOREVER, Eviction, replay
from prewarm.trace import Trace

APPS = 60
MINUTES = 3000
SEEDS = 5
CAPACITY_MB = 256 * 12
MIXED_SIZES_MB = (128, 256, 512, 1024)


def _scheduler_classes(split_dir: Path) -> tuple[type, type, type]:
    """Import faascache-sim's scheduler, and a variant that evicts only to fit."""
    sys.path.insert(0, str(split_dir))
    from LambdaData import LambdaData  # noqa: PLC0415
    from LambdaScheduler import LambdaScheduler  # noqa: PLC0415

    class EvictToFit(LambdaScheduler):
        """faascache-sim's GD, evicting only until the new container fits."""

        def Eviction_Priority_Based(  # noqa: N802
            self, to_free: int, eviction_target: float
        ) -> tuple[list[Any], list[Any]]:
            del eviction_target
            save: list[Any] = []
            evicted: list[Any] = []
            need = self.mem_used + to_free - self.mem_capacity
            while need > 0 and self.ContainerPool:
                victim = heapq.heappop(self.ContainerPool)
                if victim in self.running_c:
                    save.append(victim)
                else:
                    evicted.append(victim)
                    need -= victim.metadata.mem_size
            return save, evicted

    return LambdaData, LambdaScheduler, EvictToFit


def _calls(seed: int, *, shuffle: bool) -> list[int]:
    """Return which app is called in each minute."""
    rng = random.Random(seed)  # noqa: S311
    weights = [1.0 / (k + 1) for k in range(APPS)]
    if shuffle:
        rng.shuffle(weights)
    return [rng.choices(range(APPS), weights)[0] for _ in range(MINUTES)]


def _prewarm_cold_starts(calls: list[int], sizes_mb: list[int]) -> int:
    events = sorted({(app, minute) for minute, app in enumerate(calls)})
    n = len(events)
    trace = Trace(
        app=np.array([app for app, _ in events], dtype=np.int32),
        minute=np.array([minute for _, minute in events], dtype=np.int32),
        count=np.ones(n, dtype=np.int64),
        memory_mb=np.array(sizes_mb, dtype=np.float64),
        horizon=MINUTES,
    )
    forever = Windows(
        pre_warm=np.zeros(n, dtype=np.int32), keep_alive=np.full(n, FOREVER, dtype=np.int32)
    )
    return int(replay(trace, forever, CAPACITY_MB / 1024.0, Eviction.GDSF).cold_starts.sum())


def _faascache_cold_starts(  # noqa: PLR0913, PLR0917
    data_cls: type,
    scheduler_cls: type,
    calls: list[int],
    sizes_mb: list[int],
    run: str,
    log_dir: Path,
) -> int:
    # Runs take 2 ms, 1 ms of which is the cold-start cost, so it is equal for all.
    scheduler = scheduler_cls(
        policy="GD", mem_capacity=CAPACITY_MB, num_funcs=APPS, run=run, log_dir=str(log_dir)
    )
    kinds = [data_cls(f"f{a}", sizes_mb[a], 2, 1) for a in range(APPS)]
    for minute, app in enumerate(calls):
        scheduler.runActivation(kinds[app], t=minute * 60_000)
    scheduler.PerformanceLog.close()
    if sum(scheduler.capacity_misses.values()):
        msg = "faascache-sim dropped calls; the pool is too small for this check"
        raise RuntimeError(msg)
    log = Path(scheduler.PerfLogFName).read_text(encoding="utf-8").splitlines()
    return sum(line.endswith(",miss") for line in log)


def main() -> None:
    """Print total cold starts from both simulators for each setting."""
    split_dir, log_dir = Path(sys.argv[1]), Path(sys.argv[2])
    log_dir.mkdir(parents=True, exist_ok=True)
    data_cls, published, evict_to_fit = _scheduler_classes(split_dir)
    variants = (
        ("as published", published, False),
        ("popularity shuffled", published, True),
        ("shuffled, evict to fit", evict_to_fit, True),
    )
    for label, mixed in (("equal sizes", False), ("mixed sizes", True)):
        for variant, scheduler_cls, shuffle in variants:
            ours = theirs = 0
            for seed in range(SEEDS):
                sizer = random.Random(1000 + seed)  # noqa: S311
                sizes = [sizer.choice(MIXED_SIZES_MB) if mixed else 256 for _ in range(APPS)]
                calls = _calls(seed, shuffle=shuffle)
                ours += _prewarm_cold_starts(calls, sizes)
                theirs += _faascache_cold_starts(
                    data_cls, scheduler_cls, calls, sizes, f"{seed}{shuffle}", log_dir
                )
            print(  # noqa: T201
                f"{label:12} {variant:24} prewarm {ours:6,}  faascache-sim {theirs:6,}  "
                f"difference {100 * (ours - theirs) / theirs:+.2f}%"
            )


if __name__ == "__main__":
    main()
