# serverless-prewarm-rl

**Learned keep-warm control for serverless functions.** Offline reinforcement
learning on real production invocation traces, scored against published
keep-alive baselines under an explicit dollar cost model.

[![CI](https://github.com/SaharshK29/serverless-prewarm-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/SaharshK29/serverless-prewarm-rl/actions/workflows/ci.yml)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> **Status: pre-alpha.** The cost model and research foundation are in place.
> The trace ingest, simulator, baselines and policy are not written yet. See
> [Roadmap](#roadmap) and [What is not yet true](#what-is-not-yet-true).

## The problem

Every serverless platform makes the same bet on your behalf: hold an idle
function in memory for a fixed window — AWS about 15 minutes, OpenWhisk 10 —
and hope the next request arrives before it expires. One fixed timeout for
workloads whose invocation rates differ by six orders of magnitude.

The cost of getting it wrong, computed from published AWS rates at 1 GiB
(full arithmetic in [`docs/research/03-cost-model.md`](docs/research/03-cost-model.md)):

| | Cost |
|---|---|
| One idle warm hour | $0.015000 |
| One 100 ms request | $0.00000187 |
| One 600 ms Python cold start, valued at $0.001/latency-second | $0.000600 |

Two consequences:

1. **An idle warm hour costs about as much as 8,000 short requests.** For a
   function invoked a few hundred times an hour, warmth dominates the bill.
2. **An hour of warmth only pays for itself if it prevents ~25 cold starts.**
   Most functions in the public Azure trace are nowhere near that rate.

So on pure dollars, pre-warming usually loses — which is exactly why the
latency valuation is the dominant term and why every result here is reported
as a **curve over the cost of latency**, never a single number.

## What this is

A reproducible harness plus a learned policy:

- **A deterministic trace-replay simulator.** Same trace, same seed, same
  numbers — bit-identical. Everything else depends on this.
- **Published baselines, reimplemented.** Fixed 10-minute TTL, the
  [hybrid histogram policy](https://files.usenix.org/s3fs-public/cdn/atc20-shahrad.pdf)
  (USENIX ATC 2020), and [FaasCache](https://github.com/aFuerst/faascache-sim)'s
  caching formulation — all scored under one cost model with one metric
  definition.
- **An offline-RL policy with off-policy evaluation.** Trained on logged
  traces, with doubly-robust estimates and confidence intervals produced
  *before* any claim of improvement.
- **An explicit, sourced cost model.** `CostModel.source_url` is a required
  field. A price without a published rate card behind it does not load.

### The gap it targets

Surveyed in [`docs/research/02-baselines.md`](docs/research/02-baselines.md).
Every published learned approach to this problem trains **online**, against a
live cluster or synthetic load. None estimates the effect of a candidate policy
from logged data with confidence intervals before deploying it — the normal
requirement anywhere exploration is expensive. And no public harness runs the
competing heuristics head-to-head on the same trace with the same metric
definitions.

## The baseline to beat

The fixed 10-minute keep-alive yields a **50.3% cold-start rate at the
75th-percentile application** (Shahrad et al., ATC 2020). The hybrid histogram
policy improves substantially on that at equal or lower memory; the exact
figure is [currently contradicted across secondary sources](docs/research/02-baselines.md#contradicted--resolve-before-quoting)
and is deliberately not quoted here until it is read off the paper.

## Quickstart

```bash
git clone https://github.com/SaharshK29/serverless-prewarm-rl
cd serverless-prewarm-rl
make setup
```

Price warmth against invocations for a platform profile:

```bash
uv run prewarm cost profiles/aws-lambda-provisioned-concurrency.toml
uv run prewarm cost profiles/aws-lambda-provisioned-concurrency.toml --hours 24
```

Run every gate CI runs:

```bash
make ci
```

## Layout

```
profiles/      platform cost profiles (TOML); every price carries a source URL
src/prewarm/
  units.py     branded primitives - Usd, Seconds, Mebibytes, GiB-seconds
  cost.py      the cost model all policies are scored against
  cli.py       command-line entry point
docs/research/
  01-datasets.md    Azure trace catalogue, schemas, licences, caveats
  02-baselines.md   prior art, the baseline algorithm, the novelty gap
  03-cost-model.md  sourced prices, latency figures, derived costs
data/          downloaded and derived traces (never committed)
tests/
```

## Data

The project uses the public
[Azure Functions traces](https://github.com/Azure/AzurePublicDataset)
(CC-BY 4.0, no registration). `AzureFunctionsInvocationTrace2021` is primary —
it is per-invocation, so idle times are exactly recoverable —
with `AzureFunctionsDataset2019` as the secondary dataset for baseline
comparability, since that is what the ATC 2020 paper used. Schemas, sizes and
known caveats: [`docs/research/01-datasets.md`](docs/research/01-datasets.md).

Nothing under `data/` is committed. Everything is reproducible from its
original source with a recorded checksum.

## Roadmap

| Phase | Deliverable | Gate |
|---|---|---|
| 0 | Cost model, research foundation, CI | **done** |
| 1 | Trace ingest with checksums; idle-time reconstruction | replayed row counts match source |
| 2 | Event-driven simulator | bit-identical replay under a fixed seed |
| 3 | Fixed-TTL + hybrid histogram baselines | cold-start counts reproduce published figures |
| 4 | Offline RL policy + doubly-robust off-policy evaluation | beats baselines with non-overlapping CIs |
| 5 | Decision service with a non-ML safety shield | shadow-mode delta on held-out traces |

## What is not yet true

Stated plainly, because a pre-alpha README that reads like a finished product
is worthless:

- No trace has been downloaded or ingested.
- The simulator does not exist.
- No baseline has been reimplemented or reproduced.
- No policy has been trained, and no performance claim is made anywhere in
  this repository.
- GCP Cloud Run idle pricing is not yet derived, so no Cloud Run profile ships.

What *does* exist: a sourced cost model with the arithmetic shown, a
contradiction in the secondary literature flagged rather than averaged over,
and a repository where `make ci` is green.

## Citing the inputs

```bibtex
@inproceedings{shahrad2020serverless,
  title     = {Serverless in the Wild: Characterizing and Optimizing the
               Serverless Workload at a Large Cloud Provider},
  author    = {Shahrad, Mohammad and Fonseca, Rodrigo and Goiri, {\'I}{\~n}igo
               and Chaudhry, Gohar and Batum, Paul and Cooke, Jason and
               Laureano, Eduardo and Tresness, Colby and Russinovich, Mark and
               Bianchini, Ricardo},
  booktitle = {USENIX ATC},
  year      = {2020}
}

@inproceedings{zhang2021faster,
  title     = {Faster and Cheaper Serverless Computing on Harvested Resources},
  author    = {Zhang, Yanqi and Goiri, {\'I}{\~n}igo and Chaudhry, Gohar and
               Fonseca, Rodrigo and Elnikety, Sameh and Delimitrou, Christina
               and Bianchini, Ricardo},
  booktitle = {SOSP},
  year      = {2021},
  doi       = {10.1145/3477132.3483580}
}
```

## License

MIT. See [LICENSE](LICENSE).
