# serverless-prewarm-rl

**Learned keep-warm control for serverless functions.** Offline reinforcement
learning on real production invocation traces, scored against published
keep-alive baselines under an explicit dollar cost model.

[![CI](https://github.com/SaharshK29/serverless-prewarm-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/SaharshK29/serverless-prewarm-rl/actions/workflows/ci.yml)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> **Status: pre-alpha.** Ingest, a deterministic replay simulator, and the
> fixed and hybrid-histogram baselines work on the full Azure 2019 trace and
> land close to the published figures. A learned policy beats cost-tuned
> baselines on a held-out week. Nothing has run on a live platform. See [Roadmap](#roadmap) and
> [What is not yet true](#what-is-not-yet-true).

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

- **A deterministic trace-replay simulator.** Same trace, same policy, same
  numbers — bit-identical, checked by digest. Replays all 90.6M app-minutes of
  the 2019 trace in about a second. Everything else depends on this.
- **Published baselines, reimplemented.** Fixed 10-minute TTL, the
  [hybrid histogram policy](https://files.usenix.org/s3fs-public/cdn/atc20-shahrad.pdf)
  (USENIX ATC 2020), and [FaasCache](https://github.com/aFuerst/faascache-sim)'s
  caching formulation — all scored under one cost model with one metric
  definition.
- **A policy learned offline.** Trained on logged traces and scored by exact
  replay on held-out ones, with confidence intervals produced *before* any
  claim of improvement.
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

Cold-start rate of the 75th-percentile app on week 1 of the trace, the window
Shahrad et al. (ATC 2020) simulate, with waste relative to the fixed policy:

| Policy | Paper | This repo | Waste |
|---|---|---|---|
| Fixed 10-minute keep-alive | 50.3% | 52.60% | 100% |
| Hybrid histogram, 4 h range | ~20% (stated as ~2.5x fewer) | 23.08% (2.28x fewer) | 97.8% |

The hybrid row is the number a learned policy has to beat. It omits the
paper's ARIMA component. Every figure compared, including two that do not
reproduce: [`docs/hybrid-histogram.md`](docs/hybrid-histogram.md).

> **Correction.** This README previously claimed a 50.00% match to the paper's
> 50.3%. That run used both weeks of the trace; the paper used one.

## The learned policy

Trained on week 1 and scored on week 2, it costs **13% to 26% less than the
cheapest tuned baseline** at each of seven latency valuations from $0.0001 to
$0.1 per cold-start second.

That is a platform operator's saving, not an AWS customer's: AWS bills
provisioned concurrency in five-minute blocks. It also turned out not to need
reinforcement learning, because keeping an app warm does not change when
requests arrive. Results, caveats and ablations:
[`docs/learned-policy.md`](docs/learned-policy.md).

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

Build the trace and replay it. Downloading the 145 MB archive is the only
manual step; `ingest` refuses it unless its sha256 matches the pinned value.

```bash
curl -sSL --fail -o data/raw/azurefunctions_dataset2019.tar.xz \
  https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz
uv run prewarm ingest                    # ~40 s, ~3 GB RAM
uv run prewarm simulate --keep-alive 10  # ~1 s replay
uv run prewarm compare                   # every baseline, week 1
uv run prewarm evaluate                  # learned policy, held-out week 2 (slow)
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
  ingest.py    raw archive -> verified, sorted app-minute parquet + manifest
  trace.py     the replayable Trace; every invariant checked at construction
  policy.py    the Policy protocol, Windows, and the fixed keep-alive baseline
  hybrid.py    the hybrid histogram baseline (compiled with numba)
  learned.py   next-gap prediction plus the exact cheapest window
  evaluate.py  held-out comparison with bootstrap intervals
  arrays.py    array types for the compiled kernels
  simulator.py vectorized replay: cold starts and wasted residency per app
  report.py    per-app results -> percentiles and dollars
  cli.py       command-line entry point
docs/
  simulator.md         replay semantics, validation, determinism, limitations
  hybrid-histogram.md  hybrid baseline: reproduction, open choices, limitations
  learned-policy.md    learned policy: held-out result, ablations, caveats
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
(CC-BY 4.0, no registration), both acquired and measured.

**`AzureFunctionsDataset2019` is primary** — 46,412 functions across 17,577
apps on day 1, which is the population that per-function heterogeneity claims
need, and it is what the ATC 2020 paper used.
**`AzureFunctionsInvocationTrace2021` is the validation set** — only 119 apps
and 424 functions, but with exact per-invocation timestamps, so it can measure
how much 2019's 1-minute binning distorts idle-time estimates.

That ordering is the reverse of what the secondary literature implied; the
2021 file is the small experimental subset, not the 20,809-app trace its
documentation describes. Measured counts, schemas, checksums and the
non-obvious extraction tooling: [`data/SOURCES.md`](data/SOURCES.md) and
[`docs/research/01-datasets.md`](docs/research/01-datasets.md).

Nothing under `data/` is committed. Everything is reproducible from its
original source with a recorded checksum.

## Roadmap

| Phase | Deliverable | Gate |
|---|---|---|
| 0 | Cost model, research foundation, CI | **done** |
| 1 | Trace ingest with checksums | **done** — totals match an independent measurement exactly |
| 2 | Deterministic replay simulator | **done** — identical digests across independent rebuilds |
| 3 | Fixed-TTL + hybrid histogram baselines | **done, without ARIMA** — most published figures reproduce closely; [two do not](docs/hybrid-histogram.md#reproduction) |
| 4 | Learned policy, held-out evaluation | **done** — paired 95% CIs exclude zero against every baseline; exact replay [replaced RL and off-policy estimation](docs/learned-policy.md#it-is-not-reinforcement-learning) |
| 5 | Decision service with a non-ML safety shield | shadow-mode delta on held-out traces |

## What is not yet true

Stated plainly, because a pre-alpha README that reads like a finished product
is worthless:

- The hybrid histogram baseline has no ARIMA component, and the FaasCache
  baseline is not implemented.
- The learned policy has been scored on one held-out week of one trace, in
  simulation only.
- The 2021 trace is acquired but not ingested; the binning-distortion study
  it enables has not been run.
- Dollar figures assume app-level residency, so they are a lower bound for
  AWS's one-request-per-instance model. See
  [known limitations](docs/simulator.md#known-limitations).
- GCP Cloud Run idle pricing is not yet derived, so no Cloud Run profile ships.

What *does* exist: a sourced cost model with the arithmetic shown, a verified
and reproducible trace, a replay simulator, two published baselines checked
against their paper, and a repository where `make ci` is green.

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
