# prewarm

**Cost-optimal keep-warm windows for serverless functions, learned from
production traces and tested on a held-out week.**

[![CI](https://github.com/SaharshK29/serverless-prewarm-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/SaharshK29/serverless-prewarm-rl/actions/workflows/ci.yml)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Status: research](https://img.shields.io/badge/status-research-orange)](#limitations)

A serverless platform keeps each idle function loaded for a fixed time in case
another request arrives. `prewarm` replaces that timeout with a per-app,
per-decision window: when to unload, when to reload, and when to give up. It
learns from historical invocation traces and minimizes one explicit cost: idle
memory plus the latency of cold starts.

## Results

Trained and tuned on week 1 of the public Azure Functions 2019 trace (24,274
apps), then scored once on week 2:

| Cold-start latency valued at | Learned | Best tuned baseline | Saving (95% CI) |
|---|---|---|---|
| $0.0001 / s | $2,518 | $3,229 | 22.0% [21.6, 22.5] |
| $0.001 / s | $3,158 | $4,022 | 21.5% [20.8, 22.1] |
| $0.01 / s | $4,114 | $4,738 | 13.2% [12.8, 13.6] |
| $0.1 / s | $6,172 | $7,517 | 17.9% [17.4, 18.4] |

At each latency valuation, the baseline column shows the cheapest on week 2
of four competitors: a fixed timeout and the hybrid histogram policy of
[Shahrad et al. (ATC 2020)](https://www.usenix.org/conference/atc20/presentation/shahrad),
each tuned on week 1; the hybrid policy as published; and a break-even rule.
The learned policy wins at all seven valuations tested. All seven, the ablations and the method:
[`docs/learned-policy.md`](docs/learned-policy.md).

**Scope.** These are savings a platform operator could make, measured in
simulation. They are not savings on an AWS bill: AWS sells provisioned
concurrency in five-minute blocks, too coarse for these windows. The policy
minimizes total cost, not cold starts: at valuations up to $0.001/s, the
75th-percentile app sees more cold starts than under the published hybrid
policy.

### With a shared memory limit

When all apps share one memory pool, keeping one warm can evict another.
Pricing memory by how scarce it is, with the price and eviction rule tuned on
week 1, cuts week-2 cold starts against the best baseline at every pool size:

| Pool | Learned | Best baseline | Cut (95% CI) |
|---|---|---|---|
| 1,000 GiB | 4,588,359 | 7,373,601, hybrid + LRU | 37.8% [36.5, 39.1] |
| 1,500 GiB | 341,033 | 840,002, hybrid + LRU | 59.4% [57.5, 61.3] |
| 2,200 GiB | 39,243 | 50,642, keep forever + LRU | 22.5% [19.5, 25.5] |

FaasCache's eviction rule (GDSF) is among the baselines. Details and caveats:
[`docs/shared-pool.md`](docs/shared-pool.md).

## Why a learned window helps

A fixed timeout is wrong in both directions at once. At AWS's provisioned
concurrency rate, an hour of keeping a 1 GiB function warm costs as much as
8,000 short requests. Most apps in the Azure trace are invoked too rarely to
justify that, while others follow timers to the minute and could be reloaded
just before they fire.

Requests arrive whether or not a function is warm, so each keep-warm decision
affects only its own gap. That makes the problem simpler than it looks:

1. **Predict** the distribution of each app's next gap from its own history,
   blended with a prior learned across all apps.
2. **Choose** the window that minimizes expected cost under that
   distribution. One pass finds the exact optimum, so a new price needs no
   retraining.

The same property means replaying a trace gives the exact outcome of any
policy, with no off-policy estimation. Reinforcement learning, which this
project set out to apply, turned out to be unnecessary; the reasons are in
[`docs/learned-policy.md`](docs/learned-policy.md#it-is-not-reinforcement-learning).
A shared memory limit makes decisions interact, but what is left to gain
there is predicting next arrivals, which is still supervised learning
([`docs/shared-pool.md`](docs/shared-pool.md#does-this-need-reinforcement-learning)).

## Quickstart

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/SaharshK29/serverless-prewarm-rl
cd serverless-prewarm-rl
make setup
```

Download the trace (145 MB, CC-BY 4.0) and build it. `ingest` refuses any
archive whose sha256 differs from the pinned value.

```bash
curl -sSL --fail -o data/raw/azurefunctions_dataset2019.tar.xz \
  https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz
uv run prewarm ingest     # ~40 s, ~3 GB RAM
```

## Usage

| Command | What it does |
|---|---|
| `prewarm cost PROFILE` | Price idle warmth against requests for a platform |
| `prewarm simulate --keep-alive 10` | Replay one fixed timeout over the trace |
| `prewarm compare` | Score every baseline on week 1, as the ATC 2020 paper does |
| `prewarm evaluate` | Train on week 1, score the learned policy and baselines on week 2; several minutes |
| `prewarm pool 1500` | The same with every app sharing a 1,500 GiB pool; about 30 minutes per pool size |

Prices come from TOML profiles in [`profiles/`](profiles/). Every price needs
a source URL, and the profile does not load without one. Pass
`--cold-start-ms` to change the latency each cold start adds; the default is
600 ms, typical of Python on AWS Lambda.

## Reproducibility

- **Deterministic.** Replay has no randomness. Trace and result digests are
  printed with every run, so two runs can be compared exactly.
- **Held out.** Every setting was chosen on days 1-7. Week 2 was scored once,
  after everything was frozen.
- **Checked against the paper.** The baselines reproduce most figures from
  Shahrad et al.; [two do not](docs/hybrid-histogram.md#reproduction), and the
  write-up says which and by how much.
- **Hard to flatter.** Policies are scored under
  [strict rules](docs/learned-policy.md#strict-scoring) that remove an
  advantage minute-level data would otherwise hand an optimizer.

## Documentation

| Document | Contents |
|---|---|
| [`docs/learned-policy.md`](docs/learned-policy.md) | Method, held-out results, ablations, caveats |
| [`docs/shared-pool.md`](docs/shared-pool.md) | Shared memory limit: replay rules, results, the case against RL |
| [`docs/hybrid-histogram.md`](docs/hybrid-histogram.md) | Baseline reproduction against the ATC 2020 paper |
| [`docs/simulator.md`](docs/simulator.md) | Replay rules, validation, known limitations |
| [`docs/research/`](docs/research/) | Datasets, prior work, sourced cost model |
| [`data/SOURCES.md`](data/SOURCES.md) | Dataset provenance and checksums |

## Project structure

```
src/prewarm/
  ingest.py     raw archive -> verified, sorted app-minute trace
  trace.py      the replayable trace; invariants checked on construction
  simulator.py  replay: cold starts and idle minutes per app
  pool.py       replay with one shared memory pool and eviction
  policy.py     the Policy protocol and fixed timeouts
  hybrid.py     hybrid histogram baseline (ATC 2020)
  learned.py    learned policy and break-even baseline
  evaluate.py   held-out comparison with bootstrap intervals
  cost.py       the cost model every policy is scored against
  report.py     per-app results -> percentiles and dollars
  cli.py        command-line interface
profiles/       platform price profiles (TOML)
tests/          tests, including exhaustive checks of the optimizer
```

## Limitations

- **Simulation only.** Nothing has run on a live platform.
- **One trace, one held-out week.** Confidence intervals cover which apps
  were sampled, not how a different week or workload would behave.
- **Minute resolution.** The 2019 trace bins invocations by minute, so
  sub-minute behaviour is invisible.
- **Simplified costs.** Execution time is taken as zero, reloading is free,
  one image serves all of an app's concurrent requests, and every app shares
  one cold-start latency.
- **Incomplete baselines.** The hybrid policy lacks its ARIMA component, and
  FaasCache is implemented only as an eviction rule in a single shared pool,
  not yet checked against its reference simulator.

The full list is in [`docs/simulator.md`](docs/simulator.md#known-limitations).

## Roadmap

- [x] Sourced cost model and research survey
- [x] Verified trace ingest
- [x] Deterministic replay simulator
- [x] Fixed and hybrid histogram baselines, checked against the paper
- [x] Learned policy, evaluated on a held-out week
- [x] A shared memory limit, so one app's warmth can evict another's, with
      FaasCache's eviction rule as a baseline
- [ ] Eviction by predicted next arrival, revised while an app is idle
- [ ] Cross-check FaasCache against `faascache-sim`; full hybrid (ARIMA) baseline
- [ ] Measure minute-binning error with the 2021 trace's exact timestamps
- [ ] Decision service with a non-learned safety fallback

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). `make ci` runs every check CI runs:
lint, formatting, strict type checking and tests. A performance claim needs
its baseline, trace checksum, cost profile and confidence interval.

## Citation

If you use this software, cite it through [`CITATION.cff`](CITATION.cff)
(GitHub's "Cite this repository" button), together with the work it builds on:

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
```

## Acknowledgements

The Azure Functions traces are published by Microsoft Azure in the
[AzurePublicDataset](https://github.com/Azure/AzurePublicDataset) under
CC-BY 4.0.

## License

MIT. See [LICENSE](LICENSE).
