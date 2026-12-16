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

When all apps share one memory pool, keeping one warm can evict another. The
learned policy prices memory by how scarce it is and, when the pool is full,
evicts the app predicted to leave its memory unused longest. Tuned on week 1,
it halves week-2 cold starts against the best baseline at every pool size:

| Pool | Learned | Best baseline | Cut (95% CI) |
|---|---|---|---|
| 1,000 GiB | 3,578,654 | 7,373,601, hybrid + LRU | 51.5% [50.4, 52.6] |
| 1,500 GiB | 300,111 | 840,002, hybrid + LRU | 64.3% [62.7, 65.8] |
| 2,200 GiB | 24,703 | 50,642, keep forever + LRU | 51.2% [50.1, 52.3] |

Against FaasCache, which keeps every app until it is evicted by
Greedy-Dual-Size-Frequency, the cut is 59-85%. Details and caveats:
[`docs/shared-pool.md`](docs/shared-pool.md).

### Eviction learned by reinforcement learning

Which app to evict is a sequential decision: its cost arrives only when the
evicted app is called again. An eviction policy trained by evolution
strategies on week 1, learning only from cold starts, beats the hand-built
rule above on week 2 in every pool:

| Pool | RL policy | Cut vs hand-built rule (95% CI) | Cut vs one tuned exponent (95% CI) |
|---|---|---|---|
| 1,000 GiB | 3,410,028 | 4.7% [3.5, 5.9] | 0.7% [0.2, 1.3] |
| 1,500 GiB | 282,564 | 5.8% [4.8, 6.8] | 0.5% [-0.8, 1.9] |
| 2,200 GiB | 24,023 | 2.8% [1.8, 3.7] | 2.4% [1.5, 3.4] |

The last column is a control. The trained policy weighs an app's size more
heavily than its predicted time to the next call, so we also tuned a rule
that does only that: evict the largest minutes^a x GiB. At 1,000 and
1,500 GiB that one number gets 85-91% of RL's gain and is the better choice.
At 2,200 GiB it gets 11%, and RL's other features are what help. Details:
[`docs/rl-eviction.md`](docs/rl-eviction.md).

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
policy, with no off-policy estimation. Reinforcement learning is unnecessary
for the windows; the reasons are in
[`docs/learned-policy.md`](docs/learned-policy.md#it-is-not-reinforcement-learning).

It can pay off where decisions interact, as the next section explains.

## Where reinforcement learning is used

The project makes two kinds of decision, and only one of them uses RL:

| Decision | Made by | Uses RL? |
|---|---|---|
| How long to keep an idle app loaded, and when to reload it | [`learned.py`](src/prewarm/learned.py): predict the next gap, then pick the cheapest window exactly | No. Each window affects only its own gap, so it can be priced exactly without trial and error |
| Which app to evict when the shared pool is full | [`rl.py`](src/prewarm/rl.py): a policy trained by evolution strategies | Yes |

Eviction suits RL because one choice changes what happens later. Evicting an
app frees room for others, but it costs a cold start only when that app is
called again, which may be minutes or days afterwards. In RL terms:

- **Environment.** The shared-pool simulator in
  [`pool.py`](src/prewarm/pool.py) replays week 1 of the trace minute by
  minute. Whenever the loaded apps exceed the pool at the end of a minute, it
  asks the policy what to evict.
- **State.** For each loaded app there are eight features, all computed from
  its past only. They include its predicted minutes to its next call (median,
  75th and 90th percentile), its size in GiB, how long it has been idle, its
  chance of a call within 10 minutes, how much history it has, and how long
  its keep-warm window has left.
- **Action.** The policy gives each loaded app a score, a weighted sum of its
  features. It evicts the lowest-scoring app and repeats until the rest fit.
- **Reward.** Minus the total number of cold starts over the replay. A bad
  eviction is charged whenever its cost arrives, without anything reading the
  future.
- **Learning.** Evolution strategies start from the weights of the hand-built
  forecast rule. Each round tries 12 nearby weight vectors (6 random changes
  and their mirror images), replays training with each one, and moves toward
  those with fewer cold starts. This runs for 20 rounds. The policy has only
  eight weights and the reward is one number per replay, so this black-box
  search is simpler than value-based RL and runs replays in parallel.
- **Testing.** The learned weights are frozen, and week 2 is replayed once
  with them. No learning happens on the test week.

The result is eight numbers. In every pool, the largest weight is on app
size, so the policy evicts big apps sooner than the hand-built rule would.
RL is not the only way to get there: in the two smaller pools, a rule with
one tuned number does nearly as well
([results](#eviction-learned-by-reinforcement-learning)). Run both with
`prewarm rl` (see [Usage](#usage)). The method and caveats are in
[`docs/rl-eviction.md`](docs/rl-eviction.md).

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
| `prewarm pool 1500` | The same with every app sharing a 1,500 GiB pool; about 15 minutes per pool size on 10 cores |
| `prewarm rl 1500 --shadow-price 30` | Train an eviction policy by RL and tune the one-exponent control on week 1, score both on week 2; up to 2.5 hours |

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
| [`docs/shared-pool.md`](docs/shared-pool.md) | Shared memory limit: replay rules, eviction rules, results |
| [`docs/rl-eviction.md`](docs/rl-eviction.md) | Eviction learned by reinforcement learning: method, result, what it learned |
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
  rl.py         eviction policy trained by evolution strategies
  policy.py     the Policy protocol and fixed timeouts
  hybrid.py     hybrid histogram baseline (ATC 2020)
  learned.py    learned policy and break-even baseline
  evaluate.py   held-out comparison with bootstrap intervals
  cost.py       the cost model every policy is scored against
  report.py     per-app results -> percentiles and dollars
  cli.py        command-line interface
profiles/       platform price profiles (TOML)
scripts/        cross-check against the FaasCache authors' simulator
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
  FaasCache is implemented only as an eviction rule in a single shared pool.
  That rule matches the authors' simulator within 0.25% once two documented
  differences are removed.

The full list is in [`docs/simulator.md`](docs/simulator.md#known-limitations).

## Roadmap

- [x] Sourced cost model and research survey
- [x] Verified trace ingest
- [x] Deterministic replay simulator
- [x] Fixed and hybrid histogram baselines, checked against the paper
- [x] Learned policy, evaluated on a held-out week
- [x] A shared memory limit, so one app's warmth can evict another's, with
      FaasCache's eviction rule as a baseline
- [x] Eviction by predicted next arrival, revised while an app is idle
- [x] Cross-check FaasCache against `faascache-sim`
- [x] Eviction policy trained by reinforcement learning, scored on a held-out week
- [x] Control for the RL policy: one tuned exponent, scored on the same week
- [ ] Full hybrid (ARIMA) baseline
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
