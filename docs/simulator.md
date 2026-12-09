# Simulator

`prewarm.simulator.simulate` replays a trace under a policy's windows and
scores every app. It is vectorized numpy over the whole trace: the full 2019
dataset (90.6M app-minutes) replays in about 1.2 s with ~4.4 GB peak RSS.

## Semantics

These are locked by hand-computed tests in `tests/test_simulator.py`.

| Rule | Choice | Origin |
|---|---|---|
| Unit of residency | the **app**; its functions share one loaded image | Shahrad et al., ATC 2020 |
| Time | whole minutes | the 2019 dataset's resolution |
| Execution time | zero, so idle time = gap between active minutes | the paper's conservative assumption |
| First invocation of an app | always cold | nothing can be warm before any history |
| Several invocations in one minute | only the first can be cold | the app is loaded for the rest |
| Windows | after event *i*: unload, reload at +`pre_warm`, hold `keep_alive` | the paper's decision space |
| Warm condition | next gap *g* satisfies `pre_warm ≤ g ≤ pre_warm + keep_alive` | inclusive both ends |
| Wasted residency | `0` if *g* < `pre_warm`, else `min(g − pre_warm, keep_alive)` | loaded and idle |
| After an app's last event | *g* runs to the horizon, so waste is truncated at trace end | no charge past the data |

A fixed keep-alive of *k* minutes is the case `pre_warm = 0`, `keep_alive = k`.

These are the paper's rules. Learned policies are scored under
[stricter ones](learned-policy.md#strict-scoring), which minute binning cannot
flatter.

## Validation against the paper

Fixed keep-alive on the first week of the 2019 trace, the window the paper
simulates:

| | This simulator | Shahrad et al., ATC 2020 |
|---|---|---|
| 10 min, cold-start % of the 75th-percentile app | **52.60%** | **50.3%** |
| 60 min, same metric | **25.00%** | **25%** |
| 120 min, waste relative to 10 min | **+29.9%** | **almost +30%** |

The paper ran on the full internal dataset; the release is a sample that
Microsoft states is distributionally representative. Agreement on three
figures across two metrics is good evidence that these semantics match the
paper's. The hybrid policy is compared in
[`hybrid-histogram.md`](hybrid-histogram.md).

An earlier version of this page reported 50.00% against 50.3%. That run
covered both weeks, so the closer match was partly coincidence.

## Behaviour across keep-alive values

Full trace, AWS Provisioned Concurrency profile, 600 ms per cold start valued
at $0.001 per second:

| Keep-alive | Cold starts | p50 app | p75 app | Wasted GiB-s | Total $ |
|---|---|---|---|---|---|
| 0 min | 90,613,408 | 73.33% | 100.00% | 0 | 54,368 |
| 1 min | 28,408,559 | 50.00% | 99.97% | 873,386,940 | 20,684 |
| 5 min | 4,049,058 | 14.24% | 64.81% | 1,572,971,440 | 8,984 |
| 10 min | 2,109,812 | 7.25% | 50.00% | 1,736,780,982 | 8,503 |
| 20 min | 1,009,201 | 3.37% | 42.86% | 1,882,306,408 | 8,449 |
| 60 min | 271,740 | 0.76% | 25.00% | 2,134,990,400 | 9,059 |
| 240 min | 136,490 | 0.30% | 17.39% | 2,425,276,147 | 10,187 |

Sanity properties that hold: cold starts fall and waste rises strictly with
keep-alive; at 0 minutes every one of the 90,613,408 events is cold and
nothing is wasted.

The total-cost minimum sits near 20 minutes **at this latency valuation
only**. It is not a finding; it moves with `usd_per_cold_start_second`, which
is why results must be reported as curves over it (see
`research/03-cost-model.md`).

Note how unrepresentative the pooled rate is: 0.017% of invocations are cold
at 10 minutes, because a few apps firing every minute dominate the
invocation count. The per-app distribution is the meaningful view.

## Determinism

There is no randomness in replay. `Trace.digest()` and
`SimulationResult.digest()` hash every array, and the gate was checked at full
scale on 2026-12-07 by building the trace twice from raw and replaying both:

```
trace   ca8d1d9b57787076943a6771b98ddd6029d2c3a10f35b5473523006015ff0baf  (both builds)
result  27d0f232cfa9e36f8d5c61ce166686a96d735acd66d88beaa89c5ef58c259322  (both replays)
```

`polars.unpivot` documents its row order as unspecified, so ingest sorts by
`(app, minute)` explicitly; `tests/test_ingest.py` locks rebuild identity.

## Known limitations

Stated so that no result built on this simulator overstates itself.

1. **App-level residency vs. per-instance concurrency.** One loaded image per
   app, as in the paper and Azure's multiplexed model. The default cost
   profile is AWS Lambda, where one instance serves one request, so concurrent
   invocations within a minute would each need an instance there. Per-minute
   counts cannot reveal concurrency, so this mismatch is unavoidable with the
   2019 data. Dollar figures are therefore a *lower bound* for AWS.
2. **Zero execution time.** Overstates waste slightly, since part of each
   "idle" gap is really execution. Durations exist in the dataset and can
   relax this later.
3. **Minute binning.** Sub-minute gaps are invisible. The 2021 trace, which
   has exact timestamps, can quantify the distortion.
4. **Memory is a per-app mean of daily averages**, of committed (not
   resident) memory. 843 of 24,274 apps (3.5%) have no samples and take the
   fleet median, flagged `memory_imputed` in `apps.parquet`.
5. **Cold-start latency is an input, not data.** No dataset records it.
