# Learned policy

`prewarm.learned.LearnedWindows` predicts each app's next gap and buys the
cheapest window under that prediction. Reproduce every number here with
`uv run prewarm evaluate`.

## Result

Trained and tuned on week 1 of the Azure 2019 trace, scored once on week 2.
Cost is idle memory plus cold-start latency, at 600 ms per cold start and each
app's own memory. "Saving" is against the cheapest baseline at that valuation,
with a 95% paired bootstrap interval over apps.

| $ per cold-start second | Learned | Cheapest baseline | Saving |
|---|---|---|---|
| 0.0001 | $2,518 | $3,229, fixed 2 min | 22.0% [21.6, 22.5] |
| 0.0003 | $2,783 | $3,746, fixed 6 min | 25.7% [25.1, 26.3] |
| 0.001 | $3,158 | $4,022, hybrid 60 min, p100 tail | 21.5% [20.8, 22.1] |
| 0.003 | $3,555 | $4,353, hybrid 240 min, p100 tail | 18.3% [17.8, 18.8] |
| 0.01 | $4,114 | $4,738, hybrid 240 min, p100 tail | 13.2% [12.8, 13.6] |
| 0.03 | $4,903 | $5,840, hybrid 240 min, p100 tail | 16.0% [15.5, 16.6] |
| 0.1 | $6,172 | $7,517, fixed 1441 min | 17.9% [17.4, 18.4] |

Baselines are the hybrid policy as published, fixed and hybrid grids tuned on
week 1 at each valuation, and break-even (stay loaded until idling has cost
one cold start). Savings against the hybrid as published are larger, from
25.1% to 82.9%, because it ignores prices. That is not the fair comparison.

## Read this before quoting it

- **These are platform-operator savings, not an AWS bill.** AWS
  [rounds Provisioned Concurrency up to five minutes](https://aws.amazon.com/lambda/pricing/),
  so a customer cannot buy these windows. The rate only converts GiB-seconds
  to dollars. The same holds for every pre-warming policy in this repository.
- **It minimizes cost, not cold starts.** At $0.001 it costs 25.1% less than
  the published hybrid but is worse at the 75th-percentile app (28.57% against
  21.54%) and has slightly more cold starts (565,331 against 537,229).
- **One test week.** The interval covers which apps were sampled, not how
  other weeks might differ.

## It is not reinforcement learning

Requests arrive whether or not an app is warm, so a decision affects only its
own gap. There is no state to steer and no delayed reward: the problem has
horizon one. For the same reason the trace reveals what *every* window would
have cost, so exact replay replaces off-policy estimation. A doubly-robust
estimator would approximate, with added variance, a number replay computes
exactly. It would become useful only if logs hid the arrivals. A shared
memory limit makes decisions affect each other but leaves replay exact; see
[`shared-pool.md`](shared-pool.md#does-this-need-reinforcement-learning).
There, choosing which app to evict is a sequential decision, and
reinforcement learning does help, though a one-number rule gets most of the
gain in two of three pools: [`rl-eviction.md`](rl-eviction.md).

## How it works

1. **Prediction.** An app's next-gap distribution is its own history, each gap
   fading by 0.1% with every newer one, plus a prior worth one observation.
   The prior averages the gap distributions of all training apps.
2. **Control.** One pass over the distribution finds the cheapest window of
   all. Tests check it against exhaustive search.

Prices enter only in step 2, so changing one needs no retraining.

## Where the gain comes from

Measured on days 6-7, with the prior fitted on days 1-5:

| Variant | Cost at $0.001 | at $0.01 | at $0.1 |
|---|---|---|---|
| Own history and one shared prior (shipped) | $832 | $1,042 | $1,421 |
| Own history only | $833 | $1,054 | $1,617 |
| Prior conditioned on recent gaps and history length | $832 | $1,041 | $1,420 |

Most of the gain comes from pricing each app's own history correctly. Learning
across apps matters only when latency is expensive, and conditioning the prior
on context adds nothing, so it was removed.

## Strict scoring

Under the paper's rules, an app that fires every minute can unload, reload at
minute 1, and score as always warm with nothing wasted. An optimizer would
find that. `Scoring(strict=True)` applies to every policy here: each app stays
loaded for at least a minute after use, and a gap counts as warm only if the
app is loaded for the whole interval that minute binning leaves open. Fixed
timeouts get an extra minute so that round-number timers do not just miss.

On days 6-7 the learned policy also won at every valuation tried under the
paper's own rules.

## Robustness

Apps of one owner may behave alike. Resampling the 13,431 owners instead of
apps widens the interval at $0.001 from [20.8, 22.1] to [20.4, 22.5]. At that
valuation 14,875 apps get cheaper and 2,741 more expensive than under the
tuned hybrid.

## Limitations

- Reloading an app is free here. Each reload really costs some compute, and
  this policy reloads more often than a fixed timeout does.
- One cold-start latency for every app; runtimes differ by 10x or more.
- The limitations in [`simulator.md`](simulator.md#known-limitations) apply.
