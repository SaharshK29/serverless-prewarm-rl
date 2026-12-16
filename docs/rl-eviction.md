# Reinforcement learning for eviction

`prewarm.rl` learns which app to evict from a full shared pool, by
reinforcement learning. Reproduce every number here with:

```bash
uv run prewarm rl 1000 --shadow-price 3
uv run prewarm rl 1500 --shadow-price 30
uv run prewarm rl 2200 --shadow-price 300
```

Each takes between 40 minutes and 2.5 hours on 10 cores. The shadow prices
are the ones
`prewarm pool` tunes on week 1 for each pool
([`shared-pool.md`](shared-pool.md)).

## Result

Trained on week 1 of the Azure 2019 trace, scored once on week 2. Windows are
the same for every row; only the eviction rule differs. "Cut" is how many
fewer cold starts the RL policy has, with a 95% paired bootstrap interval
over apps.

| Pool | RL policy | Forecast eviction | Cut | Reference that reads the future |
|---|---|---|---|---|
| 1,000 GiB | 3,410,028 | 3,578,654 | 4.7% [3.5, 5.9] | 3,255,885 |
| 1,500 GiB | 282,564 | 300,111 | 5.8% [4.8, 6.8] | 264,702 |
| 2,200 GiB | 24,023 | 24,703 | 2.8% [1.8, 3.7] | 19,349 |

Forecast eviction is the best hand-built rule in
[`shared-pool.md`](shared-pool.md), where it already halves cold starts
against every baseline. The RL policy closes 52%, 50% and 13% of what
separated it from the reference. It also gives the 75th-percentile app fewer
cold starts at 1,000 GiB (75.0% against 79.6%) and 1,500 GiB (22.7% against
28.6%), and slightly more at 2,200 GiB (2.96% against 2.86%).

## Is learning eight weights worth it?

Mostly not in the two smaller pools; yes in the largest. The control is a
rule with one number: evict the app with the largest predicted
minutes^a x GiB. Forecast eviction is the case a = 1. `prewarm rl` picks `a`
from 0, 0.1, ..., 1 on the same replay of sampled week-1 apps that the RL
policy trains on, then scores it once on week 2:

| Pool | RL policy | One exponent | RL's cut over it | Share of RL's gain over forecast eviction the exponent gets |
|---|---|---|---|---|
| 1,000 GiB | 3,410,028 | 3,434,847 (a = 0.4) | 0.7% [0.2, 1.3] | 85% |
| 1,500 GiB | 282,564 | 284,059 (a = 0.3) | 0.5% [-0.8, 1.9] | 91% |
| 2,200 GiB | 24,023 | 24,625 (a = 0.8) | 2.4% [1.5, 3.4] | 11% |

- **At 1,000 and 1,500 GiB, use the exponent.** It takes 11 training replays
  instead of about 260 and one number explains it. RL's lead is under 1%, and
  at 1,500 GiB it is not distinguishable from zero.
- **At 2,200 GiB the exponent does almost nothing.** Every `a` from 0.5 to 1
  is within 0.3% on the training replay. RL's gain there comes from the other
  features, though which ones was not tested.
- **The idea for the control came from RL.** The exponent was tried because
  the trained weights pointed to it.
- **The simple rule treats the 75th-percentile app no worse:** 75.0%, 21.9%
  and 2.8% cold, against 75.0%, 22.7% and 3.0% under the RL policy.

## Why eviction, and why reinforcement learning

Keep-warm windows do not need RL: each decision affects only its own gap, so
replay prices every window exactly
([`learned-policy.md`](learned-policy.md#it-is-not-reinforcement-learning)).
Eviction is different. Evicting one app now decides whether a different app
fits later, and the cost appears only when the evicted app is called again,
minutes or days afterwards. That is a sequential decision with delayed
reward, which is the problem RL is for.

## How it works

**Policy.** When the pool is full, `Eviction.POLICY` evicts the loaded app
with the lowest weighted sum of eight features. Each feature comes only from
the app's own past:

| Feature | Weight learned at 1,000 / 1,500 / 2,200 GiB |
|---|---|
| log predicted minutes to next call, median | -0.08 / +0.10 / -0.16 |
| log predicted minutes to next call, 75th percentile | -0.37 / -0.35 / -0.36 |
| log predicted minutes to next call, 90th percentile | -0.01 / -0.10 / +0.21 |
| log GiB | **-0.91 / -0.91 / -0.85** |
| log(1 + minutes idle) | +0.01 / -0.05 / -0.02 |
| chance of a call within 10 minutes | -0.09 / -0.09 / -0.13 |
| log(1 + gaps seen, faded) | +0.01 / -0.05 / +0.03 |
| log(1 + minutes until the window unloads), up to a week | -0.11 / -0.11 / -0.27 |

Predictions come from the same fading gap history and shared prior as
forecast eviction, and are revised after 1, 2, 4, ... idle minutes. Weights
of -0.71 on the 75th percentile and on GiB, and zero elsewhere, are forecast
eviction exactly; a test checks this.

**Training.** Evolution strategies
([Salimans et al., 2017](https://arxiv.org/abs/1703.03864)) start from the
forecast weights. Each iteration perturbs the weights 6 ways and their
mirror images, replays the training days once per perturbation, and steps
toward the perturbations with fewer cold starts. The only signal is cold
starts summed over the replay, so an eviction is credited however late its
cost arrives, and nothing reads the future. Twenty iterations, about 260
replays per pool, all on week 1. Training is deterministic: a second full run
gave the same cold starts in every pool.

To keep a replay cheap, training uses a random quarter of week 1's apps, in a
pool scaled to their share of the memory all apps use without a limit. The
first day warms histories and is not scored. On those sampled apps, training
cut cold starts by 4.3%, 6.0% and 3.9%; week 2 shows the same order of gain
on all apps, so the policy did not overfit its sample.

## What it learned

All three pools moved the same way. The weight on size grew from -0.71 to
about -0.9, while the 75th-percentile prediction fell to about -0.36. Those
two weights alone rank by roughly minutes^0.4 x GiB, so a large app is
evicted well before a small app that is expected back at the same time. The
control shows that this is most of the gain at 1,000 and 1,500 GiB, and not
what helps at 2,200 GiB.

All three also learned to evict apps whose window still has long to run, most
strongly at 2,200 GiB (-0.27 against -0.11).

## Read this before quoting it

- **A one-number rule gets most of the gain in two of three pools.** See
  [the control](#is-learning-eight-weights-worth-it). Quote RL's cut over
  forecast eviction together with its cut over the exponent.
- **One training seed.** The intervals do not cover how the trained weights
  would vary with another app sample or other perturbations. That matters
  most for the 0.7% lead at 1,000 GiB.
- **Forecast eviction is what it beats.** Against the baselines in
  [`shared-pool.md`](shared-pool.md) the cut is larger still, but that gain
  belongs mostly to forecast eviction.
- **Not deep RL.** A linear policy trained by policy search. Value-based or
  deep methods were not tried; with eight features there is little for them
  to add, and every replay costs minutes.
- **One test week**, one trace, simulation only. The intervals cover which
  apps were sampled, not other weeks.
