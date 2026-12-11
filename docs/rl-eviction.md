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
replays per pool, all on week 1.

To keep a replay cheap, training uses a random quarter of week 1's apps, in a
pool scaled to their share of the memory all apps use without a limit. The
first day warms histories and is not scored. On those sampled apps, training
cut cold starts by 4.3%, 6.0% and 3.9%; week 2 shows the same order of gain
on all apps, so the policy did not overfit its sample.

## What it learned

All three pools moved the same way. The weight on size grew from -0.71 to
about -0.9, while the 75th-percentile prediction fell to about -0.36. Ranking
by this score is ranking by roughly minutes^0.4 x GiB, so a large app is
evicted well before a small app that is expected back at the same time.
All three also learned to evict apps whose window still has long to run.

## Read this before quoting it

- **Small policy, large share of the gain.** Eight weights. The consistent
  lesson, weigh size more than predicted time, might be found by tuning one
  exponent by hand; that was not tried. RL found it without being told where
  to look.
- **Forecast eviction is what it beats.** Against the baselines in
  [`shared-pool.md`](shared-pool.md) the cut is larger still, but that gain
  belongs mostly to forecast eviction.
- **Not deep RL.** A linear policy trained by policy search. Value-based or
  deep methods were not tried; with eight features there is little for them
  to add, and every replay costs minutes.
- **One test week**, one trace, simulation only. The intervals cover which
  apps were sampled, not other weeks.
