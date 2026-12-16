# Shared memory pool

`prewarm.pool.replay` scores policies when every app shares one memory pool,
so keeping one app warm can force another out. Reproduce every number here
with `uv run prewarm pool 1000 1500 2200` (about 50 minutes on 10 cores).

## Result

Tuned on week 1 of the Azure 2019 trace, scored once on week 2. Memory is
fixed, so the only cost is cold starts. "Cut" is how many fewer the learned
policy has than the best baseline, with a 95% paired bootstrap interval over
apps.

| Pool | Learned (tuned on week 1) | Best baseline | Cut | Reference that reads the future |
|---|---|---|---|---|
| 1,000 GiB | 3,578,654 (K=3) | 7,373,601, hybrid + LRU | 51.5% [50.4, 52.6] | 3,255,885 |
| 1,500 GiB | 300,111 (K=30) | 840,002, hybrid + LRU | 64.3% [62.7, 65.8] | 264,702 |
| 2,200 GiB | 24,703 (K=300) | 50,642, keep forever + LRU | 51.2% [50.1, 52.3] | 19,349 |

Week 1 chose forecast eviction in every pool. Against FaasCache the cut is
58.7%, 85.0% and 74.3%.

The pools span the range where the limit matters. At 2,200 GiB, keeping every
app forever still fills the pool, while the hybrid policy as published never
reaches the limit: it averages 1,530 GiB and has exactly its cold starts
without one. A 1,000 GiB pool is so tight that the apps in use within a
single minute sometimes exceed it. Every policy then overflows by the same
12.4 GiB on average, and that memory counts as used.

Baselines, each also tuned on week 1 where it has a setting:

- **keep forever + LRU**: apps stay loaded until evicted, and the least
  recently used goes first. This is what a platform with no timeout does.
- **FaasCache**: keep forever, evict by Greedy-Dual-Size-Frequency
  ([Fuerst & Sharma, ASPLOS 2021](https://dl.acm.org/doi/10.1145/3445814.3446757)).
  Every cold start is taken to cost the same.
- **hybrid (paper) + LRU**: the ATC 2020 policy as published.
- **tuned fixed + LRU**: the best fixed timeout from the same grid as
  [`learned-policy.md`](learned-policy.md). In every pool it ties with keep
  forever: the pool is full of apps used more recently than the timeout, so
  LRU always evicts before any timeout expires.

## How the learned policy changes

In a pool, memory has no list price. It has a shadow price that depends on
how scarce it is. `ShadowPriced` takes K, the GiB-minutes one cold start is
worth, so an app of m GiB breaks even after K / m idle minutes. The windows
are otherwise those of [`learned-policy.md`](learned-policy.md).

When the pool is full, an eviction rule picks who leaves. K and the rule are
chosen together by replaying week 1 in the same pool:

| Eviction | Ranks loaded apps by | Cold starts at 1,000 / 1,500 / 2,200 GiB |
|---|---|---|
| forecast | predicted minutes until the next call, times GiB | 3,578,654 / 300,111 / 24,703 |
| value | chance the current window catches the next call, per minute loaded | 4,973,547 / 416,335 / 39,243 |
| GDSF | invocations since loading, per GiB, plus an ageing clock | 4,639,832 / 382,749 / 32,255 |
| LRU | last use | 6,387,283 / 437,144 / 33,509 |

All four rows use the K chosen with forecast eviction.

**Forecast eviction** frees the memory that will stay unused longest. Its
prediction is the 75th percentile of the app's next gap, given how long the
app has already been idle, from the same fading history and shared prior as
the windows. The prediction is revised after 1, 2, 4, ... idle minutes. That
revision is what makes it work: ranking by a prediction fixed at the last
call beat GDSF in one pool and lost in the other two.

The 75th percentile was chosen on days 6-7 of week 1, where it beat the
median in every pool.

## Read this before quoting it

- **Forecast eviction is not fairer.** It minimizes total cold starts. Value
  eviction gives the 75th-percentile app fewer (58.7% against 79.6% at
  1,000 GiB), but has more in total.
- **The reference is not an optimum.** It ranks by the true minutes until
  the next call, times GiB. With unequal sizes no simple rule is optimal. On
  days 6-7 of week 1 it did at least as well as Belady's rule (furthest next
  call first) in every pool.
- **Baselines keep one eviction rule.** Only the learned policy has its rule
  tuned. The hybrid policy might do better with forecast eviction than with
  LRU; that was not tried.
- **One test week.** The interval covers which apps were sampled, not how
  other weeks might differ.

## Does this need reinforcement learning?

Arrivals still do not react to the policy, so replay is still exact. But one
app's window now changes another's outcome. That makes this a coordinated
control problem, which is why it was a candidate for reinforcement learning.

The reference measures what is left to gain from eviction. It keeps the
learned windows and evicts by the true time until each app's next call. It
has 9.0%, 11.8% and 21.7% fewer cold starts than forecast eviction. Forecast
eviction already closes 77%, 70% and 59% of the gap between GDSF and the
reference.

Reinforcement learning was then tried as a challenger, starting from
forecast eviction and learning only from cold starts on week 1. It beat
forecast eviction on week 2 in every pool, by 2.8% to 5.8%, closing up to
half of the remaining gap. It is not strictly needed in the smaller pools:
evicting by minutes^a x GiB, with `a` tuned on week 1, gets 85% and 91% of
that gain at 1,000 and 1,500 GiB. At 2,200 GiB it gets 11%. See
[`rl-eviction.md`](rl-eviction.md#is-learning-eight-weights-worth-it).

## Replay rules

- The strict rules of [`simulator.md`](simulator.md). With unlimited memory,
  pool replay gives exactly the per-app cold starts of
  `simulate(..., Scoring(strict=True))` under every eviction rule; a test
  checks this.
- Each minute, arrivals are scored first, then loaded. An app in use is never
  evicted that minute. If the apps in use alone exceed the pool, they load
  anyway, the excess counts as overflow, and the pool is shrunk back to
  capacity when the minute ends. No invocation is refused.
- A scheduled reload is a prediction, not a request: it evicts only apps of
  lower priority, and is skipped if it still does not fit.
- An evicted app stays out until its next call, which cancels any reload it
  had scheduled.
- Forecast and hindsight priorities are revised while an app stays loaded,
  after 1, 2, 4, ... minutes idle, up to a week.
- Mean GiB is the pool's memory at the start of each minute, averaged over
  both weeks.

## FaasCache cross-check

[`scripts/crosscheck_faascache.py`](../scripts/crosscheck_faascache.py) runs
the FaasCache authors' simulator,
[`faascache-sim`](https://github.com/aFuerst/faascache-sim), against
prewarm's GDSF on synthetic traces. The two differ in two ways:

- On a miss, faascache-sim evicts as much memory as the new container needs,
  even when part of it is already free. prewarm evicts only until it fits.
  With mixed sizes, that alone gives prewarm 5% fewer cold starts.
- prewarm breaks ties between equal priorities by app index. In the real
  trace that index comes from a hash, so it carries no information.

With both removed, the two agree to within 0.25% in total cold starts.

## Limitations

- Loading takes no time and has no cost beyond the cold start it causes.
- One pool for every app. Real platforms have many hosts, and placement adds
  another constraint.
- GDSF here treats every cold start as equally costly; FaasCache weights
  each app by its initialization time, which the trace does not include.
- The limitations in [`simulator.md`](simulator.md#known-limitations) apply.
