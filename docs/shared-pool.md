# Shared memory pool

`prewarm.pool.replay` scores policies when every app shares one memory pool,
so keeping one app warm can force another out. Reproduce every number here
with `uv run prewarm pool 1000 1500 2200` (about 90 minutes).

## Result

Tuned on week 1 of the Azure 2019 trace, scored once on week 2. Memory is
fixed, so the only cost is cold starts. "Cut" is how many fewer the learned
policy has than the best baseline, with a 95% paired bootstrap interval over
apps.

| Pool | Learned (tuned on week 1) | Best baseline | Cut | Bound that reads the future |
|---|---|---|---|---|
| 1,000 GiB | 4,588,359 (K=1, GDSF) | 7,373,601, hybrid + LRU | 37.8% [36.5, 39.1] | 3,766,551 |
| 1,500 GiB | 341,033 (K=10, GDSF) | 840,002, hybrid + LRU | 59.4% [57.5, 61.3] | 282,083 |
| 2,200 GiB | 39,243 (K=300, value) | 50,642, keep forever + LRU | 22.5% [19.5, 25.5] | 19,850 |

The pools span the range where the limit matters. At 2,200 GiB, keeping every
app forever still fills the pool, while the hybrid policy as published never
reaches the limit: it averages 1,530 GiB and has exactly its cold starts
without one. A 1,000 GiB pool is so tight that the apps in use within a
single minute sometimes exceed it. Every policy then overflows
by the same 12.4 GiB on average, and that memory counts as used.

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
worth, so an app of m GiB breaks even after K / m idle minutes. Everything
else is the policy of [`learned-policy.md`](learned-policy.md). K and the
eviction rule are chosen together by replaying week 1 in the same pool:

| Eviction | Ranks loaded apps by |
|---|---|
| LRU | last use |
| GDSF | invocations since loading, per GiB, plus an ageing clock |
| value | chance the current window catches the next call, per minute loaded |

## Read this before quoting it

- **The week-1 choice is not always the week-2 best.** At 2,200 GiB, week 1
  picked value eviction, but GDSF would have had 32,255 cold starts on week
  2, not 39,243. The table reports the choice actually made.
- **Value eviction is fairer, not fewer.** At every pool size it gives the
  75th-percentile app fewer cold starts than any other policy that does not
  read the future (61.4% against GDSF's 76.2% at 1,000 GiB), but more cold
  starts in total than GDSF.
- **Baselines keep one eviction rule.** Only the learned policy has its rule
  tuned. The hybrid policy might do better with GDSF than with LRU; that was
  not tried.
- **One test week.** The interval covers which apps were sampled, not how
  other weeks might differ.

## Does this need reinforcement learning?

Arrivals still do not react to the policy, so replay is still exact. But one
app's window now changes another's outcome. That makes this a coordinated
control problem, which is why it was a candidate for reinforcement learning.

The bound measures how much coordination is left to gain. It keeps the
learned windows and evicts the app whose next call is furthest away, which
needs the future. It has 17.9%, 17.3% and 49.4% fewer cold starts than the
learned policy. At 2,200 GiB most of that last gap is the wrong week-1
choice; against GDSF in hindsight the bound is 38.5% ahead.

Knowing each app's next arrival is a prediction problem, not a sequential
decision problem: for equal sizes, evicting the app needed furthest ahead is
optimal (Belady). So the open question is how well next arrivals can be
predicted, and that is supervised learning with labels the trace provides.

A first try did not settle it. Ranking apps by a quantile of their predicted
next arrival, fixed at their last call, beat GDSF at 1,000 GiB and lost at
1,500 and 2,200 GiB on days 6-7 of week 1, so it was not kept. A ranking that
is revised as an app sits idle is the natural next step.

Reinforcement learning would earn its place only if it could beat a good
predictor of next arrivals. Nothing here suggests it would.

## Replay rules

- The strict rules of [`simulator.md`](simulator.md). With unlimited memory,
  pool replay gives exactly the per-app cold starts of
  `simulate(..., Scoring(strict=True))`; a test checks this.
- Each minute, arrivals are scored first, then loaded. An app in use is never
  evicted that minute. If the apps in use alone exceed the pool, they load
  anyway, the excess counts as overflow, and the pool is shrunk back to
  capacity when the minute ends. No invocation is refused.
- A scheduled reload is a prediction, not a request: it evicts only apps of
  lower priority, and is skipped if it still does not fit.
- An evicted app reloads only on its next call or its next scheduled reload.
- Mean GiB is the pool's memory at the start of each minute, averaged over
  both weeks.

## Limitations

- Loading takes no time and has no cost beyond the cold start it causes.
- One pool for every app. Real platforms have many hosts, and placement adds
  another constraint.
- GDSF here treats every cold start as equally costly; FaasCache weights
  each app by its initialization time, which the trace does not include.
  It has not yet been cross-checked against
  [`faascache-sim`](https://github.com/aFuerst/faascache-sim).
- The limitations in [`simulator.md`](simulator.md#known-limitations) apply.
