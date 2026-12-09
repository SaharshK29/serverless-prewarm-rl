# Hybrid histogram baseline

`prewarm.hybrid.HybridHistogram` implements the policy of Shahrad et al.
(ATC 2020), in the paper's "hybrid without ARIMA" variant. All paper figures
below were read from the [preprint](https://arxiv.org/pdf/2003.03423), not
from secondary summaries.

## Reproduction

The paper simulates the **first week** of its trace, assumes zero execution
time and equal memory per app, and normalizes waste to the fixed 10-minute
keep-alive. `uv run prewarm compare` does the same on the released 2019 trace
(21,546 apps active in week 1):

| Figure | Paper | Here |
|---|---|---|
| Fixed 10 min, cold-start % of the p75 app | 50.3% | 52.60% |
| Fixed 60 min, same metric | 25% | 25.00% |
| Fixed 120 min, waste | "almost 30%" above fixed 10 | +29.9% |
| Hybrid 4 h, waste | same as fixed 10 | 97.8% of fixed 10 |
| Fixed 10 vs hybrid 4 h, cold starts at p75 | ~2.5x | 2.28x (52.60% / 23.08%) |
| Fixed 120 vs hybrid 4 h, cold starts at p75 | roughly the same | 20.00% vs 23.08% |
| Waste saved by [5, 99] cutoffs over [0, 100] | 15% | 12.5% (111.8 to 97.8) |
| Apps always cold, 4 h without ARIMA | 10.5% | 10.29% |
| Apps with a single invocation | ~3.5% | 2.84% |

Two figures do **not** reproduce:

- **Fixed 120 min vs hybrid 4 h.** The paper's text says the fixed policy uses
  about 50% more resources. Here it uses 33% more (129.9 / 97.8). The paper's
  two other statements, +30% for fixed 120 and parity for the hybrid, also
  imply about 30%.
- **The CV threshold's effect.** The paper reports significant gains from a
  small threshold above 0. Here thresholds 0 and 2 both give 23.08% and 97.8%.
  See the first choice below for the likely reason.

Week-1 trace digest
`381cb50b0ac3e00561df4058cad014e3cb0f04bff04bb1e80e0b15b6e7acac72`.
Replay is deterministic, so there is no seed and no sampling error. The
remaining differences come from the released trace being a sample of the
paper's internal one, and from the choices below.

## All policies, week 1

Total is the AWS Provisioned Concurrency profile with 600 ms per cold start at
$0.001 per second. It uses each app's real memory, unlike the waste column.

| Policy | Cold starts | p75 app | Always cold | Waste | Total |
|---|---|---|---|---|---|
| fixed-10min | 1,055,734 | 52.60% | 15.93% | 100.0% | $4,230 |
| fixed-20min | 506,062 | 48.15% | 14.58% | 108.4% | $4,202 |
| fixed-60min | 139,823 | 25.00% | 11.39% | 122.9% | $4,504 |
| fixed-120min | 96,498 | 20.00% | 10.85% | 129.9% | $4,730 |
| fixed-240min | 73,068 | 16.67% | 10.29% | 139.5% | $5,060 |
| hybrid-60min | 480,147 | 31.69% | 11.39% | 92.5% | $3,686 |
| hybrid-120min | 428,016 | 25.93% | 10.85% | 93.3% | $3,685 |
| hybrid-180min | 415,993 | 25.00% | 10.61% | 95.6% | $3,758 |
| hybrid-240min | 408,921 | 23.08% | 10.29% | 97.8% | $3,830 |

The hybrid policy wins at the p75 app but has **more total cold starts** than
a fixed 60-minute keep-alive. Busy apps cause them: a 99th-percentile tail
gives up on the longest 1% of their idle times by design. The dollar ranking
holds at this latency valuation only.

## Choices the paper leaves open

None was tuned to match the paper.

| Question | Choice | Effect |
|---|---|---|
| How many idle times before trusting a histogram? | 1: the CV test is the only gate. One entry in 240 bins already has CV 15.5, so the test never holds back a new app | p75 / waste: 21.43% / 98.3% at 2, 19.35% / 99.5% at 5, 17.17% / 100.8% at 10 |
| Do invocations in the same minute count as idle times? | Yes, as 0 minutes: the paper counts every idle time | ignoring them: 23.53% / 95.3%, and 162,954 cold starts in total |
| When do out-of-bounds idle times disqualify the histogram? | When they outnumber in-range ones, after the paper's "does not capture most ITs" | not measured |
| What does the 10% margin scale? | Reload at 0.9 x head and unload at 1.1 x tail, both from the last execution | widening the keep-alive window alone: no change at p75 |

Percentiles and margins use integer arithmetic. In floating point,
`ceil(50 * 1.1)` is 56, not 55.

## Limitations

- **No ARIMA.** The paper used it for 0.64% of invocations; it halved the
  always-cold apps, from 10.5% to 5.2%. Beating this baseline on rarely
  invoked apps is therefore not evidence of beating the full hybrid policy.
- **Same-minute invocations are never cold** in the simulator, even when the
  policy unloads the app immediately. This slightly favours pre-warming.
- The histogram never forgets, so an app that changes its pattern carries old
  idle times for the rest of the trace.
