# Baselines and prior art

Research notes, 2026-12-07. Split into **Confirmed**, **Needs verification**,
and **Contradicted** — the last category exists because two independent
searches returned different numbers for the same paper.

## The baseline to beat

**Hybrid histogram policy** — Shahrad et al., *Serverless in the Wild:
Characterizing and Optimizing the Serverless Workload at a Large Cloud
Provider*, USENIX ATC 2020.

- Paper: <https://files.usenix.org/s3fs-public/cdn/atc20-shahrad.pdf>
- Preprint: <https://arxiv.org/pdf/2003.03423>
- Slides: <https://www.usenix.org/system/files/atc20-paper593-slides-shahrad.pdf>

It remains the canonical comparison point: FaasCache, IceBreaker, Pagurus and
RainbowCake all measure themselves against it, and no successor has shown
clear, reproducible superiority across datasets and metrics.

### Mechanism

Per application, maintain two windows:

- **Pre-warming window** — how long after an execution ends to wait before
  loading the app back into memory. Zero means never unload.
- **Keep-alive window** — how long to keep the loaded image resident.

Both are derived from the application's observed distribution of **idle times**
(IT = gap between one execution ending and the next invocation starting). Note
this is idle time, not inter-arrival time; the distinction matters for
long-running functions and one agent's write-up conflated them.

Three regimes:

1. **Histogram (normal case).** Bin the idle times; take a low percentile for
   the pre-warm window and a high percentile for the keep-alive window; apply a
   safety margin outward on both ends.
2. **Standard keep-alive (insufficient data).** Fall back to
   `pre_warm = 0`, `keep_alive = histogram_range` when the histogram is not yet
   representative. Revert to regime 1 once it is.
3. **ARIMA (out of range).** For applications whose idle times mostly exceed
   the histogram range, forecast the next idle time directly and place a narrow
   window around the prediction.

### Confirmed parameters

| Parameter | Value |
|---|---|
| Histogram bin width | 1 minute |
| Histogram range | 4 hours (240 bins), configurable |
| Pre-warm percentile | 5th |
| Keep-alive percentile | 99th |
| Margin | 10%, applied outward on both ends |
| Comparison baseline | fixed 10-minute keep-alive (OpenWhisk default) |

The `[5, 99]` percentile pair with a 10% margin was consistent across sources
and is reported in the paper's own sensitivity analysis as the configuration
that cuts wasted memory without materially worsening cold starts.

### Needs verification against the paper PDF

These were reported as approximate, implicit, or inferred. None may appear in
the README until read off the paper:

| Item | Reported as | Why suspect |
|---|---|---|
| Coefficient-of-variation threshold for "representative histogram" | ~0.6 | Explicitly labelled "implicit / approximate"; the paper may use a different test entirely |
| Minimum observations before trusting the histogram | ~10–20 | Labelled approximate |
| ARIMA margin | 15% either side of prediction | Plausible but unsourced |
| OOB fraction that triggers the ARIMA path | >10% of invocations | Looks like an invention of the summariser |
| ARIMA implementation | `auto_arima` from `pmdarima` | Likely an implementation suggestion, not the paper's choice |

### Contradicted — resolve before quoting

Both searches agree the **fixed 10-minute baseline yields a 50.3% cold-start
rate at the 75th-percentile application**. They disagree on what the hybrid
policy achieves:

- One reported ~12–15% (a ~70% reduction).
- The other reported ~25% (consistent with the paper's "2.5x fewer cold
  starts" phrasing, since 50.3 / 2.5 ≈ 20%).

**Action:** read Figure 15 and the Section 5.2 text directly. Until then the
only quotable number is the 50.3% baseline, plus the paper's qualitative claim
of fewer cold starts at equal-or-lower memory.

**Update 2026-12-07:** the 50.3% baseline is now independently reproduced —
this project's simulator gives **50.00%** for the 75th-percentile app under a
fixed 10-minute keep-alive on the full released 2019 trace
(see [`../simulator.md`](../simulator.md)). That confirms the shared figure
and the replay semantics; it does not settle the hybrid-policy contradiction.

## Prior art worth implementing as additional baselines

| Policy | Venue | Mechanism | Code |
|---|---|---|---|
| Fixed 10-min TTL | OpenWhisk default | constant keep-alive | <https://github.com/apache/openwhisk> |
| Hybrid histogram | ATC 2020 | per-app idle-time percentiles + ARIMA | <https://github.com/Azure/AzurePublicDataset> |
| FaasCache | ASPLOS 2021 | treats keep-alive as **caching**; Greedy-Dual-Size-Frequency eviction | <https://github.com/aFuerst/faascache-sim> |
| IceBreaker | ASPLOS 2022 | invocation predictor + heterogeneous placement, cost-aware warm-up | <https://zenodo.org/records/5748667> |
| RainbowCake | ASPLOS 2024 | layer-wise pre-warm (bare / runtime / user), sharing-aware TTL | <https://github.com/IntelliSys-Lab/RainbowCake-ASPLOS24> |
| Pagurus | ATC 2022 | inter-function container sharing via zygotes | <https://github.com/lzjzx1122/Pagurus> |

FaasCache is the most interesting intellectual rival: reframing keep-alive as
cache admission/eviction means decades of caching theory applies, including a
Belady-style offline optimum. Worth implementing early as a second floor.

### Learned approaches already published

The RL literature here is real but consistently **online** — Q-learning or
PPO agents trained against a live Kubeless/OpenFaaS cluster or synthetic load:

- Q-learning for cold starts, CCGrid 2021, <https://github.com/SidAg26/RL-Autoscaling-Kubeless>
- Deep recurrent RL (LSTM + PPO), IEEE TSC 2024
- Attention LSTM + PPO, arXiv 2026, <https://github.com/farazshaikh581/Autoscaling_mitigating-temporal-blindness>
- LACE-RL (latency + carbon objective), arXiv 2026
- Shabari (per-function online learning, but for *resource sizing* not keep-alive), SOCC 2025, <https://github.com/kkaffes/shabari>

## The gap this project targets

1. **No offline-RL treatment with off-policy evaluation.** Every learned
   approach above trains online. None estimates the cold-start and cost effect
   of a new policy from logged data, with confidence intervals, *before*
   deployment. That is the normal requirement in any system where exploration
   is expensive — and it is the single most defensible contribution available.
2. **No standardised head-to-head harness.** Each paper uses its own trace,
   platform and metric definitions. A CI-enforced regression suite that runs
   10-min TTL, hybrid histogram, FaasCache and a learned policy over the same
   trace with the same cost model does not exist publicly.
3. **No per-function heterogeneity in the cost model.** Existing work largely
   assumes uniform memory and uniform cold-start latency. Both vary by more
   than an order of magnitude (see `03-cost-model.md`), and the keep-warm bill
   is linear in memory.
4. **No deployable artifact.** Research code is paper artifacts; shipped
   keep-warm tools are fixed-interval pingers. Nothing ships a learned policy
   as a service.

Scope note: items 1–3 are achievable solo on a laptop. Item 4 is a later-phase
stretch and should not be promised in the README.

## Simulator: build or reuse

Candidates examined:

| Simulator | Activity | Trace replay | Verdict |
|---|---|---|---|
| [`faas-sim`](https://github.com/edgerun/faas-sim) | active | yes (SimPy) | closest fit; models scheduling, autoscaling, networking |
| [`faasim`](https://github.com/HongyuHe/faasim) | active | yes | full queuing model, heavier than needed |
| [`faascache-sim`](https://github.com/aFuerst/faascache-sim) | 2021 | yes | valuable as a **reference implementation** of the FaasCache baseline |
| [`SimFaaS`](https://github.com/pacslab/simfaas) | 2020, stale | synthetic only | not suitable |
| [`opendc-serverless`](https://github.com/atlarge-research/opendc-serverless) | 2020, stale | yes | not suitable |

**Decision: write our own event-driven replay simulator.** The reasoning is
determinism, not novelty — the whole project rests on bit-identical replay
under a fixed seed, and that is far easier to guarantee in ~400 lines we own
than to retrofit into a general-purpose SimPy platform whose scope (networking,
placement, multi-node scheduling) we do not need. `faas-sim` and
`faascache-sim` stay as cross-validation references: our cold-start counts for
the fixed-TTL and FaasCache policies should match theirs on the same input.

## No benchmark exists

There is no public leaderboard or standard harness for keep-alive policies.
The de facto standard is "the Azure 2019 trace, measured however the authors
chose". `SeBS` (<https://github.com/spcl/serverless-benchmarks>) benchmarks
platform performance, not policies.
