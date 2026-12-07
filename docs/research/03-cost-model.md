# Cost model: sourced constants

Research notes, 2026-12-07. Prices verified against vendor pricing pages on
that date, us-east-1 / East US / us-central1.

> **Arithmetic warning.** The first draft of these tables, produced by an
> automated pass, computed AWS idle cost from *fractional vCPU* rather than
> allocated memory and understated 1 GiB by ~42%. Every figure below has been
> recomputed from the published per-GiB-second rate. If you revise this file,
> show the multiplication.

## 1. Published prices

| Platform | Metric | Rate (USD) | Source |
|---|---|---|---|
| AWS Lambda | on-demand compute | 0.0000166667 / GiB-s | <https://aws.amazon.com/lambda/pricing/> |
| AWS Lambda | requests | 0.20 / 1M | same |
| AWS Lambda | Provisioned Concurrency | 0.0000041667 / GiB-s | same |
| Azure Functions Flex | on-demand execution | 0.000016 / GiB-s | <https://azure.microsoft.com/en-us/pricing/details/functions/> |
| Azure Functions Flex | executions | 0.20 / 1M | same |
| Azure Functions Flex | always-ready baseline | 0.000004 / GiB-s | same |
| GCP Cloud Run | active CPU | 0.000024 / vCPU-s | <https://cloud.google.com/run/pricing> |
| GCP Cloud Run | active memory | 0.0000025 / GiB-s | same |
| GCP Cloud Run | idle (min-instances) CPU | 0.0000025 / vCPU-s | same |
| GCP Cloud Run | requests | 0.40 / 1M | same |

**AWS Provisioned Concurrency is exactly 4.00x cheaper per GiB-second than
on-demand compute** (0.0000166667 / 0.0000041667 = 4.0). That ratio is the
single most important number in the project: it is the discount for buying
capacity in advance, and it is what makes pre-warming economically plausible
at all.

Billing nuance: PC does **not** replace duration billing. An invocation served
by a provisioned instance is billed the PC charge for the whole window *plus*
the per-request fee *plus* on-demand GiB-seconds for its execution. The cost
model reflects this — `warm_cost` over the window and `invocation_cost` per
request are additive, not exclusive.

## 2. Cost of one idle warm instance

`GiB-seconds per hour = (MiB / 1024) x 3600`, then multiply by the idle rate.
Monthly figures use 730 hours.

### AWS Lambda, Provisioned Concurrency

| Memory | GiB-s / hour | $ / hour | $ / month |
|---|---|---|---|
| 128 MiB | 450 | 0.001875 | 1.37 |
| 512 MiB | 1 800 | 0.007500 | 5.48 |
| 1 GiB | 3 600 | 0.015000 | 10.95 |
| 2 GiB | 7 200 | 0.030000 | 21.90 |

### Azure Functions Flex, always-ready

| Memory | GiB-s / hour | $ / hour | $ / month |
|---|---|---|---|
| 128 MiB | 450 | 0.001800 | 1.31 |
| 512 MiB | 1 800 | 0.007200 | 5.26 |
| 1 GiB | 3 600 | 0.014400 | 10.51 |
| 2 GiB | 7 200 | 0.028800 | 21.02 |

**Correction to the automated draft:** it claimed Azure always-ready is
1.5–2x more expensive than AWS. It is not. At 0.000004 vs 0.0000041667 per
GiB-second, Azure is ~4% *cheaper*. The two platforms are priced within noise
of each other, so price is not the reason to prefer one.

### GCP Cloud Run — not yet computed

Cloud Run idle billing is charged per vCPU-second **and** per GiB-second, and
the vCPU allocation is not a fixed function of memory. Deriving a per-memory
idle cost requires fixing a CPU allocation and confirming whether
`cpu-throttling` applies to idle min-instances. **Needs verification** before
a Cloud Run profile is shipped.

## 3. The two reward terms, side by side

At 1 GiB on AWS:

| Quantity | Cost |
|---|---|
| one idle warm hour | $0.015000 |
| one 100 ms request (fee + compute) | $0.00000187 |
| one 600 ms Python cold start, at $0.001/s latency valuation | $0.000600 |

Two derived facts that should shape the whole design:

1. **An idle warm hour costs about as much as 8,000 short requests.**
   (0.015 / 0.00000187 ≈ 8 036.) Keep-warm is not a rounding error; for a
   function invoked a few hundred times an hour, warmth dominates the bill.
2. **At $0.001 per cold-start second, an hour of warmth only pays for itself
   if it prevents at least 25 cold starts.** (0.015 / 0.0006 = 25.) Most
   functions in the Azure trace are nowhere near that rate.

Fact 2 is the honest headline: **on pure dollars, pre-warming usually loses.**
Its real justification is tail latency and SLO compliance, which means
`usd_per_cold_start_second` is not a minor parameter — it is the term that
decides the entire answer. Therefore:

> Every result in this project must be reported as a curve over
> `usd_per_cold_start_second`, never at a single value. A single-point claim
> is unfalsifiable, because the author chose the number that produced it.

## 4. Cold-start latency

Latency is a **modelling input**, not a dataset column — no Azure trace
records cold-start duration. These point estimates come from independent
measurement studies and drift with every platform release, so they define a
sensitivity range rather than constants.

Source grades: **[P]** peer-reviewed, **[T]** thesis / grey literature,
**[Z]** preprint or dataset deposit, **[B]** blog benchmark.

| Platform | Runtime | Memory | Cold start | Grade | Source |
|---|---|---|---|---|---|
| AWS Lambda | Python 3.10–3.13 | 128–512 MiB | 588–600 ms median | [T] | <https://theseus.fi/handle/10024/908623> |
| AWS Lambda | Node.js 20 | 256 MiB–1 GiB | 636–663 ms median | [T] | same |
| AWS Lambda | Go 1.22 | 128 MiB | 270–295 ms median | [P] | <https://doi.org/10.1145/3841482> |
| AWS Lambda | Java 17–21 | 512 MiB | 3 847 ms p95 | [Z] | <https://doi.org/10.5281/zenodo.17181099> |
| AWS Lambda | Java 21 | 128–256 MiB | 6 620–7 181 ms | [P] | <https://doi.org/10.5753/latinoware.2025.16505> |
| AWS Lambda | .NET | 128–256 MiB | 4 584–8 372 ms | [P] | same |
| Azure Flex | Node.js 20–22 | 512 MiB | ~200 ms p50 | [B] | <https://gillius.org/blog/2025/10/cold-start-azure.html> |
| Azure Flex | Python 3.13 | 512 MiB | ~500 ms p50 | [B] | Labeye, Nov 2025 benchmark |
| Azure Flex | Java 21 | 512 MiB | 900–1 800 ms | [B] | <https://soft.xyz/cold-starts> |
| GCP Functions g2 | Python 3.12 | 1 GiB | 189 ms p95 | [Z] | <https://doi.org/10.5281/zenodo.17181099> |
| GCP Functions g2 | Node.js 20 | 1 GiB | 245 ms p95 | [Z] | same |
| GCP Functions g2 | Java 21 | 1 GiB | 3 923 ms p95 | [Z] | same |
| GCP Cloud Run | Go / JS | 128 MiB | 270–350 ms | [P] | <https://doi.org/10.1145/3841482> |
| all | warm start | — | 8–50 ms | mixed | — |

Patterns that hold across every source:

- **Runtime dominates memory.** JVM and .NET cold starts are 5–30x Python or
  Go. Memory size changes cold start by single-digit percentages.
- **Go is consistently fastest** (~270–300 ms everywhere).
- Warm starts are negligible and low-variance.

Caveats to carry into the simulator:

- **VPC attachment adds 1–3 s** to AWS cold starts. Not in the table.
- **Java SnapStart** reportedly cuts Java to ~400 ms. Opt-in; excluded from
  the baseline table. **Needs verification.**
- Regional prices and latencies vary 10–50%.
- Azure's Consumption plan is legacy (retiring 2028); Flex Consumption is the
  current target.

## 5. Platform mechanics

| Platform | Idle timeout | Documented? | Concurrency per instance |
|---|---|---|---|
| AWS Lambda (event) | ~15 min | **no** — empirical | 1 |
| AWS Lambda (web) | n/a | yes | up to 64 |
| Azure Flex | ~600 s, configurable | yes | multiplexed |
| GCP Cloud Run | 15 min | yes | 100 default |
| Knative KPA | 60 s stable window + 30 s grace | yes | 100 default |
| OpenWhisk | 10 min, per-action | yes | 1 default |

The OpenWhisk 10-minute default is the origin of the "fixed 10-minute
keep-alive" baseline used throughout the literature.

## 6. Default platform: AWS Lambda Provisioned Concurrency

Not because it is cheapest — it is within 4% of Azure Flex — but because
**one request per instance makes the accounting unambiguous**. Instance count
equals concurrency, every cold start is one new environment, and every idle
second is attributable to one instance. Under a multiplexed model (Azure, GCP,
Knative), attributing a cold start to a provisioning decision requires modelling
the load balancer too, which adds a second source of error on top of the policy
being measured.

Multiplexed platforms are a later phase, once the single-concurrency results
are trustworthy.

## 7. Open items

- [ ] Derive Cloud Run idle cost per memory tier; confirm idle CPU throttling.
- [ ] Verify AWS Lambda's idle timeout empirically; it is unpublished.
- [ ] Verify Java SnapStart cold-start figures from AWS documentation.
- [ ] Replace blog-grade Azure latency figures with peer-reviewed measurements
      if any exist.
