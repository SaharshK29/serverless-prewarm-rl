# Datasets

Research notes, 2026-12-07. Claims are split into **Confirmed** (traceable to a
primary document) and **Needs verification** (inferred, estimated, or
contradicted across sources). Nothing from the second list may be cited in the
README or a result until it is checked against the primary source.

## Decision

Build the simulator against **`AzureFunctionsInvocationTrace2021`** as primary,
with **`AzureFunctionsDataset2019`** as the secondary, comparability dataset.

The 2019 dataset is what the canonical baseline paper used, so it is required
for an apples-to-apples baseline comparison. But its invocation counts are
binned **per minute**, which makes sub-minute idle times unrecoverable — and
sub-minute behaviour is exactly where a keep-warm policy earns or loses.
The 2021 trace is per-invocation with real timestamps, so idle-time
distributions can be reconstructed exactly.

Plan: implement against 2021, reproduce the baseline on 2019, report both.

## Confirmed

### AzureFunctionsDataset2019

- Docs: <https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md>
- Download: <https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz>
- License: CC-BY 4.0 (<https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE>). No registration.
- Window: 2019-07-15 to 2019-07-28 (14 days).
- Cite: Shahrad et al., USENIX ATC 2020.

| File family | Files | Granularity | Columns |
|---|---|---|---|
| Invocation counts | 14 (one per day) | per-minute bins | `HashOwner`, `HashApp`, `HashFunction`, `Trigger`, `1`..`1440` |
| Execution duration | 14 | 30-second aggregates | `HashOwner`, `HashApp`, `HashFunction`, `Average`, `Count`, `Min`, `Max`, `percentile_Average_{0,1,25,50,75,99,100}` |
| App memory | 12 (last 2 days missing) | 5-second samples, per-minute aggregate | `HashOwner`, `HashApp`, `SampleCount`, `AverageAllocatedMb`, `AverageAllocatedMb_pct{1,5,25,50,75,95,99,100}` |

Semantics that matter for the simulator:

- **Durations exclude cold-start time.** The trace cannot tell us what a cold
  start cost; that must come from the latency profiles in `03-cost-model.md`.
- Invocation counts are recorded *after* execution completes.
- Duration percentiles are weighted by sample count, not raw invocation times.
- Memory is committed virtual memory, not resident.
- Trigger taxonomy: `http`, `timer`, `event`, `queue`, `storage`,
  `orchestration`, `others`.
- Identifiers are HMAC-SHA256 with per-column salts, **consistent across file
  families**, so the three families can be joined on `HashApp` / `HashFunction`.

### AzureFunctionsInvocationTrace2021

- Docs: <https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsInvocationTrace2021.md>
- Download: <https://github.com/Azure/AzurePublicDataset/raw/master/data/AzureFunctionsInvocationTraceForTwoWeeksJan2021.rar>
- License: CC-BY 4.0. No registration.
- Window: 2021-01-31 to 2021-02-13 (14 days).
- Cite: Zhang et al., SOSP 2021, <https://doi.org/10.1145/3477132.3483580>.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `app` | hashed string | — | application, the unit of resource allocation |
| `func` | hashed string | — | function, unique within an app |
| `end_timestamp` | float | seconds | invocation completion; absolute times anonymised, relative timing preserved |
| `duration` | float | seconds | execution time, cold start excluded |

One row per invocation. Idle time between invocations is therefore exactly
recoverable as `next_start - previous_end`, where
`previous_start = end_timestamp - duration`.

The `.rar` container is awkward: decompression needs `unar` / `bsdtar` rather
than Python's stdlib. The ingest step must handle that and record a checksum.

### Not applicable

`AzureFunctionsBlobDataset2020` is blob-storage access traces, not invocation
patterns. Irrelevant to keep-warm policy.

## Needs verification

| Claim | Source conflict | How to settle |
|---|---|---|
| 2019 dataset "50K+ functions" | One agent reported 50K+; the dataset README reportedly leaves function/app counts unspecified for confidentiality | Count distinct `HashFunction` after download |
| 2019 uncompressed size 10–15 GB | Explicitly labelled an estimate; compressed is ~1.5 GB | Measure after download |
| 2021 trace is 910M invocations / 20,809 apps | These figures likely describe the **full production trace**, while the published file is a sampled subset (~2.2M invocations / 119 apps). Both numbers appeared in one report | Count rows after download; read the dataset README |
| Sampling rate of either dataset | Unpublished for confidentiality | Cannot be settled; treat all absolute counts as sample-relative |

## Consequences for the design

1. **Cold-start latency is not in any dataset.** It is a modelling input, so
   results must be reported as a sensitivity curve over cold-start latency, not
   at a single assumed value.
2. **Memory varies per app** (the 2019 memory percentiles prove it). The
   baseline paper's simulation assumed uniform memory; we should not, because
   the keep-warm bill is linear in memory.
3. **Raw stays immutable, every derived file records its inputs.** See
   [`data/README.md`](../../data/README.md).
