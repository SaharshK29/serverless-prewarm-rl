# Datasets

Research notes, 2026-12-07. Claims are split into **Confirmed** (traceable to a
primary document) and **Needs verification** (inferred, estimated, or
contradicted across sources). Nothing from the second list may be cited in the
README or a result until it is checked against the primary source.

## Decision (revised 2026-12-07 after measuring both datasets)

Build against **`AzureFunctionsDataset2019`** as primary, with
**`AzureFunctionsInvocationTrace2021`** as a high-resolution validation set.

**This reverses the decision made from secondary sources.** The original
reasoning preferred the 2021 trace because it is per-invocation, so idle times
are exactly recoverable, whereas 2019 is binned per minute. That reasoning was
sound but weighed the wrong axis, because the published 2021 file turns out to
contain **119 apps and 424 functions** — the small experimental subset, not the
20,809-app production trace its documentation describes. The 2019 dataset has
**46,412 functions across 17,577 apps on day 1 alone**, two orders of magnitude
more.

Since the project's contribution depends on *per-function heterogeneity*, a
424-function sample cannot support it. And the resolution objection is weaker
than it first appeared: the baseline policy itself bins idle times into
1-minute buckets, and keep-alive windows run from minutes to hours, so
sub-minute precision is largely irrelevant to the decision being made. 2019 is
also what the baseline paper used, which the reproduction in Phase 3 requires.

Plan: implement against 2019; use 2021 to quantify how much 1-minute binning
distorts idle-time estimates, which is itself a reportable result.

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

## Measured, 2026-12-07

Every figure below was counted from the downloaded files, not read from a
secondary source. Checksums in [`data/SOURCES.md`](../../data/SOURCES.md).

### AzureFunctionsDataset2019

| Property | Measured |
|---|---|
| Download size | 145 MB (`.tar.xz`) |
| Uncompressed | **2.0 GB** (the 10–15 GB estimate was wrong) |
| Files | 40 — 14 invocation, 14 duration, 12 memory |
| Functions, day 1 | **46 412** |
| Apps, day 1 | **17 577** |
| Triggers, day 1 | timer 17 405, http 15 933, queue 6 924, orchestration 3 287, event 1 245, storage 949, others 669 |

Headers confirmed exactly as documented, including the undocumented-in-summary
detail that the invocation file is named `invocations_per_function_md.anon.dNN.csv`
and leads with `HashOwner,HashApp,HashFunction,Trigger` before the 1440 minute
columns.

### AzureFunctionsInvocationTrace2021

| Property | Measured |
|---|---|
| Download size | 18.4 MB (`.rar`) |
| Uncompressed | 305 MB, single `.txt` |
| Invocations | **1 980 951** |
| Apps | **119** |
| Functions | **424** |
| Span | exactly 14.00 days; timestamps relative, starting at 0.067 s |
| Mean duration | 3.35 s |

**Resolved:** the "910M invocations / 20,809 apps" figure describes the full
production trace, not the published file. The published file is the ~2M-row
experimental subset. Treat any paper quoting the larger numbers as describing
data that was never released.

### Still unresolvable

The sampling rate of either dataset is unpublished for confidentiality. All
absolute counts are sample-relative and no result may be extrapolated to
"Azure's whole fleet".

## Extraction tooling (non-obvious)

The 2021 `.rar` uses RAR 6.x compression with a 512 MB dictionary
(`Method = v6:512M:m5`). **Two common extractors fail on it:**

- `bsdtar` / libarchive 3.7.4 → `Declared dictionary size is not supported`
- `7zz` / 7-Zip 26.06 → `ERROR: Unsupported Method`

RARLAB's own `rar` cask is disabled in Homebrew (fails macOS Gatekeeper as of
2026-09-01). What works is **`unar`** (The Unarchiver):

```bash
brew install unar
unar -o data/interim -f data/raw/AzureFunctionsInvocationTraceForTwoWeeksJan2021.rar
```

This is worth documenting because every tutorial that touches this dataset
assumes `unrar` is available, and on a current macOS it is not.

## Consequences for the design

1. **Cold-start latency is not in any dataset.** It is a modelling input, so
   results must be reported as a sensitivity curve over cold-start latency, not
   at a single assumed value.
2. **Memory varies per app** (the 2019 memory percentiles prove it). The
   baseline paper's simulation assumed uniform memory; we should not, because
   the keep-warm bill is linear in memory.
3. **Raw stays immutable, every derived file records its inputs.** See
   [`data/README.md`](../../data/README.md).
