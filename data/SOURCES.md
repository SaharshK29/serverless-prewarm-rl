# Data provenance

Acquired 2026-12-07. Nothing in `data/` is committed; this file is the record
that makes it reproducible. Verify any local copy against the checksums below
before trusting a result derived from it.

## AzureFunctionsDataset2019 — primary

```
url     https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz
sha256  aff8b3ca7240a41a109e4ee598e0a96e45fcb92e7b8395ac19cb3748cd260d89
bytes   145 MB compressed / 2.0 GB uncompressed
licence CC-BY 4.0
cite    Shahrad et al., USENIX ATC 2020
```

40 files over 14 days (2019-07-15 to 2019-07-28):

| Family | Files | Row key | Granularity |
|---|---|---|---|
| `invocations_per_function_md.anon.dNN.csv` | 14 | function | 1440 per-minute count columns |
| `function_durations_percentiles.anon.dNN.csv` | 14 | function | daily duration aggregates |
| `app_memory_percentiles.anon.dNN.csv` | 12 | app | daily memory percentiles |

Measured on day 1: 46 412 functions, 17 577 apps.

```bash
curl -sSL --fail -o data/raw/azurefunctions_dataset2019.tar.xz "$URL"
uv run prewarm ingest   # verifies the sha256 above, extracts, builds the trace
```

## AzureFunctionsInvocationTrace2021 — validation set

```
url     https://github.com/Azure/AzurePublicDataset/raw/master/data/AzureFunctionsInvocationTraceForTwoWeeksJan2021.rar
sha256  8bb5d1c82e89e467062b6582996232df24edfebadbaf3287a8c985ca178ba92d
bytes   18.4 MB compressed / 305 MB uncompressed
licence CC-BY 4.0
cite    Zhang et al., SOSP 2021, doi:10.1145/3477132.3483580
```

One `.txt`, `app,func,end_timestamp,duration`, 1 980 951 invocations over
exactly 14.00 days. 119 apps, 424 functions — the experimental subset, **not**
the 20,809-app production trace described in the documentation.

Extraction requires `unar`; `bsdtar` and `7zz` both fail on this archive's
RAR 6.x / 512 MB-dictionary compression. See
[`docs/research/01-datasets.md`](../docs/research/01-datasets.md#extraction-tooling-non-obvious).

```bash
brew install unar
curl -sSL --fail -o data/raw/AzureFunctionsInvocationTraceForTwoWeeksJan2021.rar "$URL"
unar -o data/interim -f data/raw/AzureFunctionsInvocationTraceForTwoWeeksJan2021.rar
```

## Why both

2019 carries the population (46k functions) that per-function heterogeneity
claims require, and is what the baseline paper used. 2021 carries exact
per-invocation timestamps, so it can measure how much 2019's 1-minute binning
distorts idle-time estimates — a bias that otherwise goes unquantified.
