# data/

Nothing in this directory is committed except this file and `SOURCES.md`.
Everything else is reproducible from a public source, and the traces are
redistributable only from their original hosts.

| Path | Contents | Produced by |
|---|---|---|
| `raw/` | Untouched downloads, exactly as published | `curl`, per `SOURCES.md` |
| `interim/` | Extracted CSVs | `prewarm ingest` |
| `processed/azure2019/` | `events.parquet`, `apps.parquet`, `manifest.json` | `prewarm ingest` |

Two rules keep results honest:

1. **Raw is immutable, and verified.** Nothing writes to `raw/`.
   `prewarm ingest` refuses to proceed unless the archive's sha256 matches the
   value pinned in `prewarm.ingest`.
2. **Every processed trace records its inputs.** `manifest.json` names the
   source archive, its sha256, the `prewarm` version that built it, and the
   totals it should contain; loading a trace fails if the parquet files
   disagree with it.
