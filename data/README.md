# data/

Nothing in this directory is committed. Everything is reproducible from a
public source via `make data`, and the traces are redistributable only from
their original hosts.

| Path | Contents | Produced by |
|---|---|---|
| `raw/` | Untouched downloads, exactly as published, with a recorded checksum | `make data` |
| `interim/` | Decompressed and column-normalised, still one row per source row | ingest step |
| `processed/` | Simulator-ready event streams, partitioned for replay | prepare step |

Two rules keep results honest:

1. **Raw is immutable.** Nothing writes to `raw/` after download. Every
   transformation reads from it and writes forward.
2. **Every derived file records its inputs.** A processed artifact names the
   raw checksum, the code revision, and the parameters that produced it, so a
   reported number can always be traced back to bytes.
