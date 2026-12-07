# Contributing

## Setup

```bash
uv sync --dev
uv run pre-commit install
```

## The gates

Everything CI runs, you can run locally in one command:

```bash
make ci
```

That is `ruff check`, `ruff format --check`, `basedpyright`, and `pytest`.
A change is not done until all four are green on Python 3.13 and 3.14.

## House rules

These are enforced by configuration, not by review etiquette:

- **`basedpyright` runs in `typeCheckingMode = "all"` and `ruff` in
  `select = ["ALL"]`.** Fix the type, do not silence the checker. No `Any`,
  no `cast`, no `# type: ignore` outside a test that is deliberately probing a
  runtime failure.
- **Quantities carry units in their types.** Add a `NewType` in
  `prewarm.units` rather than passing a bare `float` that means seconds.
- **Every price needs a source.** `CostModel.source_url` is required. A number
  without a published rate card behind it does not go in a profile.
- **Tests are Given / When / Then**, one `When` per test, and they assert
  values rather than mere existence.
- **A module over 250 non-blank, non-comment lines gets split**, not extended.

## Reporting a result

A performance claim is reviewable only with the baseline named, the trace and
its checksum, the cost profile used, the seed, and a confidence interval. A
headline number without those five things will be asked for them.
