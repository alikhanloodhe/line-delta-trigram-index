# Line-Level Signed Frequency-Delta Trigram Index

A 7th-semester **Design and Analysis of Algorithms** project: an in-memory trigram code-search
index that, on each edit, re-tokenizes only the changed lines and records signed trigram-frequency
deltas. This gives an amortized update cost of **O(k + u/τ)**, independent of file length and
corpus size. It is compared against a file-level dirty-buffer baseline (the PostgreSQL GIN /
Lucene / Zoekt style).

- Design and implementation reference: [`docs/DESIGN.md`](docs/DESIGN.md)

## Repository layout

```
src/trigram_delta/   library: core/, engines/, diffing/, replay/, bench/
tests/               unit, contract, edge-case, fuzz, integration tests
benchmarks/          benchmark config; clones, cache, results (gitignored)
demo/                Streamlit demo
docs/                design document, report, slides
```

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,bench,demo]"
make test      # run the test suite
make lint      # ruff + mypy
```

## Status

Scaffolding in place (build step S0). Modules (M1–M11) are built in the steps (S0–S11) given in
`docs/DESIGN.md` §13.
