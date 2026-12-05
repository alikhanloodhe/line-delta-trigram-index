# Benchmarks

Git-history replay benchmark (see `docs/DESIGN.md` §11).

- `repos.json` — benchmark repositories, commit count, τ values, seed.
- `repos/` — local clones (gitignored).
- `cache/` — cached per-commit diffs (gitignored).
- `results/` — run outputs: CSV, `meta.json`, plots (gitignored).

Exact reproduction commands are added in build step S9.
