# Benchmarks

Git-history replay benchmark harness (`trigram_delta.bench`, see `docs/DESIGN.md` §11).

- `repos.json` — benchmark repositories (`flask`, `requests`, `redis`), commit count, $\tau$ values, seed.
- `repos/` — local clones (gitignored).
- `cache/` — per-repository cached per-commit diffs (`<cache_dir>/<repo>/<commit>.diff`, gitignored).
- `results/` — run outputs (`<timestamp>_<repo>/` + `latest` pointer, gitignored).

## Installation

For timing, summary, and verification runs (stdlib-only, no Matplotlib needed):

```bash
pip install -e ".[dev]"
```

To include Matplotlib for S10 plot generation:

```bash
pip install -e ".[dev,bench]"
```

## Exact Reproduction Commands

### 1. Run the full configured suite (`flask`, `requests`, `redis`)

```bash
make bench
# or:
python -m trigram_delta.bench run --config benchmarks/repos.json
```

### 2. Run a single repository with verification or ablation

```bash
python -m trigram_delta.bench run \
  --config benchmarks/repos.json \
  --repo flask \
  --commits 1000 \
  --taus 0.02,0.05,0.10,0.20 \
  --seed 42 \
  --verify \
  --include-ablation
```

### 3. Offline run against an existing local clone

If `benchmarks/repos/<name>` is already cloned, `run` reuses it offline automatically. You can
also point directly at any local Git repository without modifying `repos.json`:

```bash
python -m trigram_delta.bench run \
  --repo-path /path/to/local/repo \
  --repo myrepo \
  --extensions .py \
  --commits 1000 \
  --taus 0.02,0.05,0.10,0.20 \
  --seed 42 \
  --verify
```

### 4. Summarize the latest (or a specific) run

```bash
python -m trigram_delta.bench summarize --results benchmarks/results/latest
```

### 5. Generate plots (Build Step S10)

```bash
make plots
# or:
python -m trigram_delta.bench plots --results benchmarks/results/latest
```

## Output Artifacts

Each run writes a self-contained directory `benchmarks/results/<YYYYMMDD_HHMMSS>_<repo>/`:

- `meta.json` — machine/Python metadata, package version, `base_sha`, `head_sha`, `commits_replayed`, `filter_stats`, `seed`, `taus`, `configs`, `consistency_verified`.
- `queries.json` — deterministically sampled `rare`, `medium`, `common`, and `multiline` query workload.
- `events.csv` — per-file-event latencies (`latency_ns`) and deterministic work counters (`chars_tokenized_delta`, `compactions_triggered`, `buffer_entries`, `main_entries`).
- `queries.csv` — checkpoint query latencies, result counts, and SHA-256 result-set hashes across all engine configurations and the brute-force Oracle pass.
- `memory.csv` — isolated `deep_sizeof` breakdown (`main_bytes`, `buffer_bytes`, `store_bytes`, `store_cache_bytes`, `peak_buffer_bytes`) and `tracemalloc` peak.
- `summary.csv` — aggregated M-01 through M-05 metrics (`p50`/`p95`/`p99`, compaction totals, `empirical_uf_over_u`, memory, query latencies).
- `plots/` — output directory for the S10 figures.
