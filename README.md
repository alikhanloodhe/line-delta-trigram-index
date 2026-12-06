# Line-Level Signed Frequency-Delta Trigram Index

A fast in-memory **trigram code-search index** (`trigram_delta`) built for a 7th-semester **Design and Analysis of Algorithms (DAA)** project.

When a source file is edited, a traditional trigram index re-tokenizes the entire file ($O(L)$ per edit). This project maintains **signed trigram-frequency deltas** over only the **2-character edit boundary windows**—re-tokenizing **$O(k)$** characters per line edit with an amortized update bound of **$O(k + u/\tau)$**, independent of file length $L$ and corpus size $N$. Every query returns exact literal substring matches verified against a brute-force oracle and a file-level dirty-buffer baseline.

---

## Project Structure

| Path | Purpose |
| :--- | :--- |
| `src/trigram_delta/core/` | Shared text normalization, trigram hashing, `LineStore`, `IndexConfig`, compaction sort (stdlib-only) |
| `src/trigram_delta/diffing/` | Minimal line-range diffing (`trim_common`) |
| `src/trigram_delta/engines/` | Three `TrigramIndex` engines: `LineDeltaIndex`, `FileDirtyBufferIndex` (baseline), `BruteForceOracle` |
| `src/trigram_delta/replay/` | Pure-byte unified diff parser & real Git commit history replayer |
| `src/trigram_delta/bench/` | Deterministic benchmark CLI (`tdi-bench`), memory tracker, and 300-DPI Matplotlib plots |
| `demo/` | 100% offline 5-tab Streamlit visual demo (`demo/app.py`) — walkthrough in [`demo/README.md`](demo/README.md) |
| `docs/` | Architecture & proofs ([`DESIGN.md`](docs/DESIGN.md)), report ([`report.md`](docs/report/report.md)), 10-slide deck ([`viva_deck.md`](docs/slides/viva_deck.md)) |
| `tests/` | 530 unit, contract, edge-case, Git integration, differential fuzz, and stress tests |

---

## Quick Start (Clone, Virtual Environment & Install)

**Prerequisites:** Python **3.10+** and `git`.

### 1. Clone the repository

```bash
git clone https://github.com/alikhanloodhe/line-delta-trigram-index.git
cd line-delta-trigram-index
```

*(If you already have the folder locally, simply `cd` into it.)*

### 2. Create and activate your own virtual environment (`.venv`)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use Command Prompt: `.venv\Scripts\activate.bat`.)*

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the package and all dependencies

With `(.venv)` active, install the project in editable mode together with all test, lint, benchmark plotting, and Streamlit demo dependencies:

```bash
python -m pip install --upgrade pip
pip install -e ".[dev,bench,demo]"
```

> **Note:** Core `trigram_delta` uses the Python standard library only (`dependencies = []`). The `[dev,bench,demo]` extras install `pytest`, `ruff`, `mypy`, `matplotlib`, and `streamlit` strictly inside your `.venv`.

---

## Start the Interactive Streamlit Demo

Launch the offline visual demo directly inside your activated `.venv`:

```bash
streamlit run demo/app.py
```

Your browser will open automatically (typically at `http://localhost:8501`).

- **Works 100% offline:** Starts cleanly in **Built-in Sandbox** mode if no local Git clone exists, or automatically lets you select any local repo cloned under `benchmarks/repos/`.
- **5 tabs to explore:**
  1. **Search** — Compare literal queries across `Line-Delta`, `Baseline`, and `Oracle` with parity verification.
  2. **Edit** — Make a line edit, compare $O(k)$ vs. $O(L)$ characters tokenized + buffer pressure, and click **Undo Last Edit** to observe delta revert cancellation.
  3. **Duplicate Trigram** — Step through why signed frequencies (`+1` / `-1`) stay exact when multiple copies of a trigram exist in the same file.
  4. **Replay** — Replay real Git commits and view live per-event latency & cumulative tokenization charts.
  5. **Memory** — Inspect main index, peak buffer, and shared `LineStore` memory footprints side by side.

See [`demo/README.md`](demo/README.md) for a 5-minute guided walkthrough script.

---

## Run Tests, Linter & Type Checks

With `(.venv)` active:

```bash
# Fast suite: unit, contract, edge-case, Git integration, and stress tests (510 tests)
pytest -m "not slow"

# Extended 200,000+ operation differential fuzzing vs. BruteForceOracle (~8-9 mins)
pytest tests/fuzz -m slow

# Code style and strict static type checks
ruff check src tests demo
mypy
```

---

## Benchmarks & Plots (Optional)

Pre-computed real-repository summaries and 300-DPI figures live in `benchmarks/results/` and `docs/report/figures/`. With `(.venv)` active, you can view or reproduce them using the `tdi-bench` CLI:

```bash
# Print summary tables from existing runs
tdi-bench summarize --results benchmarks/results

# Regenerate the 4 report plots from a run directory
tdi-bench plots --results benchmarks/results/latest

# Re-run full benchmarks (clones/updates target repos from benchmarks/repos.json)
tdi-bench run --config benchmarks/repos.json --repo flask --verify
tdi-bench run --config benchmarks/repos.json --repo requests
tdi-bench run --config benchmarks/repos.json --repo redis
```

### Real-Repository Highlights ($\tau = 0.10$, 1,000 First-Parent Commits, Seed 42)

| Repository | Events | Config | Edit p50 | Chars Tokenized | Compactions | Compaction Stall | $U_F / u$ | Main + Peak Buf |
| :--- | :---: | :--- | ---: | ---: | :---: | ---: | :---: | ---: |
| `flask` (`.py`) | 1,757 | `baseline-file` | 11,050.9 µs | 37,300,390 | 402 | 32,697.78 ms | 1.00 | 3.39 + 3.45 MiB |
| `flask` (`.py`) | 1,757 | `delta-hunk` | **436.6 µs** | **2,904,860** | **53** | **3,686.72 ms** | **5.75** | 6.11 + 1.99 MiB |
| `flask` (`.py`) | 1,757 | `delta-file` | 2,480.0 µs | 22,290,548 | 52 | 5,325.78 ms | 9.03 | 6.11 + 1.94 MiB |
| `requests` (`.py`) | 927 | `baseline-file` | 9,009.6 µs | 16,824,619 | 233 | 14,226.04 ms | 1.00 | 3.23 + 6.75 MiB |
| `requests` (`.py`) | 927 | `delta-hunk` | **373.8 µs** | **2,399,934** | **38** | **2,395.72 ms** | **5.13** | 5.71 + 5.91 MiB |
| `requests` (`.py`) | 927 | `delta-file` | 840.2 µs | 9,953,508 | 37 | 1,662.65 ms | 6.35 | 5.68 + 5.65 MiB |
| `redis` (`.c,.h`) | 2,372 | `baseline-file` | 42,458.3 µs | 335,062,481 | 87 | 94,490.08 ms | 1.00 | 27.80 + 33.16 MiB |
| `redis` (`.c,.h`) | 2,372 | `delta-hunk` | **446.3 µs** | **7,792,121** | **5** | **3,456.76 ms** | **12.71** | 50.94 + 11.46 MiB |
| `redis` (`.c,.h`) | 2,372 | `delta-file` | 5,672.0 µs | 167,681,479 | 5 | 3,685.92 ms | 20.65 | 50.96 + 11.38 MiB |

Across all 3 repositories (3,030 total query-consistency checkpoints across 12 engine configurations plus `BruteForceOracle`, and `--verify` shadow-store verification on `flask`), **zero mismatches** occurred.
