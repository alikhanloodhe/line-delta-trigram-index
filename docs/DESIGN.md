# Design Document — Line-Level Signed Frequency-Delta Trigram Index

| Field | Value |
|---|---|
| Project | Amortized Line-Level Frequency-Delta Updates for Incremental Trigram Code Search |
| Course | 7th Semester — Design and Analysis of Algorithms (DAA) |
| Source of requirements | `DAA_Line_Delta_Trigram_Index_Complete_SDLC.docx` (referred to below as **SDLC**) |
| Document status | v1.0 — implementation reference |
| Language / runtime | Python ≥ 3.10, standard library for the core |
| Python package name | `trigram_delta` |

This document is the **single implementation reference** for the project and the contract
between group members. It turns the SDLC
specification into concrete modules, file paths, data structures, function signatures, algorithms
and test plans. If this document and the SDLC disagree, **this document wins**. Every intentional
deviation is listed with its reason in [§14](#14-deviations-from-the-sdlc-reference).

---

## Table of Contents

1. [Purpose and Scope](#1-purpose-and-scope)
2. [Glossary and Notation](#2-glossary-and-notation)
3. [Design Principles](#3-design-principles)
4. [System Overview](#4-system-overview)
5. [Repository Structure](#5-repository-structure)
6. [Module Specifications](#6-module-specifications)
   - M1 `core.text` · M2 `core.trigrams` · M3 `core.line_store` · M4 `core.protocol` / `core.config` / `core.stats` / `core.errors`
   - M5 `engines.oracle` · M6 `engines.baseline` · M7 `engines.delta`
   - M8 `diffing.line_diff` · M9 `replay` · M10 `bench` · M11 `demo`
7. [Core Algorithms (Pseudocode)](#7-core-algorithms-pseudocode)
8. [Formal Invariants](#8-formal-invariants)
9. [Complexity Summary and Amortized Analysis](#9-complexity-summary-and-amortized-analysis)
10. [Testing and Verification Strategy](#10-testing-and-verification-strategy)
11. [Benchmarking Design](#11-benchmarking-design)
12. [Coding Standards and Tooling](#12-coding-standards-and-tooling)
13. [Implementation Plan, Build Steps and Work Split](#13-implementation-plan-build-steps-and-work-split)
14. [Deviations from the SDLC Reference](#14-deviations-from-the-sdlc-reference)
15. [Requirements Traceability Matrix](#15-requirements-traceability-matrix)
16. [Risks and Mitigations](#16-risks-and-mitigations)
17. [Out of Scope / Future Work](#17-out-of-scope--future-work)

---

## 1. Purpose and Scope

### 1.1 Purpose

We build and compare two in-memory trigram code-search engines:

1. **File-Level Dirty-Buffer Baseline**: the industry-standard design used by PostgreSQL GIN
   fastupdate, Lucene and Zoekt. When any part of a file changes, the whole file is invalidated
   and re-tokenized into a write buffer.
2. **Line-Level Signed Frequency-Delta Index** (the proposed design): the main index stores
   per-file trigram **counts**. An edit re-tokenizes only the changed lines plus a 2-character
   context on each side, and the resulting **signed** count changes go into a delta buffer.

We also build a **brute-force oracle** that serves as ground truth, a **differential fuzzer**, a
**Git-history replay benchmark** and a **Streamlit demo**.

The project's contribution is engineering, proof and measurement, not a claim of novelty. It
designs the line-level variant, proves its amortized `O(k + u/τ)` update bound, and measures the
space–time trade-off against the baseline on real repositories.

### 1.2 In scope

- Engines: Oracle, Baseline, Line-Delta. All three implement one shared protocol.
- Literal substring queries, including queries that span lines (contain `\n`) and queries
  shorter than 3 characters.
- File add, delete, line-range edit, and full-text update (file-watcher mode).
- Threshold-triggered compaction plus a manual `compact()`.
- A deterministic test suite: unit tests, edge cases, a 3,000+ operation differential fuzzer, and
  invariant audits.
- Git replay benchmark: 3 engine configurations × 4 τ values, on 3 repositories.
- Four report plots and a five-minute Streamlit demo.

### 1.3 Out of scope

These are carried over from the SDLC: disk persistence, mmap or WAL; compiling regular expressions
into trigram queries; concurrency and sharding; positional postings; symbol ranking; IDE plugins.
See [§17](#17-out-of-scope--future-work).

---

## 2. Glossary and Notation

| Term | Meaning |
|---|---|
| **Trigram** | Any 3 consecutive characters (Unicode code points) of the normalized file text. Trigrams may contain `\n`. |
| **Chunk / line** | One element of a file's line list: the line text **including** its trailing `\n`. Only the final chunk may lack `\n`. |
| **Canonical chunks** | `split_lines_lf(text)`: text split on `\n` only, keeping the `\n` ends, with no empty chunks (see M1). |
| **Main index `I`** | Immutable-between-compactions sorted posting lists. |
| **Buffer `B`** | Mutable write buffer holding the changes made since the last compaction. |
| **Posting** | One `(trigram, file_id)` entry in `I` (with a frequency in the Line-Delta engine). |
| **fid** | Dense, monotonically increasing integer file ID. IDs are never reused. |
| **Live count** | `I[g][fid] + B[g][fid]`. A file contains trigram `g` iff its live count is > 0. |
| **Compaction** | Merging `B` into `I` and emptying `B`. |
| `N` | `|I|`: total postings in the main index. |
| `|B|` | Number of `(trigram, fid)` entries in the buffer. |
| `D` | `next_file_id`, the size of the fid range. |
| `L` | Characters in the edited file. |
| `k` | Characters in `old_window + new_window` of an edit. |
| `u` | Distinct trigrams with a non-zero net change after cancellation (`u ≤ k`). |
| `U_F` | Distinct trigrams in a whole file. |
| `τ` | Compaction ratio. Compaction runs when `|B| ≥ max(min_compact_entries, ⌈τ·N⌉)`. |
| `r` | Distinct trigrams in a query. |

---

## 3. Design Principles

1. **Correct before fast.** Every engine must return exactly the oracle's result set at every
   state. Speed claims count only after the fuzzer reports zero mismatches.
2. **Fair comparison.** The Baseline and Line-Delta engines share the tokenizer, line store,
   compaction trigger rule, bucket-sort routine, query ordering and verification step. The only
   differences are the algorithmic ones under test. The baseline is never weakened.
3. **One interface.** All engines implement `TrigramIndex` (M4). Tests, the replayer, the benchmark
   and the demo depend only on that interface.
4. **Shared building blocks.** Normalization, splitting, trigram counting and splice
   canonicalization each live in exactly one place (M1–M3), so the engines cannot drift apart.
5. **Deterministic and reproducible.** Every source of randomness takes an explicit
   `random.Random(seed)`. The global `random` module is never used. Benchmarks record their full
   metadata.
6. **No hidden linear work on hot paths.** `x in list`, `list.pop(0)`, full-dict scans during
   non-compacting operations, and comparison sorts during compaction are all banned
   ([§12.3](#123-hot-path-rules)).
7. **Library stays quiet; harness measures.** Engines do not print or log. They keep cheap
   counters (`IndexStats`). Wall-clock timing of operations happens in the harness. The only
   exception is compaction, which times itself so stall time can be reported separately.
8. **Honest measurement.** Results are never fabricated or estimated. Deterministic work counters
   (characters tokenized, buffer entries) are reported next to timings, because those counters do
   not depend on the interpreter or the machine.

---

## 4. System Overview

### 4.1 Layered architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│  Presentation / Harness                                              │
│   demo/app.py (Streamlit)        trigram_delta.bench (CLI, plots)    │
├──────────────────────────────────────────────────────────────────────┤
│  Workload                                                            │
│   trigram_delta.replay  (git reader → diff parser → events → replayer)│
├──────────────────────────────────────────────────────────────────────┤
│  Engines (all implement core.protocol.TrigramIndex)                  │
│   engines.oracle      engines.baseline      engines.delta            │
├──────────────────────────────────────────────────────────────────────┤
│  Core (shared, pure, stdlib only)                                    │
│   core.text  core.trigrams  core.line_store  core.compaction         │
│   core.protocol  core.config  core.stats  core.errors                │
│   diffing.line_diff                                                  │
└──────────────────────────────────────────────────────────────────────┘
```

Dependencies point **downward only**. Core imports nothing from engines, engines import nothing
from replay or bench, and so on.

### 4.2 Line-Delta engine data flow for one edit

```
update_lines(fid, start, end, new_lines)
   │
   ├─► LineStore.replace_lines()  ── canonical splice (Edge Case 2)
   │        returns SpliceResult(old_window, new_window)  ← windows include 2-char contexts
   │
   ├─► local_delta = count(new_window) − count(old_window)   (net-zero entries dropped)
   │
   ├─► _apply_delta(fid, local_delta) ── signed updates into B, entries reaching 0 are deleted
   │
   └─► _maybe_compact() ── if |B| ≥ max(min_compact_entries, ⌈τ·N⌉): compact()

query(pattern)
   └─► rarest-first trigram filter using live count I+B > 0 ─► exact substring verification
```

---

## 5. Repository Structure

This is a standard `src/`-layout Python project. The library code is an installable package, so
the tests run against the installed package and not against whatever happens to be on the import
path.

```
DAA-Project/
├── README.md                         # Overview, install, quick start, how to reproduce results
├── pyproject.toml                    # Build config, dependencies, extras, pytest/ruff/mypy config
├── Makefile                          # Shortcuts: install, lint, test, fuzz, bench, plots, demo
├── .gitignore
├── .github/
│   └── workflows/
│       └── ci.yml                    # Lint + tests on Python 3.10 and 3.12
│
├── docs/
│   ├── DESIGN.md                     # ← this document
│   ├── reference/
│   │   └── DAA_Line_Delta_Trigram_Index_Complete_SDLC.docx   # moved here from the repo root
│   ├── report/                       # DAA report sources (8–12 pages) and exported PDF
│   │   └── figures/                  # Final 300-DPI plots copied from benchmark results
│   └── slides/                       # 10-slide viva deck
│
├── src/
│   └── trigram_delta/
│       ├── __init__.py               # Public re-exports: engines, IndexConfig, TrigramIndex
│       ├── py.typed                  # PEP 561 marker
│       ├── core/
│       │   ├── __init__.py
│       │   ├── text.py               # M1: normalize, split_lines_lf, canonical_splice, boundary context
│       │   ├── trigrams.py           # M2: trigram counting and extraction
│       │   ├── line_store.py         # M3: LineStore (canonical chunks per file, text cache)
│       │   ├── compaction.py         # M4: bucket_sort_by_fid (shared by both engines)
│       │   ├── protocol.py           # M4: TrigramIndex Protocol
│       │   ├── config.py             # M4: IndexConfig dataclass
│       │   ├── stats.py              # M4: IndexStats dataclass and CompactionHook
│       │   └── errors.py             # M4: exception hierarchy
│       ├── engines/
│       │   ├── __init__.py           # ENGINE_REGISTRY: name → class
│       │   ├── _shared.py            # private: rarest-first query (§7.4), sorted merge, store audit
│       │   ├── oracle.py             # M5: BruteForceOracle
│       │   ├── baseline.py           # M6: FileDirtyBufferIndex
│       │   └── delta.py              # M7: LineDeltaIndex
│       ├── diffing/
│       │   ├── __init__.py
│       │   └── line_diff.py          # M8: trim_common (watcher mode)
│       ├── replay/
│       │   ├── __init__.py
│       │   ├── git_source.py         # M9a: git subprocess wrapper, base snapshot, per-commit diffs, cache
│       │   ├── diff_parser.py        # M9b: unified -U0 diff → FilePatch objects
│       │   ├── events.py             # M9c: event dataclasses and EventBuilder (shadow store)
│       │   ├── filters.py            # M9d: path, size and binary filters
│       │   └── replayer.py           # M9e: applies events to an engine (hunk or file mode)
│       └── bench/
│           ├── __init__.py
│           ├── __main__.py           # `python -m trigram_delta.bench …` dispatches to cli
│           ├── cli.py                # M10: argparse subcommands: run, plots, summarize
│           ├── workload.py           # M10: seeded query sampling (rare/medium/common/multiline)
│           ├── runner.py             # M10: timing pass, memory pass, CSV writers
│           ├── memory.py             # M10: deep_sizeof, tracemalloc helpers
│           ├── metrics.py            # M10: percentiles and summary aggregation
│           └── plots.py              # M10: the 4 report plots (matplotlib, imported lazily)
│
├── tests/
│   ├── conftest.py                   # Shared fixtures: engine factories, small corpora, seeds
│   ├── unit/
│   │   ├── test_text.py              # normalize, split_lines_lf, canonical_splice, boundary ctx
│   │   ├── test_trigrams.py
│   │   ├── test_line_store.py
│   │   ├── test_compaction_sort.py
│   │   ├── test_line_diff.py
│   │   └── test_diff_parser.py       # uses fixtures/diffs/*.diff
│   ├── engines/
│   │   ├── test_contract.py          # Protocol behaviour, parametrized over all 3 engines
│   │   ├── test_delta_specific.py    # cancellation counters, buffer hygiene, bulk load
│   │   └── test_baseline_specific.py # tombstones, buffer replacement
│   ├── edge_cases/
│   │   └── test_edge_cases.py        # TC-01 … TC-15
│   ├── fuzz/
│   │   ├── fuzzer.py                 # Seeded operation generator and checker (importable helper)
│   │   └── test_differential_fuzz.py # 3,000-op runs; extra seeds under @pytest.mark.slow
│   ├── integration/
│   │   └── test_git_replay.py        # Builds a temporary git repo, replays, compares to `git show`
│   └── fixtures/
│       └── diffs/                    # Handwritten unified diffs for parser tests
│
├── benchmarks/
│   ├── README.md                     # Exact commands to reproduce every number and plot
│   ├── repos.json                    # Benchmark repo list: url, base offset, extensions
│   ├── repos/                        # (gitignored) local clones
│   ├── cache/                        # (gitignored) cached per-commit diffs
│   └── results/                      # (gitignored) run outputs: CSV, JSON, PNG
│
└── demo/
    ├── app.py                        # Streamlit split-screen demo
    └── README.md                     # How to run the demo offline
```

### 5.1 Packaging (`pyproject.toml`)

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "trigram-delta-index"
version = "1.0.0"
requires-python = ">=3.10"
dependencies = []                       # core is stdlib-only (NFR-06)

[project.optional-dependencies]
dev   = ["pytest>=7", "ruff>=0.4", "mypy>=1.8"]
bench = ["matplotlib>=3.7"]
demo  = ["streamlit>=1.30", "matplotlib>=3.7"]

[project.scripts]
tdi-bench = "trigram_delta.bench.cli:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
  "slow: long fuzz runs and extra seeds (deselect with -m 'not slow')",
  "git: requires a git executable",
]

[tool.ruff]
line-length = 100
target-version = "py310"

[tool.mypy]
python_version = "3.10"
strict = true
files = ["src"]
```

Install with `pip install -e ".[dev,bench,demo]"`.

### 5.2 `.gitignore` additions

`benchmarks/repos/`, `benchmarks/cache/`, `benchmarks/results/`, `.venv/`, `__pycache__/`,
`.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/`, `*.egg-info/`.

### 5.3 Makefile targets

| Target | Command |
|---|---|
| `install` | `pip install -e ".[dev,bench,demo]"` |
| `lint` | `ruff check src tests && mypy` |
| `test` | `pytest -m "not slow"` |
| `fuzz` | `pytest tests/fuzz -m slow` |
| `bench` | `python -m trigram_delta.bench run --config benchmarks/repos.json` |
| `plots` | `python -m trigram_delta.bench plots --results benchmarks/results/latest` |
| `demo` | `streamlit run demo/app.py` |

---

## 6. Module Specifications

Every public function and method has full type hints and a docstring that states its Big-O cost
and the invariants it relies on or preserves.

### M1 — `core/text.py`: normalization, canonical lines, boundary context

**Responsibility:** the one and only definition of what "a file's text" and "its lines" mean.

```python
def normalize(text: str) -> str
    """'\r\n' → '\n', then lone '\r' → '\n'. O(len)."""

def split_lines_lf(text: str) -> list[str]
    """Split on '\n' ONLY, keeping the '\n' on each piece. No empty chunks. ''.join(result) == text. O(len).
    Examples: '' → [] ; 'a' → ['a'] ; 'a\n' → ['a\n'] ; 'a\n\nb' → ['a\n', '\n', 'b']"""

def to_chunks(text: str) -> list[str]
    """split_lines_lf(normalize(text))."""

def canonical_splice(chunks: Sequence[str], start: int, end: int, new_text: str
                     ) -> tuple[int, int, list[str]]
    """Widen [start, end) by at most one line on each side so that splicing in the new text keeps
    the chunk list canonical. Returns (start', end', new_chunks). O(len(new_text) + 2 lines)."""

def boundary_context(chunks: Sequence[str], start: int, end: int) -> tuple[str, str]
    """≤ 2 chars immediately before chunks[start] and ≤ 2 chars immediately after chunks[end-1].
    Inspects at most 2 chunks per side (each chunk has len ≥ 1). O(1) chunks."""
```

**Approach: why we do not use `str.splitlines`.** `str.splitlines(keepends=True)` also splits on
`\v`, `\f`, `\x1c`–`\x1e`, `\x85`, ` ` and ` `. Those characters do occur in real source
files. Git counts lines by `\n` only, and our invariant INV-01 requires every non-final chunk to end
with `\n`. Using `splitlines` would therefore misalign Git hunk line numbers and break INV-01. The
SDLC reference code has this latent bug; see [§14](#14-deviations-from-the-sdlc-reference).

**`split_lines_lf` implementation:**
```python
if not text: return []
parts = text.split("\n")
out = [p + "\n" for p in parts[:-1]]
if parts[-1]: out.append(parts[-1])
return out
```

**`canonical_splice` rules** (this is the SDLC's Edge Case 2, made precise). Let `n = len(chunks)`
and let `new_text = normalize(''.join(new_lines))`.

1. **Left merge.** If `start > 0`, `chunks[start-1]` does not end with `\n`, and `new_text != ""`:
   set `new_text = chunks[start-1] + new_text` and `start -= 1`. A chunk without `\n` can only be
   the last chunk, so in this case `start == end == n`.
2. **Right merge.** If `end < n`, `new_text != ""` and `new_text` does not end with `\n`: set
   `new_text = new_text + chunks[end]` and `end += 1`.
3. `new_chunks = split_lines_lf(new_text)`.

**Postcondition:** splicing `new_chunks` into `chunks[start':end']` gives exactly
`split_lines_lf(''.join(result))`. Unit tests check this and the fuzzer checks it on every step.

**Boundary-window correctness lemma** (needed for the report). Write the file text as
`P + X + S`, where `X` is the replaced slice, and the new text as `P + X' + S`. Let
`l = P[-2:]` and `r = S[:2]`. Then

`count(P+X+S) − count(P+X'+S) = count(l+X+r) − count(l+X'+r)`

for every trigram. Proof: any trigram that is not entirely inside `P` or entirely inside `S` uses
at most its last 2 characters from `P` and at most its first 2 from `S`. Every such trigram
therefore appears in `l+X+r`. Neither `l` nor `r` is long enough to contain a whole trigram by
itself, so no trigram is counted twice. ∎

### M2 — `core/trigrams.py`

```python
def count_trigrams(text: str) -> collections.Counter[str]   # O(len(text))
def trigram_set(text: str) -> set[str]                      # O(len(text)), used by the baseline
def query_trigrams(pattern: str) -> list[str]               # distinct trigrams of the pattern, unordered
```

Trigrams are taken over Unicode code points of the **normalized** text. Strings shorter than 3
characters have no trigrams.

### M3 — `core/line_store.py`: `LineStore`

**Responsibility:** owns every live file's canonical chunks. Shared by all three engines.

```python
@dataclass(frozen=True, slots=True)
class SpliceResult:
    start: int; end: int              # effective range after canonicalization (old coordinates)
    old_window: str                   # left_ctx + old slice + right_ctx
    new_window: str                   # left_ctx + new slice + right_ctx
    old_line_count: int; new_line_count: int

class LineStore:
    def __init__(self, cache_text: bool = True) -> None
    def add(self, fid: int, text: str) -> None                 # O(L)
    def remove(self, fid: int) -> str                          # returns the old text, O(L)
    def replace_lines(self, fid: int, start: int, end: int,
                      new_lines: Sequence[str]) -> SpliceResult  # O(k) + list-shift caveat (§9.3)
    def replace_all(self, fid: int, new_text: str) -> str       # returns old text, O(L)
    def text(self, fid: int) -> str                             # cached join, O(L) on a cache miss
    def chunks(self, fid: int) -> Sequence[str]                 # read-only view
    def line_count(self, fid: int) -> int
    def char_count(self, fid: int) -> int                       # len(text(fid)), uses the cache
    def cached_text_chars(self) -> int                          # chars held in the cache (memory reporting)
    def __contains__(self, fid: object) -> bool
    def __len__(self) -> int
    def ids(self) -> list[int]                                  # sorted live fids
```

**Text cache.** `text(fid)` caches `''.join(chunks)` and every mutation of that file clears the
cache entry. The cache is used for candidate verification and for baseline re-tokenization. Both
engines use the same `LineStore`, so the cache affects them equally. It can be turned off with
`IndexConfig.cache_text=False`, and the memory pass reports its size separately.

**Validation.** An unknown `fid` raises `UnknownFileError`. A range that does not satisfy
`0 ≤ start ≤ end ≤ line_count` raises `InvalidRangeError`, and the file is left unchanged.
`add` with a fid that is already present raises `IndexStateError`. The lower-level functions in
M1 raise a plain `ValueError` for bad ranges (`InvalidRangeError` is a subclass of it).

### M4 — `core/protocol.py`, `config.py`, `stats.py`, `errors.py`, `compaction.py`

```python
@dataclass(frozen=True, slots=True)
class IndexConfig:
    tau: float = 0.10                 # compaction ratio, 0 < tau < 1
    min_compact_entries: int = 64     # floor on the trigger, so tiny indexes do not compact constantly
    auto_compact: bool = True
    cache_text: bool = True
    # validated in __post_init__ (0 < tau < 1, min_compact_entries >= 1).
    # tau is also stored as an exact fraction: in floating point 0.1 * 30 == 3.0000000000000004.

    def compaction_threshold(self, main_entries: int) -> int   # max(min_compact_entries, ceil(tau·N)), exact
    def should_compact(self, buffer_entries: int, main_entries: int) -> bool   # the shared trigger rule

@dataclass(slots=True)
class IndexStats:
    adds: int = 0; deletes: int = 0; line_edits: int = 0; full_updates: int = 0
    chars_tokenized: int = 0          # total chars fed to count_trigrams/trigram_set (work proxy)
    chars_compared: int = 0           # chars scanned by trim_common (watcher mode)
    buffer_writes: int = 0            # (g, fid) buffer mutations
    cancelled_local: int = 0          # trigrams cancelled inside one edit (Line-Delta)
    cancelled_revert: int = 0         # buffer entries that returned to 0 across edits (Line-Delta)
    compactions: int = 0
    compaction_ns_total: int = 0
    compaction_ns_max: int = 0
    last_compaction_ns: int = 0
    peak_buffer_entries: int = 0
    queries: int = 0; short_query_scans: int = 0; candidates_verified: int = 0

CompactionHook = Callable[["TrigramIndex"], None]   # called right before compaction (memory pass)
```

```python
class TrigramIndex(Protocol):
    name: ClassVar[str]               # "oracle" | "baseline" | "delta"
    config: IndexConfig
    stats: IndexStats
    before_compact: CompactionHook | None

    def bulk_load(self, texts: Sequence[str]) -> list[int]
    def add_file(self, text: str) -> int
    def delete_file(self, fid: int) -> None
    def update_lines(self, fid: int, start: int, end: int, new_lines: Sequence[str]) -> None
    def update_file_full(self, fid: int, new_text: str) -> None
    def compact(self) -> None
    def query(self, pattern: str) -> set[int]
    def file_text(self, fid: int) -> str
    def file_ids(self) -> list[int]
    def line_count(self, fid: int) -> int
    @property
    def main_entries(self) -> int: ...
    @property
    def buffer_entries(self) -> int: ...
    def audit(self) -> None           # checks all applicable invariants, raises InvariantViolation
```

**Construction.** Every engine is built as `EngineClass(config: IndexConfig | None = None)`, where
`None` means the default config. `engines/__init__.py` provides `ENGINE_REGISTRY` (name → factory)
and `create_engine(name, config=None)`. Code outside `engines/` creates engines only through these.

**Semantics every engine must follow**

| Operation | Contract |
|---|---|
| `bulk_load(texts)` | Only allowed on a **fresh** index (otherwise `IndexStateError`). Assigns fids `0..len-1` in input order and builds `I` directly with `B` empty. Total cost O(total chars). |
| `add_file(text)` | Assigns `next_file_id` and increments it. The file is searchable immediately. |
| `delete_file(fid)` | The file disappears from results immediately. An unknown fid raises `UnknownFileError`. |
| `update_lines(fid, s, e, new_lines)` | Replaces lines `[s, e)` with `normalize(''.join(new_lines))`. Elements of `new_lines` may hold any text. They are concatenated and re-split canonically. |
| `update_file_full(fid, text)` | Replaces the whole content of the file. |
| `query(p)` | Returns `{fid : normalize(p) in file_text(fid)}`. If `p == ""`, returns all live fids. |
| `compact()` | Afterwards `buffer_entries == 0`. Safe to call when `B` is already empty (no-op, not counted). |
| Auto-compaction | After every mutating operation: if `config.should_compact(buffer_entries, main_entries)` (that is, `auto_compact` and `buffer_entries ≥ max(min_compact_entries, ceil(tau·main_entries))`), call `compact()`. |

**Exception hierarchy (`errors.py`):** `TrigramIndexError` is the base class, with subclasses
`UnknownFileError(KeyError)`, `InvalidRangeError(ValueError)`, `IndexStateError` and
`InvariantViolation(AssertionError)`.

**`compaction.py`: the shared bucket sort (NFR-02)**
```python
def bucket_sort_by_fid(entries_by_trigram: Mapping[str, Iterable[tuple[int, T]]], d: int
                       ) -> dict[str, list[tuple[int, T]]]
    """Re-group buffer entries so each trigram's list is sorted by fid in O(|B| + D), with no comparison sort.
    Pass 1: buckets[fid].append((g, payload)). Pass 2: for fid in 0..D-1, emit into out[g]."""
```

### M5 — `engines/oracle.py`: `BruteForceOracle`

- State: a single `LineStore`.
- `query`: for every live fid, test `pattern in store.text(fid)`. Cost O(total chars).
- `compact` does nothing. `main_entries` and `buffer_entries` are always 0. `audit` checks INV-01.
- This engine is the ground truth for every correctness test. It must stay **trivially simple**.
- `bulk_load` is simply `add_file` in a loop. "Fresh" means no file id has been assigned yet.

### M6 — `engines/baseline.py`: `FileDirtyBufferIndex`

This models PostgreSQL GIN fastupdate, Lucene and Zoekt: presence-only main postings, file-level
tombstones and a secondary buffer.

**State**
```python
main_fids: dict[str, list[int]]       # strictly ascending fids, presence only
stale: set[int]                       # fids whose main postings are invalid (edited or deleted)
buf: dict[str, set[int]]              # trigram → fids, for current versions of stale live files
buf_by_file: dict[int, set[str]]      # fid → trigrams it currently has in buf
_buffer_entries: int                  # Σ len(buf[g])
_main_entries: int                    # Σ len(main_fids[g])
store: LineStore
```

**Operations**
- **Any edit** (`update_lines` or `update_file_full`): update the store, then call `_reindex(fid)`:
  1. Remove every `g` in `buf_by_file[fid]` from `buf[g]` (deleting empty sets) and subtract the
     count from `_buffer_entries`.
  2. Compute `T = trigram_set(store.text(fid))`. This costs **O(L)** and adds `L` to
     `chars_tokenized`.
  3. Add `fid` to `buf[g]` for every `g ∈ T`, set `buf_by_file[fid] = T`, and add `stale.add(fid)`.
  4. `_maybe_compact()`.

  `update_file_full` first compares the normalized new text with the stored text (one O(L) string
  comparison). If they are equal, the call is a no-op: the file is not tombstoned or re-buffered
  (TC-15). File-level engines skip unmodified documents in the same way, so this makes the baseline
  stronger. It does not use `trim_common` and does not add to `chars_compared`.
- **`add_file`**: store the file, then `_reindex(fid)`. A new fid has no main postings, so marking
  it stale costs nothing.
- **`delete_file`**: remove the fid from the buffer as in step 1, `stale.add(fid)`, remove it from
  the store. Cost O(U_F), or O(1) if it had no buffered trigrams.
- **Live membership** of `(g, f)`: `f in buf.get(g, ())` **or** (`f not in stale` **and** a
  `bisect` hit in `main_fids[g]`).
- **`compact`**: run `bucket_sort_by_fid` over `buf`. Then, for **every** trigram in
  `main_fids ∪ buf`, do a two-pointer merge of `[f for f in main_fids[g] if f not in stale]` with
  the sorted buffer list. Reset `stale`, `buf` and `buf_by_file`. Cost **O(N + |B| + D)**: the full
  pass over `N` is unavoidable because tombstones can sit in any posting list.
- **`query`**: the same rarest-first procedure as M7 (shared helper), using this engine's
  membership test.

**Fairness rules:** the same tokenizer, `LineStore`, trigger rule, bucket sort, rarest-first
ordering and verification as Line-Delta. In replay the baseline is driven in **file mode** (one
`update_file_full` per changed file per commit, see §11). That is the stronger form of the baseline
and matches how file-level engines receive updates.

### M7 — `engines/delta.py`: `LineDeltaIndex` (the proposed engine)

**State**
```python
main_fids:  dict[str, list[int]]      # strictly ascending fids
main_freqs: dict[str, list[int]]      # parallel to main_fids, every value > 0
delta_buf:  dict[str, dict[int, int]] # signed non-zero deltas. A PLAIN dict, not a defaultdict.
_buffer_entries: int                  # Σ len(delta_buf[g])
_main_entries: int                    # Σ len(main_fids[g])
next_file_id: int
store: LineStore
```

Parallel lists, rather than a list of `(fid, freq)` tuples, avoid one tuple object per posting and
let `bisect_left` run directly on `main_fids[g]`. `delta_buf` is a plain `dict` with explicit
`setdefault` on writes. Reads such as `self.delta_buf[g]` must never create entries by accident.
The SDLC code used a `defaultdict`, which carries exactly that risk.

**Operations** (pseudocode in §7)
- `update_lines`: call `store.replace_lines` to get a `SpliceResult`, compute
  `local = count(new_window) − count(old_window)` without zero entries, then `_apply_delta(fid, local)`.
  The tokenization work is `k = len(old_window) + len(new_window)`.
- `update_file_full`: run `trim_common(old_chunks, to_chunks(new_text))` (M8) to find the changed
  range `(s, e, middle)`. If nothing changed, return. Otherwise call `update_lines(fid, s, e, middle)`.
  This costs O(L) for comparison (counted in `chars_compared`) but only O(k) for tokenization.
  The implementation runs the same splice-and-window path as `update_lines` but counts the call
  in `full_updates` only, not in `line_edits`. `chars_compared` grows by the old file's characters
  in the common prefix and suffix, which `trim_common` compares in full. The other characters stop
  at the first difference, so this is a slight undercount of the work.
- `add_file`: `_apply_delta(fid, count(text))`.
- `delete_file`: `_apply_delta(fid, −count(store.remove(fid)))`. This costs O(L), but compaction
  then only has to touch trigrams that are present in `B` (the SDLC's Edge Case 5, option a).
- `compact`: `bucket_sort_by_fid(delta_buf)`, then for **each trigram present in B only**,
  two-pointer merge `(main_fids[g], main_freqs[g])` with the sorted deltas. Drop postings whose sum
  is 0 and assert that no sum is negative. Build the new lists first and then swap the references
  (atomicity). Cost **O(N_touched + |B| + D)**.
- `query`: rarest-first filter on live count `main_freq(g, f) + delta_buf[g].get(f, 0) > 0`, then
  exact verification.

### M8 — `diffing/line_diff.py`

```python
def trim_common(old: Sequence[str], new: Sequence[str]) -> tuple[int, int, list[str]]
    """Strip the longest common prefix of chunks, then the longest common suffix that does not overlap it.
    Returns (start, end_in_old, new_middle) so that old[:start] + new_middle + old[end_in_old:] == new.
    O(L) character comparisons in the worst case."""
```

Approach: a simple prefix/suffix trim, not Myers' algorithm. It is deterministic, linear, and
already isolates a single edited region exactly. If a file has several separate edit regions, the
trim yields one span covering all of them. That is still correct, and it is conservative in the
baseline's favour. Both inputs are canonical chunk lists, so the splice result is canonical too.
In fact `canonical_splice` never widens this range: a chunk without `\n` can only be the last
one, so it can never sit just before a non-empty middle, or end a middle that has a suffix after
it. `test_line_diff` checks this on 2,000 seeded cases.

### M9 — `replay/`: turning Git history into an edit workload

#### M9a `git_source.py`
- `GitRepo(path)` wraps `subprocess.run([...], check=True, capture_output=True)` and **always**
  passes `-c core.quotepath=off -c diff.noprefix=false` plus `--no-color --no-ext-diff`. That way
  the user's own Git configuration cannot change the output format.
- `list_files(rev) -> list[str]`: `git ls-tree -r -z --name-only <rev>`.
- `read_blobs(rev, paths) -> Iterator[(path, bytes)]`: a single `git cat-file --batch` process,
  streamed.
- `first_parent_commits(base, count) -> list[str]`: `git rev-list --reverse --first-parent <base>..HEAD`,
  truncated to `count`.
- `commit_diff(parent, commit) -> bytes`:
  `git diff --no-renames -U0 --src-prefix=a/ --dst-prefix=b/ <parent> <commit>`. Results are cached
  on disk at `benchmarks/cache/<repo>/<commit>.diff`.

**Why first-parent and not `--no-merges`.** Skipping merge commits leaves out the changes those
merges bring in. Later hunks then point at line numbers that no longer exist and the replayed files
drift away from the real ones. Walking the first-parent chain and diffing each commit against its
first parent produces a sequence of diffs that **chains exactly** from the base snapshot.

**Why `--no-renames`.** A rename then appears as a delete plus an add, which our event model
supports directly.

#### M9b `diff_parser.py`
Input is raw `bytes`. We split on `b"\n"` ourselves and decode each line with
`utf-8, errors="replace"`. We do **not** use `text=True`, because universal-newline translation
would turn a lone `\r` into a line break and shift line numbers.

```python
@dataclass(frozen=True, slots=True)
class Hunk:
    old_start: int        # 0-based first replaced line in the OLD file
    old_count: int        # lines removed (0 = pure insertion)
    new_lines: tuple[str, ...]   # each ends in '\n' unless "\ No newline at end of file" followed it

@dataclass(frozen=True, slots=True)
class FilePatch:
    path: str             # the b/ path, or the a/ path when the file was deleted
    kind: Literal["add", "delete", "modify", "binary", "skip"]
    hunks: tuple[Hunk, ...]
```

Parsing rules:
- A file block starts at `diff --git`. Paths come from the `--- a/…` and `+++ b/…` lines, with
  `/dev/null` meaning "no file". A path that is still quoted (it contains special characters)
  gives `kind="skip"`.
- `new file mode` or `--- /dev/null` gives `add`. `deleted file mode` or `+++ /dev/null` gives
  `delete`. `Binary files … differ` gives `binary`. A block with no hunks (for example a mode
  change only) is ignored.
- Hunk header `@@ -a[,b] +c[,d] @@`, where a missing count means 1. If `b == 0`, then
  `old_start = a` (insert **after** 1-based line `a`). Otherwise `old_start = a − 1`.
- Lines starting with `-` count toward old lines. Lines starting with `+` are appended to
  `new_lines` with `\n` re-added. A `\ No newline at end of file` line that follows a `+` line
  removes the `\n` from the last new line. When it follows a `-` line it is ignored.

#### M9c `events.py`
```python
@dataclass(frozen=True, slots=True)
class CommitStart:  index: int; sha: str
@dataclass(frozen=True, slots=True)
class FileAdded:    path: str; text: str
@dataclass(frozen=True, slots=True)
class FileDeleted:  path: str
@dataclass(frozen=True, slots=True)
class FileModified:
    path: str
    hunks: tuple[Hunk, ...]      # sorted by old_start DESCENDING, so they can be applied bottom-up
    new_text: str                # full text after the commit (for file mode and verification)
    old_chars: int; old_lines: int

ReplayEvent = CommitStart | FileAdded | FileDeleted | FileModified
```

`EventBuilder(repo, base, count, filters)` produces `ReplayEvent`s **lazily**:
1. It yields the base corpus (sorted paths, filtered) as an initial list. The replayer passes this
   to `bulk_load`.
2. For each commit it parses the cached diff and updates a **shadow `LineStore`** keyed by path.
   This shadow store validates every hunk range and computes `new_text`.
3. **Hunks are applied bottom-up**, in descending `old_start` order. Every hunk's coordinates refer
   to the pre-commit file, so applying them bottom-up keeps each coordinate valid without the
   running offset arithmetic the SDLC parser uses.

Event generation and parsing happen **outside** the timed sections.

#### M9d `filters.py`
- Extension allowlist per repository, from `repos.json` (for example `.py` or `.c,.h`).
- Skip files larger than 1 MiB, files containing NUL bytes, and `binary` patches.
- **Lone-CR policy.** If a file's text contains a `\r` that is not part of `\r\n`, normalization
  would change its line count and Git's line numbers would no longer match. Such files are excluded
  when they first appear. If a tracked file gains a lone `\r` later, it is turned into a
  `FileDeleted` event and the path is excluded from then on. Exclusions are counted and reported.

#### M9e `replayer.py`
```python
class Replayer:
    def __init__(self, engine: TrigramIndex, mode: Literal["hunk", "file"]) -> None
    def load_base(self, files: Sequence[tuple[str, str]]) -> None    # bulk_load, fills path → fid
    def apply(self, ev: ReplayEvent) -> EventRecord | None           # times only the engine calls
```
- **Hunk mode:** one `update_lines(fid, h.old_start, h.old_start + h.old_count, h.new_lines)` per
  hunk, bottom-up. The recorded latency is the **sum over the hunks of that file in that commit**,
  so it is comparable to file mode.
- **File mode:** a single `update_file_full(fid, ev.new_text)`.
- `EventRecord` holds the engine name, τ, commit index, path, fid, `file_lines`, `file_chars`,
  `hunks`, `changed_chars`, `latency_ns`, compactions triggered, compaction ns, buffer and main
  entries afterwards, and the `chars_tokenized` delta.
- In verification mode (`--verify`), after every N commits the replayer compares
  `engine.file_text(fid)` with the shadow store for a sample of files and raises an error if they
  differ.

### M10 — `bench/`: benchmark harness

- `workload.py`: `sample_queries(texts, rng, n_per_class=100, n_multiline=20)`.
  - Identifiers matching `[A-Za-z_][A-Za-z0-9_]{3,}` are grouped by document frequency into
    **rare** (df ≤ 3), **medium** and **common** (top 10% by df), with 100 sampled from each group.
  - **Multi-line** queries: the last 8 characters of one line, then `\n`, then the first 8
    characters of the next line, from randomly chosen line pairs.
  - The sampler is seeded, and the resulting query list is saved to `queries.json`.
- `runner.py`
  - **Timing pass:** for each (engine config × τ), create a fresh engine, `gc.collect()`, load the
    base corpus, call `compact()`, then replay. After every 5 file events, run the next 3 queries.
    Time each with `time.perf_counter_ns()`. `tracemalloc` is **off** during this pass.
  - **Memory pass** (a separate run): `deep_sizeof` of the main structures after the base load and
    at the end, plus `deep_sizeof(buffer)` captured through `before_compact` (the buffer is at its
    largest just before compaction), plus a `tracemalloc` peak.
  - **Consistency check:** every query's result set is hashed. At the end, the hashes must match
    across all engine configurations. A mismatch makes the run fail.
  - **Oracle query pass:** brute-force query latency on the same query list (used in Plot 4).
- `memory.py`: `deep_sizeof(obj)`, a recursive `sys.getsizeof` over dict, list, set, tuple, str and
  int, de-duplicated by `id`.
- `metrics.py`: p50, p95 and p99 (nearest-rank), plus summary aggregation.
- `plots.py`: see §11.4. It imports matplotlib lazily, so the core never depends on it.
- `cli.py`:
  ```
  python -m trigram_delta.bench run --config benchmarks/repos.json [--repo flask] [--commits 1000]
                                    [--taus 0.02,0.05,0.10,0.20] [--seed 42] [--verify] [--out DIR]
  python -m trigram_delta.bench plots --results DIR
  python -m trigram_delta.bench summarize --results DIR
  ```

**Output layout:** `benchmarks/results/<timestamp>_<repo>/` contains `meta.json` (Python version,
platform, CPU, repo URL, base SHA, commit count, seed, taus, package version), `events.csv`,
`queries.csv`, `memory.csv`, `summary.csv` and `plots/*.png`. A `latest` symlink points to the
newest run.

### M11 — `demo/app.py`: Streamlit demo

- **Sidebar:** path to a local repository (pre-cloned, so it works offline), extension filter, τ
  slider, and a "Build indexes" button. Engines are kept in `st.session_state`.
- **Tab "Search":** a query box. Shows the result sets and latencies of Baseline, Line-Delta and
  Oracle side by side, with a ✅ when they agree.
- **Tab "Edit":** pick a file and a line range, edit the text, then "Apply". For each engine it
  shows the change in `chars_tokenized`, `buffer_writes` and `cancelled_local`, plus the current
  `|B|` against the compaction threshold as progress bars.
- **Tab "Duplicate trigram":** a guided walk-through. Delete one of several `return` statements and
  the file still matches. Delete a unique identifier and the file disappears immediately.
- **Tab "Replay":** replay N commits. Shows a live chart of per-event latency (log scale) and
  markers where compactions happened, for both engines.
- **Tab "Memory":** a stacked bar of main index and peak buffer bytes per engine.
- The demo uses only the public `TrigramIndex` API and `replay`. It contains no engine logic of its
  own.

---

## 7. Core Algorithms (Pseudocode)

### 7.1 Line-Delta `update_lines`
```
function update_lines(fid, start, end, new_lines):
    sp ← store.replace_lines(fid, start, end, new_lines)     # canonical splice + 2-char windows
    stats.chars_tokenized += len(sp.old_window) + len(sp.new_window)
    local ← {}                                               # dict[str, int]
    for (g, c) in count_trigrams(sp.old_window): local[g] ← −c
    for (g, c) in count_trigrams(sp.new_window):
        v ← local.get(g, 0) + c
        if v = 0 and g ∈ local: delete local[g]; stats.cancelled_local += 1
        else: local[g] ← v
    _apply_delta(fid, local)
    stats.line_edits += 1
```

### 7.2 `_apply_delta` (Line-Delta)
```
function _apply_delta(fid, local):
    for (g, d) in local:                       # d ≠ 0
        gm ← delta_buf.setdefault(g, {})
        prev ← gm.get(fid, 0); new ← prev + d
        if new = 0:
            delete gm[fid]; _buffer_entries −= 1; stats.cancelled_revert += 1
            if gm empty: delete delta_buf[g]
        else:
            if prev = 0: _buffer_entries += 1
            gm[fid] ← new
        stats.buffer_writes += 1
    stats.peak_buffer_entries ← max(stats.peak_buffer_entries, _buffer_entries)
    _maybe_compact()
```
Note: `prev = 0` with `new = 0` cannot happen, because `d ≠ 0`.

In `engines/delta.py`, `_maybe_compact()` is called by each public operation after its counters
are updated, rather than inside `_apply_delta`, the same as the baseline. The trigger behaviour is
unchanged.

### 7.3 Line-Delta `compact`
```
function compact():
    if _buffer_entries = 0: return
    if before_compact: before_compact(self)
    t0 ← perf_counter_ns()
    sorted_deltas ← bucket_sort_by_fid(delta_buf, next_file_id)    # O(|B| + D)
    for (g, dl) in sorted_deltas:                                  # only touched trigrams
        F, Q ← main_fids.get(g, []), main_freqs.get(g, [])
        nf, nq ← [], []
        two-pointer merge F/Q with dl:
            main only  → keep
            delta only → assert d > 0; append (fid, d)
            both       → s ← q + d; assert s ≥ 0; append if s > 0
        _main_entries += len(nf) − len(F)
        if nf: main_fids[g], main_freqs[g] ← nf, nq                # swap references
        else: pop g from main_fids and main_freqs
    delta_buf.clear(); _buffer_entries ← 0
    record timing in stats (total, max, last); stats.compactions += 1
```
In `engines/delta.py` the merged lists for **every** touched trigram are built first and only then
installed, so atomicity covers the whole compaction, not just each trigram. The two "assert"
steps raise `InvariantViolation` (INV-03) rather than using `assert`, so they still run under
`python -O`. If one fails, the index and the buffer are left unchanged.

### 7.4 Query (shared skeleton, with an engine-specific `live(g, f)` and `candidates(g)`)

Implemented once in `engines/_shared.py` as `rarest_first_query`, so both indexed engines run
exactly the same procedure.
```
function query(pattern):
    p ← normalize(pattern); stats.queries += 1
    if len(p) < 3:                                    # includes ""
        stats.short_query_scans += 1
        return {f ∈ store.ids() : p ∈ store.text(f)}
    G ← query_trigrams(p)
    sort G by estimated size  |main_fids[g]| + |buffer[g]|   ascending     # rarest first
    C ← candidates(G[0])                              # live fids for the rarest trigram
    for g in G[1:]:
        if C empty: break
        C ← {f ∈ C : live(g, f)}                      # O(log |I[g]|) per test via bisect
    stats.candidates_verified += |C|
    return {f ∈ C : p ∈ store.text(f)}                # exact verification
```

- **Line-Delta** `candidates(g0)`: the fids in `main_fids[g0]` with `freq + Δ > 0`, plus the fids
  in `delta_buf[g0]` with `Δ > 0` that are not in main. `live(g, f)`: `main_freq(g, f) + Δ > 0`.
- **Baseline** `candidates(g0)`: `{f ∈ main_fids[g0] : f ∉ stale} ∪ buf[g0]`. `live` is as in M6.

`main_freq(g, f)` uses `bisect_left(main_fids[g], f)`. **Never** write `f in main_fids[g]`.

### 7.5 Baseline compaction
```
function compact():
    if _buffer_entries = 0 and stale empty: return
    sorted_buf ← bucket_sort_by_fid({g: [(f, None) for f in s] for g, s in buf}, next_file_id)
    for g in keys(main_fids) ∪ keys(sorted_buf):      # full pass over N: tombstones could be anywhere
        kept ← [f for f in main_fids.get(g, []) if f ∉ stale]
        merged ← two-pointer union of kept and sorted_buf[g]   (both sorted, disjoint)
        store or delete main_fids[g]; update _main_entries
    clear buf, buf_by_file, stale; _buffer_entries ← 0
```
The baseline also compacts when `stale` is non-empty and `B` is empty, so that pure deletions
eventually get cleaned up. The **trigger** rule, however, depends only on `buffer_entries`, the same
as Line-Delta.

### 7.6 `bulk_load` (both indexed engines)
```
function bulk_load(texts):
    require fresh index
    for fid, text in enumerate(texts):
        store.add(fid, text)
        for (g, c) in count_trigrams(store.text(fid)):     # baseline: trigram_set
            main_fids.setdefault(g, []).append(fid)        # fids increase ⇒ lists stay sorted
            main_freqs.setdefault(g, []).append(c)         # Line-Delta only
    next_file_id ← len(texts); update _main_entries
```
**Why this exists.** If the corpus were loaded with repeated `add_file` calls, `N` would start at 0,
so the trigger threshold would equal `min_compact_entries` and compaction would run every few files.
Initial ingestion would become roughly quadratic. `bulk_load` is linear, and because fids arrive in
increasing order the posting lists are sorted for free.

---

## 8. Formal Invariants

`audit()` checks these. Tests call it after every fuzz checkpoint and after every compaction.

| ID | Invariant | Applies to |
|---|---|---|
| INV-01 | For every live fid: `store.chunks(fid) == split_lines_lf(store.text(fid))`. This implies every chunk has length ≥ 1 and every non-final chunk ends with `\n`. | all |
| INV-02 | For every live fid and every trigram `g`: `main_freq(g,f) + Δ(g,f) == count_trigrams(text(f))[g]`. For deleted fids the live count is 0. | delta |
| INV-02b | For every live fid: the set `{g : live(g,f)}` equals `trigram_set(text(f))`. | baseline |
| INV-03 | Every value in `main_freqs` is > 0, and every live count is ≥ 0. | delta |
| INV-04 | `delta_buf` holds no 0 values and no empty inner dict. `_buffer_entries == Σ len(...)` (for the baseline: `buf`, `buf_by_file` and the counter are mutually consistent). | delta, baseline |
| INV-05 | Every `main_fids[g]` is strictly ascending and non-empty. `len(main_fids[g]) == len(main_freqs[g])`. `_main_entries == Σ len`. | delta, baseline |
| INV-06 | Immediately after `compact()`: `buffer_entries == 0`, and no deleted fid (and for the baseline no stale fid) appears in `main_fids`. | delta, baseline |

INV-02 is checked with a full recount, which costs O(total chars). It is meant for tests only and
must never run inside the engines' normal code paths.

---

## 9. Complexity Summary and Amortized Analysis

### 9.1 Per-operation costs

| Operation | Baseline | Line-Delta |
|---|---|---|
| `update_lines` (hunk mode) | O(L + U_F) | **O(k)** + list-shift caveat |
| `update_file_full` (watcher mode) | O(L + U_F) | O(L) comparison + O(k) tokenization + O(u) buffer writes |
| Buffer growth per edit | +U_F (replaces the file's previous entries) | +≤ u (cancellation can shrink it) |
| `add_file` | O(L) | O(L) |
| `delete_file` | O(U_F) | O(L) |
| `compact` | O(N + \|B\| + D) | O(N_touched + \|B\| + D) |
| `query` (filter) | O(\|I[g0]\| + \|B[g0]\| + \|C\|·r·log N) | same |
| `query` (verify) | O(Σ L over surviving candidates) | same |
| `bulk_load` | O(total chars) | O(total chars) |
| Extra main-index space | none (presence only) | +1 int per posting (frequency) |

### 9.2 Amortized bound (Tarjan potential method, from SDLC §3.4)

Take `Φ(B) = c₁(1+τ)/τ · |B|`. Then `Φ(B₀) = 0` and `Φ ≥ 0` always.

- **Edit without compaction:** the actual cost is `c₂k`, and `ΔΦ ≤ c₁(1+τ)/τ · u`, so the
  amortized cost is `O(k + u/τ)`. When an edit reverts an earlier change, `ΔΦ < 0`.
- **Compaction** at `|B| = τN`: the actual cost is `≤ c₁N(1+τ)`, assuming `D = O(N)`. Since
  `ΔΦ = −c₁N(1+τ)`, the amortized cost is `≤ 0`.

For a fixed τ and `u ≤ k`, the amortized cost per edit is `O(k)`, **independent of `L` and `N`**.
The report must state the `D = O(N)` assumption explicitly. With `min_compact_entries`, the trigger
is `|B| ≥ max(m, τN)`. When `τN < m`, compaction costs at most `c₁(N + m) ≤ c₁m(1+1/τ)`, which is a
constant, so the bound still holds.

### 9.3 Honest caveats (these go in the report)

1. **List splice.** `chunks[s:e] = new` costs O(m) for a pointer `memmove` when the number of lines
   changes. This is fast C code, but it is not O(k). A strict bound would need a piece table or a
   rope. That is future work.
2. **Worst-case versus amortized.** A single edit that triggers compaction still costs O(N).
   Amortization bounds the total over a sequence of edits, not the latency of each one.
3. **Watcher mode** costs O(L) for the comparison, but it still keeps the reduction in buffer
   growth and in how often compaction runs.

---

## 10. Testing and Verification Strategy

### 10.1 Test pyramid

| Tier | Location | What it covers | Gate |
|---|---|---|---|
| 1. Unit | `tests/unit/` | `normalize`, `split_lines_lf` (including `\x0b`, `\x0c`, ` `), `canonical_splice` (every rule and the postcondition), `boundary_context` (blank lines, file edges), trigrams, `LineStore`, bucket sort, `trim_common`, diff parser | 100% pass |
| 2. Contract | `tests/engines/test_contract.py` | The same behavioural tests, parametrized over `oracle`, `baseline` and `delta`, including errors and empty or short inputs | 100% pass |
| 3. Edge cases | `tests/edge_cases/` | TC-01 … TC-15 (below) | 100% pass |
| 4. Differential fuzz | `tests/fuzz/` | 3,000 operations, seed 42, all engines against the oracle, with `audit()` at checkpoints | 0 mismatches |
| 5. Integration | `tests/integration/` | Builds a temporary git repo, replays it, compares file texts with `git show` | Pass (skipped if git is missing) |

### 10.2 Edge-case matrix

TC-01 … TC-12 are taken from SDLC §5.2 unchanged. TC-13 … TC-15 are new.

| ID | Scenario | Pass criterion |
|---|---|---|
| TC-01 | Duplicate-trigram decrement (`return` ×5, remove one) | Live frequency goes 5→4 and the file still matches |
| TC-02 | Removing the last occurrence (`compute_tax` → `calc_vat`) | Old name stops matching immediately and the new name matches |
| TC-03 | Cross-line query after an edit | `bar:\n  ` matches and `foo:\n  ` no longer does |
| TC-04 | Edit right after two blank lines | Left context spans 2 chunks (`\n\n`) and `\n\nx` matches correctly |
| TC-05 | Splice without a final LF before a later line | Merged into `abcdef\n`, INV-01 holds, `cde` matches |
| TC-06 | Net-zero local cancellation | Shared trigrams leave `|B|` unchanged and `cancelled_local` > 0 |
| TC-07 | Edit, then undo | `|B|` returns to its earlier value and `cancelled_revert` > 0 |
| TC-08 | Delete, then compact | Gone from results immediately, no ghost entries after compaction |
| TC-09 | Empty and 1–2 character files | No errors, queries toggle correctly |
| TC-10 | Queries shorter than 3 characters (`''`, `a`, `xy`, `\n`) | Exact scan, matches the oracle |
| TC-11 | CRLF input | Normalized, so the cross-line LF query matches |
| TC-12 | 20+ compactions at τ = 0.05 | Lists sorted and frequencies positive after each one |
| TC-13 | Non-LF separators (`\x0b`, `\x0c`, ` `) inside lines | Not treated as line breaks, line count equals the `\n` count, matches the oracle |
| TC-14 | `bulk_load` against repeated `add_file` | Same query results and same `audit()`. `bulk_load` on a non-fresh index raises `IndexStateError` |
| TC-15 | `update_file_full` against an equivalent `update_lines` | Same text, same results. An unchanged text is a no-op (`|B|` unchanged) |

### 10.3 Differential fuzzer design (`tests/fuzz/fuzzer.py`)

- **Engines under test:** `delta` and `baseline`, each with `tau=0.05` and
  `min_compact_entries=8` so that compactions happen often, plus the `oracle`.
- **Initial corpus:** `bulk_load` of 8 generated files: empty, 1 character, only blank lines,
  code-like, and with or without a final newline.
- **Operation mix per step**, chosen with `rng`: `update_lines` 75%, `update_file_full` 10%,
  `add_file` 8%, `delete_file` 5%, forced `compact` 2%. The same operation is applied to all
  engines.
- **Text generator:** a small alphabet (`"ab \t:()_\n"` plus tokens such as `return`, `x`, `\r\n`,
  ` `) so that duplicate trigrams and line-boundary collisions are common. Replacement texts
  may lack a final newline.
- **Every 30 steps:** run 12 queries (positive substrings sampled from live files, including
  multi-line ones, plus random negative strings and short queries). Every engine must equal the
  oracle. Call `audit()` on every engine.
- **At the end:** force `compact()`, then `audit()` (INV-06).
- **When a mismatch happens:** print the seed, the step number and the last 20 operations so the
  failure can be reproduced.
- Seed 42 runs in the default suite. Seeds 1–20 with 10,000 steps each are marked `@slow`.

**As implemented** (`run_fuzz(seed, steps, ...)` in `tests/fuzz/fuzzer.py`):
- Besides the oracle, a plain-string model is kept. After **every** step, the touched file's text
  and line count must match the model in every engine. This checks the canonical-splice
  postcondition end to end. Query results are compared with both the model and the oracle.
- After **every** compaction (detected through `stats.compactions`), `buffer_entries` must be 0
  and `audit()` must pass (INV-06), as well as at every checkpoint.
- `update_file_full` steps are a mix of unchanged text (half of them CRLF-encoded, TC-15), one
  local change (the common watcher-mode case) and a completely new text. `update_lines` ranges
  are mostly local (≤ 3 lines), and occasionally span the rest of the file.
- The token set also contains a lone `\r`, `\x0b`, `\x0c` and U+2028, so normalization and non-LF
  separators (TC-13) are exercised.
- Any exception raised by an engine counts as a failure. The `FuzzFailure` message gives the seed,
  the step, the last 20 operations and the exact command to reproduce them:
  `python tests/fuzz/fuzzer.py --seed N --steps M`.
- `test_differential_fuzz.py` also checks that the fuzzer catches deliberately broken engines:
  one that drops a query result, one that forgets the 2-character boundary context (risk R-01)
  and one that does not cancel a deleted file's postings.

---

## 11. Benchmarking Design

### 11.1 Repositories (`benchmarks/repos.json`)

| Name | URL | Extensions | Role |
|---|---|---|---|
| flask | `https://github.com/pallets/flask` | `.py` | Small/medium, used for the demo |
| requests | `https://github.com/psf/requests` | `.py` | Many single-line fixes |
| redis | `https://github.com/redis/redis` | `.c,.h` | Large files (L ≫ k), the main stress test |

The base revision is `HEAD~{commits}` on the first-parent chain, and the replay covers the next
`commits` (default 1,000) first-parent commits. Each repository's resolved base SHA is recorded in
`meta.json`.

### 11.2 Engine configurations

| Config id | Engine | Replay mode | Purpose |
|---|---|---|---|
| `baseline-file` | FileDirtyBufferIndex | file | Industry-standard comparator |
| `delta-hunk` | LineDeltaIndex | hunk | Proposed design with IDE hunk events |
| `delta-file` | LineDeltaIndex | file | Proposed design in watcher mode |
| `baseline-hunk` *(optional ablation)* | FileDirtyBufferIndex | hunk | Shows the cost when the baseline re-tokenizes on every hunk |

Each configuration is run for τ ∈ {0.02, 0.05, 0.10, 0.20}, giving 12 required runs per repository.

### 11.3 Metrics

| ID | Metric | Source |
|---|---|---|
| M-01 | Per-file-event latency p50/p95/p99, plus `chars_tokenized` per event | `events.csv` |
| M-02 | Number of compactions, cumulative and maximum compaction time | `events.csv`, `stats` |
| M-03 | Buffer growth per event, `cancelled_local`, `cancelled_revert`, empirical U_F/u ratio | `events.csv`, `stats` |
| M-04 | Main-index bytes, peak buffer bytes, store bytes (deep size), tracemalloc peak | `memory.csv` |
| M-05 | Query latency p50/p99 for the 3 engines and the oracle | `queries.csv` |

### 11.4 The four required plots (300 DPI PNG, colour-blind-safe palette)

1. **Edit latency against file length L.** Binned median with a p95 band, log x-axis, one line per
   engine configuration at τ = 0.10. A companion panel shows `chars_tokenized` against L, which is
   deterministic.
2. **Cumulative compaction time against commit index.** Step lines for τ ∈ {0.05, 0.10, 0.20}, for
   baseline and delta.
3. **Memory.** Stacked bars of main index and peak buffer per engine configuration at τ = 0.10. The
   store is shown separately, because it is identical for every engine.
4. **Query latency.** Box plot per engine, including the brute-force oracle.

### 11.5 Measurement hygiene

`perf_counter_ns` timing; `gc.collect()` between runs; tracemalloc only in the memory pass; diffs
pre-parsed and cached; no printing inside timed sections; machine details in `meta.json`. Threats to
validity (Python constant factors, commit granularity versus keystroke granularity, the crossover
point for small files) are discussed in the report, following SDLC §6.4.

---

## 12. Coding Standards and Tooling

### 12.1 Style
- PEP 8, enforced by ruff (line length 100). `from __future__ import annotations` in every module.
- Full type hints. `mypy --strict` must pass on `src/`.
- Docstrings on all public APIs, stating complexity and invariants.
- `@dataclass(slots=True)` for value types. The engines are normal classes.
- No printing in library code. `replay` and `bench` use `logging.getLogger(__name__)`.

### 12.2 Determinism
- Randomness only through an injected `random.Random`. The default seed is 42.
- Iterating over dicts in insertion order is deterministic in CPython 3.7+ and may be relied on.
  Sets must never be iterated where the order affects output; sort them first.

### 12.3 Hot-path rules
| Banned | Use instead |
|---|---|
| `fid in main_fids[g]` | `bisect_left` |
| `list.pop(0)` / `list.insert(0, …)` | indices, or `collections.deque` |
| `sorted()` inside compaction | `bucket_sort_by_fid` |
| Iterating all of `delta_buf` or `main_fids` outside `compact`/`audit` | per-trigram access |
| `defaultdict` for `delta_buf` | plain dict with `setdefault` on writes, `.get` on reads |
| `str.splitlines` | `split_lines_lf` |
| Rebuilding `''.join(chunks)` on every query | `LineStore.text()` cache |

### 12.4 Git workflow
Branches are named `s<N>-<topic>` after the build step (§13.1) and merged into `main` through pull
requests with at least one review. CI must pass before merging. Commit messages follow the
conventional style (`feat:`, `fix:`, `test:`, `docs:`, `bench:`). See §13.3 for the group rules.

---

## 13. Implementation Plan, Build Steps and Work Split

**Naming convention.** **M1–M11** always means a *module* (§6). **S0–S11** always means a *build
step* (§13.1). Use these labels in branch names, pull requests and group discussions so that
"M7" (the Line-Delta engine) is never confused with "S7" (edge-case and fuzz tests).

### 13.1 Build steps

Each step ends with a **Definition of Done (DoD)**. A step may start as soon as the steps in
"Depends on" are merged. It does not have to wait for the steps before it in the table.
SDLC sprint mapping: Sprint 1 = S0–S3, Sprint 2 = S4–S7, Sprint 3 = S8–S11.

| Step | Name | Modules | Deliverables | Depends on | DoD |
|---|---|---|---|---|---|
| S0 | Scaffolding | — | `pyproject.toml`, package skeleton, Makefile, CI, `.gitignore`, SDLC docx moved to `docs/reference/` | — | `pip install -e .[dev]` works, smoke test passes, lint is clean |
| S1 | Core text & trigrams | M1, M2 | `core/text.py`, `core/trigrams.py`, unit tests | S0 | All unit tests pass, including the splice postcondition property test (seeded, 2,000 cases) |
| S2 | Shared core | M3, M4 | `core/line_store.py`, `config.py`, `stats.py`, `errors.py`, `protocol.py`, `compaction.py`, unit tests | S1 | Unit tests pass, mypy strict is clean. **Core API frozen** (§13.3) |
| S3 | Oracle + contract tests | M5 | `engines/oracle.py`, `tests/engines/test_contract.py` | S2 | The oracle passes the contract suite |
| S4 | Baseline engine | M6 | `engines/baseline.py`, baseline-specific tests | S3 | Contract suite passes, plus the baseline's own tests |
| S5 | Line-Delta engine | M7 | `engines/delta.py`, delta-specific tests | S3 | Contract suite passes, plus delta-specific tests |
| S6 | Watcher mode | M8 (+ M6, M7) | `diffing/line_diff.py`, `update_file_full` in both engines | S1 (M8 itself); S4 + S5 (engine wiring) | `test_line_diff` and TC-15 pass |
| S7 | Edge cases + fuzzer | tests for M5–M8 | `tests/edge_cases`, `tests/fuzz` | S4, S5, S6 | TC-01…TC-15 pass, 3,000-op fuzz at seed 42 has 0 mismatches, slow seeds pass |
| S8 | Git replay | M9 | `replay/*`, parser fixtures, integration test | S2 (develop against the Oracle) | 1,000 Flask commits replay with `--verify` and no divergence |
| S9 | Benchmark harness | M10 (except plots) | `bench/*`, `repos.json`, `benchmarks/README.md` | S8 (develop against the Oracle); S4 + S5 for real runs | One full run on Flask writes all CSVs and `meta.json`, and the consistency check passes |
| S10 | Plots + full runs | M10 (plots) | `bench/plots.py`; runs on flask, requests and redis | S7, S9 | 4 PNGs per repository, numbers taken only from real runs |
| S11 | Demo + docs | M11 | `demo/app.py`, README, report figures | S8 (develop against the Oracle); S4 + S5 for the final demo | The 5-minute demo script runs offline end to end |

### 13.2 Module dependencies and work packages

```
          M1 text ──► M2 trigrams
            │            │
            ▼            ▼
          M3 line_store   M4 protocol/config/stats/errors/compaction
            │            │
            └─────┬──────┘                 M8 line_diff (needs only M1)
                  ▼
     ┌────────────┼────────────┐
     ▼            ▼            ▼
  M5 oracle   M6 baseline   M7 delta  ◄── M8
     │            │            │
     └────────────┼────────────┘
                  ▼
             M9 replay  (needs M1, M3, M4 + any engine)
                  │
          ┌───────┴───────┐
          ▼               ▼
     M10 bench        M11 demo
```

Once S2 is merged, the remaining work splits into **three packages that can run in parallel**,
because every package codes only against the `TrigramIndex` protocol. The Oracle (S3) stands in
for the real engines until they are finished.

| Package | Steps | Modules | Profile | Owner(s) |
|---|---|---|---|---|
| **WP-A: Engines & correctness** | S3, S4, S5, S6, S7 | M5, M6, M7, M8 + edge-case and fuzz tests | Core algorithm; needs the deepest understanding of §7–§9 | _TBD_ |
| **WP-B: Git replay & benchmarks** | S8, S9, S10 | M9, M10 | Git, parsing, measurement, plotting | _TBD_ |
| **WP-C: Demo & documentation** | S11, report, slides | M11, `docs/report`, `docs/slides` | Streamlit UI, writing the report and viva deck | _TBD_ |

S0–S2 (the shared core) should be done first, by one person or together as a group, because
every package depends on it.

**Suggested hand-offs**
- WP-A tells WP-B and WP-C when S4 and S5 are merged, so they can swap the Oracle for the real
  engines.
- WP-B gives WP-C the plots (S10) for the report and slides.
- WP-A writes the report's algorithm, proof and verification chapters (§7–§10). WP-B writes the
  evaluation chapter. WP-C writes the rest and assembles the report.

### 13.3 Integration rules for the group

1. **The core API is frozen after S2.** Changing any signature in `core/` (M1–M4) needs a pull
   request that the whole group reviews, and this document must be updated in the same PR.
2. **Code only against the protocol.** Replay, bench and demo code must never import engine
   internals, only `TrigramIndex`, `IndexConfig`, `IndexStats` and `ENGINE_REGISTRY`.
3. **One step per branch.** Name branches `s<N>-<topic>` (for example `s5-delta-engine`), open a
   pull request into `main`, and get at least one review from someone outside the work package.
   CI must be green before merging.
4. **This document is the contract.** If an implementation needs to differ from it, update this
   document in the same PR and add the change to §14.
5. **Tests are part of the deliverable.** A step is done only when its DoD tests are merged.

---

## 14. Deviations from the SDLC Reference

| # | SDLC says | This design | Reason |
|---|---|---|---|
| D1 | `str.splitlines(keepends=True)` | `split_lines_lf` (split on `\n` only) | `splitlines` also splits on `\v`, `\f`, `\x1c`–`\x1e`, `\x85`, ` ` and ` `, which breaks INV-01 and Git line alignment (TC-13) |
| D2 | Ingestion through repeated `add_file` | `bulk_load` on a fresh index | Repeated `add_file` on an empty main index triggers compaction every ~64 entries, making ingestion roughly quadratic |
| D3 | `git log --no-merges -p` | First-parent chain, one `git diff` per commit against its first parent | Skipping merges drops their changes, so the replayed state drifts and later hunks no longer apply |
| D4 | Running line offset across hunks | Hunks applied bottom-up in old coordinates | Simpler, and correct by construction |
| D5 | `subprocess` with `text=True` | Read bytes, split on `\n`, decode each line | Universal newlines turn lone `\r` into line breaks |
| D6 | `delta_buf` is a `defaultdict` | Plain `dict` with `setdefault` | Prevents empty entries being created by reads, which would break INV-04 |
| D7 | `delete_file` on an unknown fid silently returns | Raises `UnknownFileError` | Fail fast. Uniform across engines |
| D8 | Baseline edit granularity not specified | In replay the baseline gets one full update per file per commit | Stronger and fairer baseline ("never handicap the baseline") |
| D9 | Joins chunks on every candidate check | Cached text in `LineStore`, shared by all engines | Removes an O(L) cost per candidate. The memory cost is reported |
| D10 | Edit latency measured per hunk | Latency per file event (sum over hunks) | Directly comparable with file-mode engines |
| D11 | Module names `delta_index.py` and similar under a flat `src/` | Package `trigram_delta` with `core/engines/replay/bench` | Standard installable src-layout, clear layering |
| D12 | — | Deterministic work counters (`chars_tokenized`, `buffer_writes`) | Machine-independent evidence that complements timings |

---

## 15. Requirements Traceability Matrix

| Req | Module(s) | Verified by |
|---|---|---|
| FR-01 Corpus ingestion with identical dense IDs | `bulk_load` (M6, M7), `Replayer.load_base` | TC-14, contract tests, replay fid assertion |
| FR-02 Incremental line edit | M7 `update_lines`, M3 | TC-01…07, fuzz |
| FR-03 Watcher diff mode | M8, `update_file_full` | TC-15, fuzz |
| FR-04 File add/delete | M5–M7 | TC-08, contract, fuzz |
| FR-05 Cross-line queries | M1 `boundary_context`, query | TC-03, TC-04, TC-11, fuzz |
| FR-06 Short-query fallback | query | TC-10 |
| FR-07 Zero false positives/negatives | query verification | Fuzz against the oracle, benchmark consistency hashes |
| FR-08 Threshold compaction | `_maybe_compact`, `compact` | TC-12, delta-specific tests |
| FR-09 Net-zero cancellation | M7 §7.1–7.2 | TC-06, TC-07 |
| FR-10 Git diff replay | M9 | Parser tests, integration test |
| FR-11 Telemetry | `IndexStats`, `EventRecord` | Unit tests on counters |
| FR-12 Split-screen demo | M11 | Demo checklist |
| NFR-01 Amortized bound | M7 | §9 proof, Plot 1 |
| NFR-02 Linear bucket compaction | `core/compaction.py` | `test_compaction_sort`, code review against §12.3 |
| NFR-03 Rarest-first pruning | query | Unit test on `candidates_verified` |
| NFR-04 Reproducibility | seeds, `meta.json` | Running a benchmark twice gives identical work counters |
| NFR-05 Memory transparency | `bench/memory.py` | `memory.csv` |
| NFR-06 Stdlib-only core | `pyproject` dependencies are empty | CI installs without extras and runs the core tests |
| NFR-07 Interchangeable API | `core/protocol.py` | Contract suite parametrized over all engines |
| NFR-08 Code quality | ruff, mypy | CI |

---

## 16. Risks and Mitigations

| Risk | Mitigation in this design |
|---|---|
| R-01 Cross-line trigram drift | `boundary_context` lemma (M1), `canonical_splice`, TC-03/04/05/13, fuzz |
| R-02 Hidden O(N) Python operations | §12.3 banned list, `bulk_load`, plain dict, cached text |
| R-03 Unfair baseline | Shared components (M1–M4), baseline in file mode, optional `baseline-hunk` ablation |
| R-04 Git encoding or binary crashes | Byte-level parsing, `errors="replace"`, filters, lone-CR policy |
| R-05 Novelty challenge in the viva | Contribution framed as engineering + proof + measurement, with prior art cited (SDLC §0C) |
| R-06 Replay divergence | First-parent diffs, bottom-up hunks, shadow store with range validation, `--verify` |
| R-07 Memory blow-up on large repos | `bulk_load` writes straight into the main index, diffs streamed and cached, 1 MiB file cap |

---

## 17. Out of Scope / Future Work

- Piece table or rope line store, for a strict O(k + log m) bound on structural inserts.
- Background or double-buffered compaction, or Bentley–Saxe tiers, to remove worst-case pauses.
- Compiling regular expressions into trigram boolean queries.
- Sparse n-grams (in the style of Blackbird or Cursor) for better query selectivity.
- Persistence (WAL, mmap) and concurrent readers.
- Remapping file IDs when `next_file_id ≫ live files`.
- A C++ or Rust port with varint-compressed postings, to measure the real space overhead.
