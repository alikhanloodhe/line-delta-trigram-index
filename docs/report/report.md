# Amortized Line-Level Signed Frequency-Delta Updates for Incremental Trigram Code Search

**Course:** Design and Analysis of Algorithms (7th Semester)  
**Package:** `trigram_delta` (`line-delta-trigram-index` v1.0.0)  
**Implementation Reference:** [`docs/DESIGN.md`](../DESIGN.md)

---

## Abstract

Inverted trigram indexes power sub-millisecond literal and regex code search across large repositories, yet maintaining them incrementally during editing remains expensive under standard file-level dirty-buffer architectures (used in PostgreSQL GIN `fastupdate`, Apache Lucene segments, and Google Zoekt). When a single line changes inside an $L$-character file containing $U_F$ distinct trigrams, file-level engines invalidate the whole document via a tombstone and re-tokenize all $L$ characters into a write buffer, incurring $\Omega(L + U_F)$ work per edit and frequent $O(N)$ full-index compactions.

We design, formally prove, and empirically evaluate a **Line-Level Signed Frequency-Delta Trigram Index (`LineDeltaIndex`)**. By storing per-file trigram **frequencies** in sorted posting lists and restricting re-tokenization to the edited line slice widened by **at most two boundary characters on each side**, each edit computes an exact signed multiset difference over a window of size $k$ and writes only $u \le k$ non-zero net deltas into a write buffer $B$. Using Tarjan's potential method with $\Phi(B) = c_1 \frac{1+\tau}{\tau} |B|$ and linear $O(|B| + D)$ bucket-sort compaction touching only modified trigrams, we prove an amortized edit cost of **$O(k + u/\tau)$**, independent of file length $L$ and total index postings $N$.

Across 1,000 real first-parent Git commits on three open-source repositories (`pallets/flask`, `psf/requests`, and `redis/redis`) at $\tau = 0.10$, `LineDeltaIndex` in hunk mode achieves **100% query-result parity** with a brute-force oracle across all 3,030 consistency checkpoints while reducing characters tokenized by **12.8× (`flask`)**, **7.0× (`requests`)**, and **43.0× (`redis`)**; reducing median edit latency by **25.3×**, **24.1×**, and **95.1×**; and cutting cumulative compaction stall time by **8.9×**, **5.9×**, and **27.3×**, at the cost of a **1.80×–1.83×** increase in main-index memory from storing one frequency integer per posting.

---

## 1. Introduction & Problem Statement

Interactive development environments and local code-search engines must answer literal substring queries across thousands of source files while continuously absorbing small, localized edits. An inverted trigram index maps each 3-character substring $g$ to the set of live file identifiers containing $g$, pruning non-matching files before exact substring verification.

While query pruning is fast, **index maintenance on small edits** creates a severe asymmetry in standard architectures:

1. **Full-file re-tokenization ($O(L)$):** Modifying 20 characters in a 4,000-line C file (`L ≈ 150,000`) forces a file-level engine to re-scan and re-hash all 150,000 characters.
2. **Buffer bloat ($U_F$ vs. $u$):** A file-level buffer inserts all $U_F$ distinct trigrams of the modified file on every edit, rapidly crossing the compaction threshold $\lceil \tau N \rceil$.
3. **Full-index compaction ($O(N)$):** Tombstoned file IDs can reside in *any* posting list across the main index $I$, forcing compaction to scan all $N$ postings even when only a handful of trigrams changed.

### Honest Novelty Framing & Prior Art

This project's contribution is **engineering, formal proof, and controlled empirical measurement**, not a claim of theoretical novelty in inverted-index fundamentals:

- **Russ Cox (2012)** popularized trigram inverted indexing for Google Code Search regex matching [Cox12].
- **PostgreSQL GIN `fastupdate`** and **Apache Lucene** batch updates into a pending list / mutable segment and merge them lazily, using tombstones for deletions and updates [PG-GIN, Lucene].
- **Google Zoekt** builds immutable trigram shards and re-indexes modified files at shard/document granularity [Zoekt].
- **Frequency-weighted / signed delta postings** are well-known in information retrieval for term-frequency maintenance. Our contribution applies signed per-file trigram frequency deltas to **canonical LF-only line splices** with a **2-character boundary window**, proves the exact multiset invariant, derives the $O(k + u/\tau)$ amortized bound under Tarjan's potential method, and conducts a **fair, contamination-free head-to-head benchmark** against a strong file-level dirty-buffer baseline sharing identical supporting primitives.

---

## 2. Formal Problem Model & System Architecture

### 2.1 Canonical Text & Line Representation

Cross-platform repositories mix `\n`, `\r\n`, and non-LF Unicode line separators (`\v`, `\f`, `\x1c`–`\x1e`, `\x85`, `\u2028`, `\u2029`). Python's built-in `str.splitlines()` splits on all of these characters, whereas Git counts line numbers strictly on `\n` (`0x0A`). Using `splitlines()` therefore misaligns Git diff hunks and breaks cross-line trigram invariants.

We define canonical text normalization and line splitting in one shared module (`core/text.py`):

- **`normalize(text)`:** Converts `\r\n` $\to$ `\n`, then lone `\r` $\to$ `\n` in $O(|text|)$.
- **`split_lines_lf(text)`:** Splits strictly on `\n`, keeping the trailing `\n` on every chunk except possibly the final chunk, producing no empty chunks and guaranteeing `"".join(chunks) == text` (**INV-01**).
- **Trigram extraction (`core/trigrams.py`):** Every 3 consecutive Unicode code points of normalized text, including trigrams spanning `\n` boundaries. Strings shorter than 3 characters produce zero trigrams and are handled by an exact fallback scan during queries.

### 2.2 Layered Architecture & Fair-Comparison Contract

All three engines implement one `TrigramIndex` protocol (`core/protocol.py`):

| Layer | Modules | Responsibility |
|---|---|---|
| **Core (shared, stdlib)** | `core.text`, `core.trigrams`, `core.line_store`, `core.compaction`, `core.config`, `core.stats`, `core.errors` | Single definition of canonical lines, `LineStore` text cache, $O(|B|+D)$ bucket sort, compaction trigger rule |
| **Diffing** | `diffing.line_diff` (`trim_common`) | Linear common prefix/suffix trim for watcher mode (`update_file_full`) |
| **Engines** | `engines.oracle`, `engines.baseline`, `engines.delta`, `engines._shared` | `BruteForceOracle`, `FileDirtyBufferIndex`, `LineDeltaIndex`, shared `rarest_first_query` |
| **Workload** | `replay.git_source`, `diff_parser`, `filters`, `events`, `replayer` | First-parent raw-byte Git extraction, `-U0` diff parsing, bottom-up hunk events |
| **Harness & Demo** | `bench` (`workload`, `memory`, `metrics`, `runner`, `plots`, `cli`), `demo` | Timing/memory passes, SHA-256 query verification, 300-DPI plots, offline Streamlit UI |

To eliminate unfair comparison (Risk R-03), `FileDirtyBufferIndex` and `LineDeltaIndex` share the **exact same** `LineStore` (with cached joined text), tokenizer alphabet, `IndexConfig.should_compact` trigger rule, `bucket_sort_by_fid` compaction sort, and `rarest_first_query` verification loop. Moreover, in Git replay the baseline is driven in **file mode** (one `update_file_full` per modified file per commit, rather than per-hunk re-tokenization), and unchanged full-file updates short-circuit as no-ops.

---

## 3. Algorithmic Design

### 3.1 File-Level Dirty-Buffer Baseline (`FileDirtyBufferIndex`)

State consists of presence-only sorted posting lists `main_fids[g]`, a tombstone set `stale` of modified/deleted file IDs, a dirty buffer `buf[g] -> set[fid]`, and a reverse index `buf_by_file[fid] -> set[g]` for $O(U_F)$ replacement.

- **On `update_lines` or `update_file_full`:** Update `LineStore`; drop `fid`'s previous buffered trigrams via `buf_by_file`; compute `trigram_set(store.text(fid))` in $O(L)$; insert into `buf` and `buf_by_file`; mark `fid` in `stale`.
- **Live membership:** `(fid in buf[g]) or (fid not in stale and bisect(main_fids[g], fid))`.
- **On `compact()`:** Bucket-sort `buf` in $O(|B| + D)$, then scan **all** $g \in \text{keys}(I) \cup \text{keys}(B)$, filtering stale IDs out of `main_fids[g]` and merging with sorted buffer IDs. Cost: **$O(N + |B| + D)$**.

### 3.2 Line-Level Signed Frequency-Delta Index (`LineDeltaIndex`)

State consists of parallel sorted posting lists `(main_fids[g], main_freqs[g])` with every frequency $> 0$, and a plain dictionary `delta_buf[g][fid] -> int` storing non-zero signed deltas (never a `defaultdict`, preventing read-induced empty dicts that would break **INV-04**).

#### Algorithm 1: `update_lines(fid, start, end, new_lines)`
```text
sp ← store.replace_lines(fid, start, end, new_lines)   // canonical splice + 2-char contexts
stats.chars_tokenized += len(sp.old_window) + len(sp.new_window)
local ← {}
for (g, c) in count_trigrams(sp.old_window): local[g] ← -c
for (g, c) in count_trigrams(sp.new_window):
    v ← local.get(g, 0) + c
    if v == 0 and g in local:
        delete local[g]; stats.cancelled_local += 1
    else:
        local[g] ← v
_apply_delta(fid, local)
_maybe_compact()
```

#### Algorithm 2: `_apply_delta(fid, local)` & Touched-Only `compact()`
```text
function _apply_delta(fid, local):
    for (g, d) in local:                         // d != 0 guaranteed
        gm ← delta_buf.setdefault(g, {})
        prev ← gm.get(fid, 0); nxt ← prev + d
        if nxt == 0:
            delete gm[fid]; _buffer_entries -= 1; stats.cancelled_revert += 1
            if gm is empty: delete delta_buf[g]
        else:
            if prev == 0: _buffer_entries += 1
            gm[fid] ← nxt
        stats.buffer_writes += 1
    stats.peak_buffer_entries ← max(stats.peak_buffer_entries, _buffer_entries)

function compact():
    if _buffer_entries == 0: return
    sorted_deltas ← bucket_sort_by_fid(delta_buf, next_file_id)   // O(|B| + D), no comparison sort
    staged ← {}
    for (g, dl) in sorted_deltas:                                   // ONLY touched trigrams!
        F, Q ← main_fids.get(g, []), main_freqs.get(g, [])
        (nf, nq) ← two_pointer_merge(F, Q, dl)                      // assert sum >= 0; drop sum == 0
        staged[g] ← (nf, nq)
    commit staged atomically into main_fids / main_freqs; delta_buf.clear(); _buffer_entries ← 0
```

Because deletions negate the removed file's trigram counts into `delta_buf` (`-count(text)`), compaction in `LineDeltaIndex` **never scans untouched trigrams**—its cost is $O(N_{\text{touched}} + |B| + D) \le O(N + |B| + D)$.

#### Algorithm 3: `bulk_load(texts)` & Rarest-First `query(pattern)`
Initial corpus ingestion via `bulk_load` assigns `fid = 0, 1, ..., len(texts) - 1` sequentially directly into `main_fids` / `main_freqs` in $O(\text{total chars})$, keeping lists sorted for free and avoiding quadratic repeated compaction at small $N$. Queries shorter than 3 characters scan live files directly; longer queries extract distinct trigrams $G$, sort $G$ ascending by estimated posting size $|I[g]| + |B[g]|$ (rarest first), intersect live membership via `bisect_left` in $O(\log |I[g]|)$, and verify exact normalized substrings over surviving candidates.

---

## 4. Correctness Proofs & Formal Invariants

### 4.1 Boundary-Window Correctness Lemma

Let a normalized file text before an edit be $P + X + S$, where $X$ is the replaced slice, $P$ is the unchanged prefix, and $S$ is the unchanged suffix. After replacing $X$ with $X'$, the new text is $P + X' + S$. Define the 2-character boundary contexts $l = P[-2:]$ and $r = S[:2]$.

**Lemma.** *For every trigram $g$, the whole-file multiset change equals the local boundary-window multiset change:*
$$\operatorname{count}(P + X + S)[g] - \operatorname{count}(P + X' + S)[g] = \operatorname{count}(l + X + r)[g] - \operatorname{count}(l + X' + r)[g].$$

**Proof.** Partition the set of 3-character positions in $P + X + S$ into three disjoint subsets:
1. Positions lying wholly inside $P$ (ending at or before index $|P| - 1$).
2. Positions lying wholly inside $S$ (starting at or after index $|P| + |X|$).
3. Boundary-crossing or interior positions intersecting $X$ (starting at $\ge |P| - 2$ and ending at $\le |P| + |X| + 1$).

Positions in (1) have identical text and multiplicity in both $P + X + S$ and $P + X' + S$, so they cancel identically in the difference $\operatorname{count}(P+X+S) - \operatorname{count}(P+X'+S)$. Likewise, positions in (2) are merely shifted by $|X'| - |X|$ and have identical multiplicity in both strings, so they also cancel identically. Every position in (3) uses at most the last 2 characters of $P$ (namely $l$) and at most the first 2 characters of $S$ (namely $r$), so it appears inside $l + X + r$ (respectively $l + X' + r$). Finally, $|l| \le 2 < 3$ and $|r| \le 2 < 3$, so neither $l$ nor $r$ alone can form a spurious trigram not intersecting $X$ (or $X'$). Therefore, the multiset difference across the whole file equals $\operatorname{count}(l + X + r) - \operatorname{count}(l + X' + r)$ identically. $\blacksquare$

### 4.2 Canonical Splice Postcondition

Because `split_lines_lf` permits a chunk without trailing `\n` **only** at the final index `len(chunks) - 1`, splicing an arbitrary `new_text` at `[start, end)` could create an invalid non-final chunk lacking `\n`. `canonical_splice` widens `[start, end)` by at most one line on the left (when `chunks[start - 1]` lacks `\n` and `new_text != ""`) and one line on the right (when `end < len(chunks)` and `new_text` lacks `\n` and `new_text != ""`), guaranteeing:
$$\text{chunks}[:s'] + \text{split\_lines\_lf}(\text{merged}) + \text{chunks}[e':] \equiv \text{split\_lines\_lf}(\text{prefix} + \text{new\_text} + \text{suffix}).$$

### 4.3 Formal Invariants (`audit()`)

| ID | Formal Invariant | Checked Engines |
|---|---|---|
| **INV-01** | $\forall \text{live } f$: `store.chunks(f) == split_lines_lf(store.text(f))` | All |
| **INV-02** | $\forall \text{live } f, g$: $\text{main\_freq}(g,f) + \Delta(g,f) = \operatorname{count}(text(f))[g]$; for deleted $f$, live count $= 0$ | `LineDeltaIndex` |
| **INV-02b** | $\forall \text{live } f$: $\{g : \text{live}(g,f)\} = \operatorname{trigram\_set}(text(f))$ | `FileDirtyBufferIndex` |
| **INV-03** | Every main frequency $> 0$, and every live count $\ge 0$ | `LineDeltaIndex` |
| **INV-04** | `delta_buf` holds no `0` values and no empty inner dicts; `_buffer_entries` equals $\sum \lvert\text{buf}[g]\rvert$ | `LineDeltaIndex`, `Baseline` |
| **INV-05** | Every `main_fids[g]` is strictly ascending and non-empty; parallel lengths match | `LineDeltaIndex`, `Baseline` |
| **INV-06** | Immediately after `compact()`: `buffer_entries == 0` and zero deleted/stale fids remain in `I` | `LineDeltaIndex`, `Baseline` |

---

## 5. Amortized Complexity Analysis & Honest Caveats

### 5.1 Tarjan Potential Proof

Let $N = |I|$ be the number of postings in the main index, $D = \text{next\_file\_id}$ be the fid domain size, $\tau \in (0, 1)$ be the compaction ratio, $m = \text{min\_compact\_entries} \ge 1$, $k = |l + X + r| + |l + X' + r|$ be the edit-window character count, and $u \le k$ be the number of distinct trigrams with non-zero net change written into $B$.

**Assumption:** Active churn satisfies $D = O(N)$ (if a workload creates and deletes exponentially more files than live postings, periodic fid compaction would be needed; see §10). Under $D = O(N)$ and linear bucket-sort compaction (`bucket_sort_by_fid` + two-pointer merge), one compaction of buffer size $|B|$ into an index of size $N$ has actual cost:
$$T_{\text{compact}} \le c_1 (N + |B|).$$

Define the Tarjan potential function [Tar85]:
$$\Phi(B) = c_1 \frac{1 + \tau}{\tau} |B|.$$
Initially $B_0 = \emptyset \implies \Phi(B_0) = 0$, and $\Phi(B) \ge 0$ at all states.

1. **Non-compacting edit:** Actual cost is $T_{\text{edit}} \le c_2 k + c_3 u \le (c_2 + c_3) k$. Buffer size increases by at most $u$ entries ($\Delta |B| \le u$; when edits revert prior deltas, $\Delta |B| < 0$). Thus:
   $$\hat{T}_{\text{edit}} = T_{\text{edit}} + \Delta\Phi \le c_2 k + c_3 u + c_1 \frac{1 + \tau}{\tau} u = O\!\left(k + \frac{u}{\tau}\right).$$
2. **Compaction step (`|B| >= max(m, ceil(tau * N))`):**
   - *Regime $\tau N \ge m$:* At trigger, $|B| \ge \tau N$, so $N + |B| \le |B|(1 + 1/\tau) = \frac{1+\tau}{\tau}|B|$. Compaction resets $B' = \emptyset$, so $\Delta\Phi = -c_1 \frac{1+\tau}{\tau}|B|$:
     $$\hat{T}_{\text{compact}} = T_{\text{compact}} + \Delta\Phi \le c_1(N + |B|) - c_1\frac{1+\tau}{\tau}|B| \le 0.$$
   - *Regime $\tau N < m$:* Compaction triggers at $|B| \ge m > \tau N$, costing at most $c_1(N + m) < c_1 m(1 + 1/\tau) = O(m/\tau)$, a constant independent of $N$ and $L$ for fixed $(m, \tau)$.

Hence, for fixed $(\tau, m)$ and $u \le k$, the amortized cost per edit is **$O(k)$**, independent of file length $L$ and main index size $N$.

### 5.2 Per-Operation Complexity Summary

| Operation | `FileDirtyBufferIndex` (Baseline) | `LineDeltaIndex` (Proposed) |
|---|---|---|
| `update_lines` (hunk mode) | $O(L + U_F)$ | **$O(k)$** (+ list-shift caveat) |
| `update_file_full` (watcher mode) | $O(L + U_F)$ | $O(L)$ compare + $O(k)$ tokenize + $O(u)$ buffer |
| Buffer growth per edit | $+U_F$ (full file trigrams) | $\le +u$ (cancellations shrink $\|B\|$) |
| `add_file` / `delete_file` | $O(L)$ / $O(U_F)$ | $O(L)$ / $O(L)$ |
| `compact()` | $O(N + \|B\| + D)$ | $O(N_{\text{touched}} + \|B\| + D)$ |
| `query(p)` | $O(\|I[g_0]\| + \|B[g_0]\| + \|C\| r \log N + \sum L_C)$ | Same |
| Main-index space per posting | 1 integer (`fid`) | 2 integers (`fid`, `freq`) |

### 5.3 Honest Algorithmic Caveats

1. **Python list splice shift:** Replacing `chunks[s:e] = new_chunks` in a Python `list` performs an $O(m)$ pointer `memmove` when the line count changes in an $m$-line file. While fast in CPython C code, achieving a strict $O(k + \log m)$ worst-case structural bound requires a rope or piece table.
2. **Worst-case single-edit pause:** Amortization bounds total sequence cost, not individual tail latency; a single edit that triggers compaction still incurs $O(N_{\text{touched}} + |B| + D)$ work.
3. **Watcher mode (`update_file_full`):** When only full post-edit text is available without hunk coordinates, `trim_common` scans $O(L)$ characters in the common prefix/suffix, though it preserves the full reduction in tokenization, buffer growth, and compaction frequency.

---

## 6. Verification & Differential Fuzzing

Correctness was established prior to performance benchmarking through a five-tier verification pyramid (`471` fast tests + `20` slow fuzz seeds):

1. **Unit tests (`tests/unit/`):** Normalization, LF-only splitting with `\x0b`/`\x0c`/`\u2028`, all `canonical_splice` widening rules (2,000 seeded cases), `trim_common` (2,000 seeded cases), $O(|B|+D)$ `bucket_sort_by_fid`, `-U0` unified diff parser fixtures (CRLF, non-LF, EOF newline cases A–E, binary/quoted paths), replay filters, and benchmark helpers.
2. **Contract suite (`tests/engines/test_contract.py`):** Parametrized identically over `oracle`, `baseline`, and `delta` via `ENGINE_REGISTRY`.
3. **Edge-case matrix (`tests/edge_cases/test_edge_cases.py`):** Explicit verification of TC-01 through TC-15 (duplicate trigram `return` $\times 5 \to 4$, immediate disappearance on `compute_tax` $\to$ `calc_vat`, cross-line queries across blank lines, local and revert cancellations, empty/short files, 20+ compactions).
4. **Differential fuzzer (`tests/fuzz/`):** Seeded 3,000-operation random workloads (seed 42 in CI; 20 seeds $\times$ 10,000 operations under `@pytest.mark.slow`) mixing line edits, full updates, adds, deletes, and forced compactions, comparing every touched text and checkpoint query against both `BruteForceOracle` and a plain-string model with `audit()` after every compaction. Mutation tests confirm the fuzzer catches deliberately broken engines (dropped results, missing 2-char context, missing delete cancellation).
5. **Real-Git replay integration (`tests/integration/test_git_replay.py`):** Replays a 10-commit synthetic Git repository with merges (`--no-ff`), `git mv`, mode-only commits, CRLF, `\x0b`/`\u2028`, trailing-newline transitions, and lone-CR/size/binary evictions against all three engines in both `hunk` and `file` modes, asserting exact equivalence with `git show HEAD:<path>`.

---

## 7. Experimental Evaluation

### 7.1 Benchmark Methodology & Environment

All benchmarks ran on **Windows 11 (`AMD64`, 4 CPU cores, Python 3.12.7)** using the `trigram_delta.bench` harness with strict measurement hygiene:
- **First-parent Git replay** (`git rev-list --reverse --first-parent`, `--no-renames -U0`), pre-extracted and cached outside timed sections.
- **Separate timing and memory passes:** `tracemalloc` strictly OFF during `perf_counter_ns()` timing passes and the brute-force Oracle pass; `gc.collect()` before every engine run; `tracemalloc` + `deep_sizeof` run in a separate memory pass with `before_compact` hooks capturing peak buffer bytes.
- **Deterministic seeded queries (`seed=42`):** Rare (`df <= 3`), medium, common (top 10%), and cross-line (`\n`) queries executed every 5 file events (3 queries per checkpoint) with **SHA-256 sorted-`fid` hash verification** across all engine configurations and the Oracle.

| Repository | Language / Extensions | Base SHA (`HEAD~1000`) | Base Files | Base Chars | Replayed File Events | Modify Events | Queries / Checkpoints |
|---|---|---|---|---|---|---|---|
| `pallets/flask` | Python (`.py`) | `b68dc78d09fa` | 60 | ~0.25 M | 1,757 | 1,596 | 320 / 1,053 (`--verify`) |
| `psf/requests` | Python (`.py`) | `c619bea72259` | 106 | ~0.58 M | 927 | 730 | 220 / 555 |
| `redis/redis` | C (`.c`, `.h`) | `de4e92ac39b8` | 712 | 10,761,388 | 2,372 | 2,212 | 320 / 1,422 |

### 7.2 Full Quantitative Results

#### Table 1: `pallets/flask` (1,000 commits, `--verify` enabled, 1,053 checkpoints verified)

| Config | $\tau$ | Edit p50 (µs) | Edit p95 (µs) | Tok. Chars | Comp. | Comp. Stall (ms) | $U_F/u$ | Main (MiB) | Peak Buf (MiB) | Query p50 / p99 (µs) |
|---|---|---|---|---|---|---|---|---|---|---|
| `baseline-file` | 0.02 | 54,371.6 | 136,621.6 | 37,300,390 | 1,163 | 67,364.97 | 1.00 | 3.36 | 2.54 | 140.1 / 586.3 |
| `baseline-file` | 0.05 | 17,179.0 | 142,313.3 | 37,300,390 | 714 | 54,929.97 | 1.00 | 3.36 | 2.94 | 145.0 / 759.8 |
| `baseline-file` | 0.10 | 11,050.9 | 120,697.2 | 37,300,390 | 402 | 32,697.78 | 1.00 | 3.39 | 3.45 | 145.0 / 573.5 |
| `baseline-file` | 0.20 | 8,147.5 | 132,273.4 | 37,300,390 | 203 | 23,331.25 | 1.00 | 3.39 | 5.42 | 136.9 / 591.0 |
| `delta-hunk` | 0.02 | 433.6 | 21,226.3 | 2,904,860 | 258 | 5,843.19 | 5.55 | 6.08 | 1.82 | 179.8 / 1,114.8 |
| `delta-hunk` | 0.05 | 398.1 | 20,375.0 | 2,904,860 | 107 | 4,675.11 | 5.59 | 6.09 | 1.82 | 182.0 / 1,045.1 |
| `delta-hunk` | 0.10 | **436.6** | **8,112.7** | **2,904,860** | **53** | **3,686.72** | **5.75** | 6.11 | **1.99** | 190.7 / 1,221.1 |
| `delta-hunk` | 0.20 | 609.5 | 10,289.6 | 2,904,860 | 26 | 4,434.67 | 6.21 | 6.13 | 2.58 | 238.7 / 1,670.6 |
| `delta-file` | 0.10 | 2,480.0 | 91,338.3 | 22,290,548 | 52 | 5,325.78 | 9.03 | 6.11 | 1.94 | 244.2 / 1,606.1 |
| `oracle` | — | — | — | — | — | — | — | — | — | 712.7 / 4,038.7 |

#### Table 2: `psf/requests` (1,000 commits, 555 checkpoints verified)

| Config | $\tau$ | Edit p50 (µs) | Edit p95 (µs) | Tok. Chars | Comp. | Comp. Stall (ms) | $U_F/u$ | Main (MiB) | Peak Buf (MiB) | Query p50 / p99 (µs) |
|---|---|---|---|---|---|---|---|---|---|---|
| `baseline-file` | 0.02 | 56,020.8 | 187,757.5 | 16,824,619 | 557 | 39,314.74 | 1.00 | 3.23 | 4.88 | 55.4 / 467.1 |
| `baseline-file` | 0.05 | 27,734.5 | 123,421.7 | 16,824,619 | 382 | 20,151.64 | 1.00 | 3.23 | 6.75 | 44.6 / 339.0 |
| `baseline-file` | 0.10 | 9,009.6 | 109,027.9 | 16,824,619 | 233 | 14,226.04 | 1.00 | 3.23 | 6.75 | 41.1 / 297.5 |
| `baseline-file` | 0.20 | 6,319.1 | 107,375.0 | 16,824,619 | 124 | 9,966.45 | 1.00 | 3.25 | 9.52 | 40.5 / 310.0 |
| `delta-hunk` | 0.02 | 283.7 | 13,497.5 | 2,399,934 | 151 | 3,049.82 | 4.89 | 5.71 | 4.40 | 54.8 / 601.6 |
| `delta-hunk` | 0.05 | 419.7 | 15,558.6 | 2,399,934 | 70 | 2,554.93 | 4.93 | 5.72 | 4.22 | 60.7 / 742.9 |
| `delta-hunk` | 0.10 | **373.8** | **9,614.8** | **2,399,934** | **38** | **2,395.72** | **5.13** | 5.71 | **5.91** | 63.9 / 615.0 |
| `delta-hunk` | 0.20 | 216.3 | 3,458.7 | 2,399,934 | 19 | 1,321.24 | 5.55 | 5.62 | 6.82 | 41.5 / 474.6 |
| `delta-file` | 0.10 | 840.2 | 28,701.2 | 9,953,508 | 37 | 1,662.65 | 6.35 | 5.68 | 5.65 | 46.3 / 551.4 |
| `oracle` | — | — | — | — | — | — | — | — | — | 253.3 / 1,043.2 |

#### Table 3: `redis/redis` (1,000 commits, 1,422 checkpoints verified; $N = 1,264,196$ base postings)

| Config | $\tau$ | Edit p50 (µs) | Edit p95 (µs) | Tok. Chars | Comp. | Comp. Stall (ms) | $U_F/u$ | Main (MiB) | Peak Buf (MiB) | Query p50 / p99 (µs) |
|---|---|---|---|---|---|---|---|---|---|---|
| `baseline-file` | 0.02 | 79,417.0 | 868,887.4 | 335,062,481 | 519 | 358,295.39 | 1.00 | 27.70 | 10.87 | 678.8 / 7,803.3 |
| `baseline-file` | 0.05 | 50,699.2 | 844,098.5 | 335,062,481 | 208 | 175,791.87 | 1.00 | 27.97 | 19.04 | 708.1 / 7,688.2 |
| `baseline-file` | 0.10 | 42,458.3 | 295,556.7 | 335,062,481 | 87 | 94,490.08 | 1.00 | 27.80 | 33.16 | 648.1 / 7,834.7 |
| `baseline-file` | 0.20 | 39,037.2 | 188,801.6 | 335,062,481 | 27 | 36,227.90 | 1.00 | 28.22 | 58.74 | 648.4 / 7,453.9 |
| `delta-hunk` | 0.02 | 512.9 | 7,460.9 | 7,792,121 | 34 | 13,285.50 | 10.13 | 51.28 | 4.95 | 882.9 / 8,985.8 |
| `delta-hunk` | 0.05 | 446.0 | 6,316.2 | 7,792,121 | 12 | 6,317.43 | 11.02 | 51.58 | 7.61 | 853.6 / 8,498.6 |
| `delta-hunk` | 0.10 | **446.3** | **6,136.4** | **7,792,121** | **5** | **3,456.76** | **12.71** | 50.94 | **11.46** | 851.7 / 8,606.6 |
| `delta-hunk` | 0.20 | 495.6 | 7,129.8 | 7,792,121 | 2 | 2,603.65 | 15.42 | 49.81 | 17.79 | 941.4 / 9,704.3 |
| `delta-file` | 0.10 | 5,672.0 | 186,290.2 | 167,681,479 | 5 | 3,685.92 | 20.65 | 50.96 | 11.38 | 902.4 / 8,835.8 |
| `oracle` | — | — | — | — | — | — | — | — | — | 7,863.8 / 13,707.0 |

### 7.3 Key Empirical Findings

1. **Independence from File Length $L$ (Plot 1):** In `redis`, as file length $L$ grows past $10^5$ characters, `baseline-file` edit latency and `chars_tokenized` rise linearly ($O(L)$), reaching `42.5 ms` median and `1.21 s` p99 at $\tau = 0.10$. `delta-hunk` stays nearly flat at **446.3 µs** median (**95.1× faster**) and tokenizes **7.79 M** total chars vs. **335.06 M** (**43.0× less work**). Even in watcher mode (`delta-file`), `LineDeltaIndex` cuts median latency **7.5×** on `redis` and **10.7×** on `requests` by eliminating full-file re-tokenization and compactions.
   ![Redis Edit Cost vs File Length](figures/redis_plot1_edit_latency_vs_length.png)
   ![Flask Edit Cost vs File Length](figures/flask_plot1_edit_latency_vs_length.png)

2. **Compaction Stall & Cancellation Savings (Plot 2):** On `flask` ($\tau = 0.10$), `delta-hunk` performs `270,891` local cancellations and `35,473` cross-edit reverts, writing **5.75×** fewer entries per event ($U_F / u$) and shrinking compactions from `402` (`32.70 s`) down to `53` (`3.69 s`). On `redis`, $U_F / u$ reaches **12.71×** (`delta-hunk`) and **20.65×** (`delta-file`), reducing compactions from `87` (`94.49 s`) to **`5`** (`3.46 s`, **27.3× less stall**).
   ![Redis Compaction vs Commit](figures/redis_plot2_compaction_vs_commit.png)
   ![Requests Compaction vs Commit](figures/requests_plot2_compaction_vs_commit.png)

3. **Honest Space–Time Trade-Off (Plot 3):** Storing `main_freqs` alongside `main_fids` increases `LineDeltaIndex` main-index memory from `27.80 MiB` to `50.94 MiB` on `redis` (**1.83×**) and `3.39 MiB` to `6.11 MiB` on `flask` (**1.80×**). Conversely, storing only net deltas shrinks peak write-buffer memory from `33.16 MiB` to **`11.46 MiB`** on `redis` (**2.89× smaller** at $\tau = 0.10$; `58.74 MiB` vs. `17.79 MiB` at $\tau = 0.20$). The shared `LineStore` (`39.22 MiB` end chunks+cache on `redis` for `delta`, vs `54.21 MiB` on `baseline` when caching more invalidated texts) is reported explicitly alongside engine memory.
   ![Redis Memory Breakdown](figures/redis_plot3_memory_breakdown.png)

4. **Query Latency vs. Brute-Force Oracle (Plot 4):** Both indexed engines outperform the brute-force Oracle by **4.9×–12.1×** at median on `requests` and `redis` (`648.1 µs` / `851.7 µs` vs. `7,863.8 µs` Oracle on `redis`), with **100% identical result sets** across all 3,030 checkpoints. `baseline` exhibits slightly faster median query latency than `delta` (`648.1 µs` vs. `851.7 µs` on `redis`) because `baseline` checks `set` membership in `buf` and compacts more frequently, whereas `delta` runs `bisect_left` + signed addition over a larger uncompacted delta buffer.
   ![Redis Query Latency](figures/redis_plot4_query_latency.png)

---

## 8. Threats to Validity & Future Work

- **Python constant factors:** Integer lists (`main_freqs`) and Python `dict`s carry significant per-object overhead (`sys.getsizeof`); a C++ or Rust port with varint-encoded posting blocks would reduce main-index overhead from ~1.83× closer to ~1.2×–1.4×.
- **Commit vs. keystroke granularity:** Git commits bundle multi-line edits; keystroke-level IDE edits have even smaller $k$ and higher revert rates, making `delta-hunk`'s advantage even larger in practice.
- **Small-file crossover:** For tiny files ($L < 200$ chars), `baseline` and `delta` perform similar work because a 1-line edit spans most of the file.
- **Future extensions:** Rope/piece-table `LineStore` for strict $O(k + \log m)$ structural edits; Bentley–Saxe logarithmic tiers or background double-buffered compaction to eliminate $O(N_{\text{touched}})$ tail stalls; sparse $n$-grams for higher query selectivity; and periodic fid compaction when `next_file_id >> live_files`.

---

## 9. References

1. **[Tar85]** R. E. Tarjan, *"Amortized Computational Complexity,"* SIAM Journal on Algebraic and Discrete Methods, vol. 6, no. 2, pp. 306–318, 1985.
2. **[Cox12]** R. Cox, *"Regular Expression Matching with a Trigram Index (or How Google Code Search Worked),"* 2012.
3. **[PG-GIN]** PostgreSQL Global Development Group, *"GIN Index Implementation — Fast Update Technique,"* PostgreSQL Documentation, Chapter 67.
4. **[Lucene]** Apache Software Foundation, *"Apache Lucene Core — IndexWriter Buffering & Segment Merging."*
5. **[Zoekt]** H.-W. Nienhuys, *"Zoekt: Fast Trigram-Based Code Search."*
