---
marp: true
theme: default
paginate: true
backgroundColor: "#09090B"
color: "#FAFAFA"
style: |
  section {
    font-family: "Inter", system-ui, sans-serif;
    background: #09090B;
    color: #FAFAFA;
  }
  h1, h2 { color: #38BDF8; }
  code { background: #18181B; color: #FAFAFA; padding: 2px 6px; border-radius: 4px; }
  table { font-size: 0.78em; }
  th { background: #18181B; color: #38BDF8; }
---

# Line-Level Signed Frequency-Delta Trigram Index
### Amortized $O(k + u/\tau)$ Incremental Code Search

- **Course:** 7th Semester — Design & Analysis of Algorithms (DAA)
- **Contribution:** Engineering + Formal Proofs + Controlled Real-Repo Benchmarking
- **Codebase:** `trigram_delta` (Python 3.10+ stdlib core, 471 tests passing, zero mismatches)

<!--
Speaker notes: Introduce the project goal: fast incremental trigram code search. Emphasize honest framing: we apply signed frequency deltas + a 2-char boundary window and prove & measure the exact amortized improvement over a fair file-level baseline.
-->

---

## The Problem: File-Level Dirty Buffers Waste $O(L)$ Work

Standard code-search engines (PostgreSQL GIN `fastupdate`, Lucene, Zoekt) re-index at **file granularity**:

1. **1-line edit in an $L$-char file** $\implies$ mark `fid` stale, re-tokenize **all $L$ chars** ($O(L)$).
2. **Buffer bloat:** Insert all $U_F$ distinct file trigrams into write buffer $B$.
3. **Expensive compaction:** Tombstones sit anywhere in $I$, forcing an **$O(N + |B| + D)$** full-index scan.

On `redis/redis` ($L$ up to 300 KB, $N = 1.26\text{M}$ postings), `baseline-file` tokenizes **335.1 M chars** over 1,000 commits (`42.5 ms` median edit).

<!--
Speaker notes: Explain why editing one return statement in a huge file forces file-level engines to re-tokenize the whole file and trigger frequent full-index compactions.
-->

---

## Core Idea: Signed Frequency Deltas + 2-Char Boundary Window

Instead of presence-only postings `(trigram -> fids)`, store **frequencies** `(trigram -> fid, freq)` in `I` and **signed non-zero deltas** `delta_buf[g][fid]` in `B`:

- **Live count:** $\text{main\_freq}(g, f) + \Delta(g, f) > 0$
- **Local edit (`update_lines`):**
  1. `LineStore.replace_lines` widens `[start, end)` canonically (`split_lines_lf`, never `splitlines`).
  2. Extract 2-char boundary contexts $l = P[-2:]$, $r = S[:2]$ around the splice.
  3. Compute $\text{local} = \operatorname{count}(l + X' + r) - \operatorname{count}(l + X + r)$.
  4. Drop net-zero entries (`cancelled_local`, `cancelled_revert`); never scan untouched files!

<!--
Speaker notes: Highlight why frequencies are essential: deleting 1 of 5 'return' statements must decrement 5->4 without losing the file, whereas deleting the last occurrence drops 1->0 immediately.
-->

---

## Correctness: Boundary-Window Lemma & Formal Invariants

Write file text before edit as $P + X + S$ and after edit as $P + X' + S$, with $l = P[-2:]$, $r = S[:2]$:

$$\operatorname{count}(P + X + S) - \operatorname{count}(P + X' + S) = \operatorname{count}(l + X + r) - \operatorname{count}(l + X' + r)$$

- **Proof sketch:** Trigrams wholly in $P$ or wholly in $S$ appear with identical multiplicity in both strings and cancel. Any trigram intersecting $X$ (or $X'$) uses $\le 2$ chars from $P$ and $\le 2$ chars from $S$, so it lies inside $l + X + r$. Because $|l|, |r| \le 2 < 3$, neither context adds spurious trigrams. $\blacksquare$
- **Formal Invariants (`audit()`):** **INV-01** (canonical LF chunks), **INV-02** (live count = full recount), **INV-03** (freq $> 0$), **INV-04** (zero-free `delta_buf`), **INV-05** (strictly ascending `main_fids`), **INV-06** (clean post-compact state).

<!--
Speaker notes: Walk through the 3-region partition proof in 30 seconds and mention canonical_splice guarantees INV-01 even when files lack trailing newlines or contain \x0b/\u2028.
-->

---

## Amortized Analysis (Tarjan Potential) & Honest Caveats

With bucket-sort compaction cost $T_{\text{compact}} \le c_1(N + |B|)$ (assuming $D = O(N)$), define:
$$\Phi(B) = c_1 \frac{1 + \tau}{\tau} |B| \ge 0, \qquad \Phi(B_0) = 0$$

- **Edit:** Actual $c_2 k + c_3 u$, $\Delta\Phi \le c_1 \frac{1+\tau}{\tau} u \implies$ **$\hat{T}_{\text{edit}} = O(k + u/\tau)$** (or $O(k)$ for fixed $\tau$).
- **Compaction (`|B| >= tau * N`):** $N + |B| \le \frac{1+\tau}{\tau}|B|$, and $B \to \emptyset \implies \hat{T}_{\text{compact}} \le 0$.
- **Three Honest Caveats:**
  1. Python `list` splice `chunks[s:e] = new` shifts pointers in $O(m)$ (rope/piece table is future work).
  2. Individual compacting edits still have $O(N_{\text{touched}} + |B| + D)$ worst-case pause.
  3. Watcher mode (`update_file_full`) scans $O(L)$ in `trim_common`, keeping $O(k)$ tokenization.

<!--
Speaker notes: DAA evaluators love seeing the exact Tarjan potential derivation AND explicit recognition of the Python list-shift caveat and D=O(N) assumption.
-->

---

## Linear $O(|B| + D)$ Compaction & Touched-Only Merge

- **No comparison sort (`sorted()` banned):** `bucket_sort_by_fid` groups buffer entries into `0..D-1` buckets in Pass 1 and emits sorted `(fid, delta)` lists in Pass 2 in **$O(|B| + D)$**.
- **Touched-only merge:** `LineDeltaIndex.compact()` iterates **only trigrams present in `delta_buf`** (including deletions, buffered as negated counts).
- **Atomic commit:** All merged `(nf, nq)` lists are staged before replacing `main_fids`/`main_freqs`.
- **Empirical impact on `redis` ($\tau = 0.10$):** Compactions drop from **87 (`94.49 s`)** in Baseline to **5 (`3.46 s`)** in Line-Delta (**27.3× lower stall**).

<!--
Speaker notes: Contrast Baseline's O(N) full scan over all 1.26M postings against Line-Delta's touched-only two-pointer merge.
-->

---

## Verification Pyramid: Zero Mismatches Across 471 Tests & Fuzzing

| Tier | Coverage | Result |
|---|---|---|
| **Unit (`tests/unit/`)** | `normalize`, `split_lines_lf`, `canonical_splice` (2k), `trim_common` (2k), bucket sort, `-U0` diff parser | **100% Pass** |
| **Contract (`test_contract.py`)** | Shared `TrigramIndex` semantics parametrized across `oracle`, `baseline`, `delta` | **100% Pass** |
| **Edge Matrix (`test_edge_cases.py`)** | TC-01..TC-15 (`return` $\times 5$, CRLF, `\x0b`/`\u2028`, missing EOF LF, cancellations) | **100% Pass** |
| **Differential Fuzzer (`tests/fuzz/`)** | 3,000 ops (seed 42) + 200,000 slow ops vs `BruteForceOracle` + `audit()` + mutation checks | **0 Mismatches** |
| **Git Replay (`tests/integration/`)** | First-parent replay (`--verify` on 1,000 `flask` commits + synthetic merge/rename repo) | **0 Divergences** |

<!--
Speaker notes: Emphasize Principle 1: Correct before fast. Every query hash across 3,030 checkpoints on flask/requests/redis matched the brute-force Oracle bit-for-bit.
-->

---

## Empirical Results: Edit Latency, Work ($O(k)$ vs $O(L)$) & Compactions

1,000 real first-parent commits per repository ($\tau = 0.10$, seed 42):

| Repository | Config | Edit p50 | Chars Tokenized | Compactions | Compaction Stall | $U_F / u$ |
|---|---|---|---|---|---|---|
| `flask` (`.py`) | `baseline-file` / `delta-hunk` | 11,051 / **437 µs** (**25.3×**) | 37.30M / **2.90M** (**12.8×**) | 402 / **53** | 32.70s / **3.69s** | **5.75×** |
| `requests` (`.py`) | `baseline-file` / `delta-hunk` | 9,010 / **374 µs** (**24.1×**) | 16.82M / **2.40M** (**7.0×**) | 233 / **38** | 14.23s / **2.40s** | **5.13×** |
| `redis` (`.c,.h`) | `baseline-file` / `delta-hunk` | 42,458 / **446 µs** (**95.1×**) | 335.06M / **7.79M** (**43.0×**) | 87 / **5** | 94.49s / **3.46s** | **12.71×** |

![w:520](../report/figures/redis_plot1_edit_latency_vs_length.png) ![w:460](../report/figures/redis_plot2_compaction_vs_commit.png)

<!--
Speaker notes: Point out the flat O(k) curve for Line-Delta vs linear O(L) slope for Baseline in Plot 1, and the massive reduction in compaction step jumps in Plot 2.
-->

---

## Empirical Results: Space–Time Trade-Off & Query Latency

- **Main Index Space Trade-Off:** Storing `main_freqs` adds +1 int per posting (`3.39 -> 6.11 MiB` on `flask`; `27.80 -> 50.94 MiB` on `redis`, **1.83×**).
- **Peak Buffer Savings:** Net signed deltas shrink peak buffer `|B|` by **2.89×** on `redis` (`33.16 -> 11.46 MiB` at $\tau=0.10$; `58.74 -> 17.79 MiB` at $\tau=0.20$).
- **Query Speed:** Both indexed engines match Oracle identically and beat it by **9–12×** on `redis` (`648 µs` / `852 µs` vs `7,864 µs` Oracle).

![w:480](../report/figures/redis_plot3_memory_breakdown.png) ![w:460](../report/figures/redis_plot4_query_latency.png)

<!--
Speaker notes: Be transparent about the +1 frequency int cost in Plot 3 and the slight query difference (bisect+add vs set lookup) while highlighting 100% Oracle parity and massive edit/compaction wins.
-->

---

## Live 5-Minute Demo Outline & Future Work

**5-Minute Offline Demo (`streamlit run demo/app.py`):**
1. **Search:** Exact parity (`DELTA == BASELINE == ORACLE`) on identifier, `\n` multi-line, and `<3` short queries.
2. **Edit:** 1-line edit shows $O(k)$ vs $O(L)$ tokenization, buffer pressure bars, and live **Undo** (`cancelled_revert`).
3. **Duplicate Trigram:** `return` $\times 5 \to 4$ (frequency necessity) & `compute_tax` $\to$ `calc_vat` (immediate removal).
4. **Replay:** Live Git commit stream comparing log-scale latency & compaction spikes.
5. **Memory:** Main index vs peak buffer vs shared `LineStore` transparency.

**Future Work:** Rope/piece-table line store, Bentley–Saxe compaction tiers, sparse $n$-grams, Rust/C++ varint port.

<!--
Speaker notes: Transition smoothly into the live Streamlit demo following demo/README.md.
-->
