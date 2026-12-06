# Offline Viva Demo (`demo/app.py`)

Obsidian Monochrome split-screen Streamlit demonstration comparing **Line-Delta (`LineDeltaIndex`)**, **Baseline (`FileDirtyBufferIndex`)**, and **Brute-Force Oracle (`BruteForceOracle`)** strictly through the shared `TrigramIndex` protocol.

## Offline Launch

```bash
pip install -e ".[demo]"
streamlit run demo/app.py
```

**100% Offline Guarantee:**
- Never fetches from GitHub at runtime.
- Automatically detects any pre-cloned repository under `benchmarks/repos/` (defaulting to `benchmarks/repos/flask` when present).
- Includes a zero-setup **Built-in Sandbox** mode if no local Git clone is available.

---

## 5-Minute Live Viva Demonstration Script

### Minute 0:00 – 1:00 | Architecture & Search Parity (**Tab 1: `Search`**)
1. Point out the sidebar (`Local Git Repo` vs `Built-in Sandbox`, $\tau$ slider, and `Build Indexes`) and the top masthead showing file count, main postings $N$, and `OFFLINE READY`.
2. Click **Identifier**, **Multi-line** (`:\n    return`), and **Short (<3)** (`if`).
3. Highlight the emerald **`EXACT PARITY VERIFIED`** banner (`DELTA == BASELINE == ORACLE`) and point out the rarest-first query pruning speedup vs. the brute-force Oracle.

### Minute 1:00 – 2:00 | Live 1-Line Edit & Buffer Pressure (**Tab 2: `Edit`**)
1. Pick a larger Python file (e.g., `src/flask/app.py` or `billing/tax.py` in Sandbox), select a 1–2 line slice `[start, end)`, modify one return value, and click **Apply Edit**.
2. Contrast **Line-Delta Work** (`chars_tokenized` $\approx O(k)$ via the 2-char boundary window) against **Baseline Work** (`chars_tokenized` $= O(L)$ full-file re-tokenization).
3. Point out the **Buffer Pressure Bars** (`|B| / threshold(N)`): Baseline surges toward compaction while Line-Delta barely moves.
4. Click **Undo Last Edit** to show `cancelled_revert > 0` and buffer shrinkage live.

### Minute 2:00 – 3:00 | Why Signed Frequencies? (**Tab 3: `Duplicate Trigram`**)
1. Click **1. Remove 1 × return**: `query('return')` still returns `MATCH` (live count drops `5 → 4 > 0`), proving why presence-only deltas fail on duplicate trigrams.
2. Click **2. Rename `compute_tax` → `calc_vat`**: `compute_tax` disappears **immediately** (`1 → 0`) even before compaction, while unchanged surrounding trigrams cancel locally (`cancelled_local > 0`).
3. Click **3. Undo Rename**: shows cross-edit revert (`cancelled_revert > 0`) and `|B|` returning cleanly.

### Minute 3:00 – 4:00 | Real Git History Replay (**Tab 4: `Replay`**)
1. Select `50` commits and click **Run Replay** (Baseline in `file` mode vs. Line-Delta in `hunk` mode).
2. Walk through the log-scale **Per-Event Latency** chart and amber/emerald compaction markers, then point to **Cumulative Characters Tokenized** proving the deterministic $O(k)$ vs. $O(L)$ separation.

### Minute 4:00 – 5:00 | Honest Space–Time Trade-Off (**Tab 5: `Memory`**)
1. Show **Engine Index + Peak Buffer** side-by-side: acknowledge openly that Line-Delta's main index is ~1.8× Baseline's due to storing `+1` frequency integer per posting, while its peak buffer `|B|` and compaction frequency are substantially smaller.
2. Point out the separate **Shared `LineStore`** panel (line chunks + text cache), identical across engines for a fair comparison.
