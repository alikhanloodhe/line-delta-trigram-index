"""Pure, Streamlit-free backend logic for the live M11 demo (DESIGN.md §6 M11).

Interacts with engines strictly via ``TrigramIndex``, ``IndexConfig``, ``create_engine``,
``trigram_delta.replay``, and ``trigram_delta.bench.memory``.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from trigram_delta.bench.memory import measure_buffer_bytes, measure_engine_memory
from trigram_delta.core.config import IndexConfig
from trigram_delta.core.protocol import TrigramIndex
from trigram_delta.core.text import canonical_splice, normalize, split_lines_lf
from trigram_delta.engines import create_engine
from trigram_delta.replay import (
    CommitStart,
    EventBuilder,
    EventRecord,
    GitRepo,
    Replayer,
    ReplayFilter,
)

SANDBOX_FILES: tuple[tuple[str, str], ...] = (
    (
        "billing/tax.py",
        "".join(
            [
                "from __future__ import annotations\n\n",
                "TAX_RATE_STANDARD = 0.20\n",
                "TAX_RATE_REDUCED = 0.05\n\n",
                "def compute_tax(amount: float, reduced: bool = False) -> float:\n",
                "    if amount <= 0:\n",
                "        return 0.0\n",
                "    rate = TAX_RATE_REDUCED if reduced else TAX_RATE_STANDARD\n",
                "    return round(amount * rate, 2)\n\n",
                "def format_invoice(items: list[tuple[str, float]]) -> str:\n",
                "    lines: list[str] = []\n",
                "    total = 0.0\n",
                "    for name, price in items:\n",
                "        tax = compute_tax(price)\n",
                "        total += price + tax\n",
                '        lines.append(f"{name}: {price + tax:.2f}")\n',
                "    return '\\n'.join(lines)\n",
            ]
            + [
                f"def helper_rule_{i:02d}(x: float) -> float:\n    return x * 1.{i:02d}\n\n"
                for i in range(1, 25)
            ]
        ),
    ),
    (
        "search/query_router.py",
        (
            "from __future__ import annotations\n\n"
            "def route_query(pattern: str) -> str:\n"
            "    if len(pattern) < 3:\n"
            '        return "short_scan"\n'
            '    if "\\n" in pattern:\n'
            '        return "multiline_trigram"\n'
            '    return "rarest_first"\n'
        ),
    ),
    (
        "search/crlf_sample.py",
        "class LegacyLineEndings:\r\n    def ping(self) -> str:\r\n        return 'pong'\r\n",
    ),
    (
        "storage/empty_marker.py",
        "",
    ),
)

_WALKTHROUGH_INITIAL = (
    "def compute_tax(amount: float, tier: int) -> float:\n"
    "    if amount <= 0:\n"
    "        return 0.0\n"
    "    if tier == 1:\n"
    "        return amount * 0.05\n"
    "    if tier == 2:\n"
    "        return amount * 0.10\n"
    "    if tier == 3:\n"
    "        return amount * 0.20\n"
    "    return amount * 0.25\n"
)


@dataclass(frozen=True, slots=True)
class EditHistoryItem:
    """Undo record for one live edit in Tab 2."""

    path: str
    fid: int
    start: int
    end_after: int
    old_lines: tuple[str, ...]
    new_lines: tuple[str, ...]


@dataclass(slots=True)
class DemoSession:
    """Live synchronized state across Baseline, Line-Delta, and Oracle engines."""

    source_label: str
    repo_path: Path | None
    extensions: tuple[str, ...]
    tau: float
    base_sha: str
    remaining_commits: list[str]
    baseline: TrigramIndex
    delta: TrigramIndex
    oracle: TrigramIndex
    path_to_fid: dict[str, int]
    fid_to_path: dict[int, str]
    peak_buffer_bytes: dict[str, int] = field(
        default_factory=lambda: {"baseline": 0, "delta": 0}
    )
    edit_history: list[EditHistoryItem] = field(default_factory=list)
    replay_events_log: list[ReplayPoint] = field(default_factory=list)
    replay_commits_done: int = 0

    @property
    def main_postings(self) -> int:
        """Total main-index postings in the Line-Delta index."""
        return self.delta.main_entries


@dataclass(frozen=True, slots=True)
class SearchMetrics:
    """Per-engine timing and candidate statistics for a search query."""

    engine_name: str
    latency_ns: int
    match_count: int
    candidates_verified: int
    short_scan: bool


@dataclass(frozen=True, slots=True)
class SearchComparison:
    """Synchronized Tab 1 search output across all three engines."""

    pattern: str
    parity: bool
    matched_paths: list[str]
    matched_fids: list[int]
    delta: SearchMetrics
    baseline: SearchMetrics
    oracle: SearchMetrics


@dataclass(frozen=True, slots=True)
class EngineEditDelta:
    """Per-edit counter deltas for one engine."""

    latency_ns: int
    chars_tokenized: int
    buffer_writes: int
    cancelled_local: int
    cancelled_revert: int
    compactions_triggered: int
    buffer_entries_after: int
    threshold_after: int


@dataclass(frozen=True, slots=True)
class EditOutcome:
    """Comparison of one edit across Line-Delta, Baseline, and Oracle."""

    path: str
    pre_chars: int
    pre_lines: int
    post_chars: int
    post_lines: int
    parity: bool
    delta: EngineEditDelta
    baseline: EngineEditDelta


@dataclass(frozen=True, slots=True)
class ReplayPoint:
    """Per-event comparison point captured during Tab 4 live Git replay."""

    event_idx: int
    commit_index: int
    path: str
    event_kind: str
    baseline_ns: int
    delta_ns: int
    baseline_compacted: bool
    delta_compacted: bool
    baseline_cum_tok: int
    delta_cum_tok: int


@dataclass(frozen=True, slots=True)
class MemorySnapshot:
    """Protocol-safe component memory snapshot (Tab 5)."""

    baseline_main_bytes: int
    baseline_peak_buf_bytes: int
    delta_main_bytes: int
    delta_peak_buf_bytes: int
    store_bytes: int
    store_cache_bytes: int
    store_chunks_bytes: int


@dataclass(frozen=True, slots=True)
class WalkthroughSnapshot:
    """State snapshot for one step of the Tab 3 Duplicate-Trigram walkthrough."""

    step_index: int
    step_title: str
    text: str
    return_matches: bool
    compute_tax_matches: bool
    calc_vat_matches: bool
    parity: bool
    delta_buffer_entries: int
    delta_chars_tokenized: int
    delta_buffer_writes: int
    delta_cancelled_local: int
    delta_cancelled_revert: int
    baseline_chars_tokenized: int
    baseline_buffer_writes: int


def discover_local_repos(repos_root: Path = Path("benchmarks/repos")) -> list[Path]:
    """Return sorted local Git repository paths found under ``repos_root``. O(entries)."""
    if not repos_root.is_dir():
        return []
    found: list[Path] = []
    for child in sorted(repos_root.iterdir()):
        if child.is_dir() and (child / ".git").exists():
            found.append(child)
    return found


def parse_extensions_csv(raw: str) -> tuple[str, ...]:
    """Parse a comma-separated extension list into normalized tuple (default ``('.py',)``)."""
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return tuple(parts) if parts else (".py",)


def build_demo_session(
    *,
    use_sandbox: bool,
    repo_path: Path | None = None,
    extensions: Sequence[str] = (".py",),
    base_offset: int = 200,
    tau: float = 0.10,
) -> DemoSession:
    """Build synchronized Baseline, Line-Delta, and Oracle indexes offline.

    Cost: O(total base corpus size).
    """
    if not 0.0 < tau < 1.0:
        raise ValueError(f"tau must satisfy 0 < tau < 1, got {tau}")
    if base_offset < 0:
        raise ValueError(f"base_offset must be >= 0, got {base_offset}")

    cfg = IndexConfig(tau=tau)
    baseline = create_engine("baseline", cfg)
    delta = create_engine("delta", cfg)
    oracle = create_engine("oracle", cfg)

    peak_buf: dict[str, int] = {"baseline": 0, "delta": 0}
    _attach_peak_hook(baseline, "baseline", peak_buf)
    _attach_peak_hook(delta, "delta", peak_buf)

    if use_sandbox or repo_path is None:
        files = [(p, normalize(t)) for p, t in SANDBOX_FILES]
        source_label = "Built-in Sandbox"
        base_sha = "sandbox"
        remaining_commits: list[str] = []
        resolved_repo: Path | None = None
    else:
        resolved_repo = Path(repo_path)
        git_repo = GitRepo(resolved_repo)
        base_sha, remaining_commits = git_repo.resolve_base_and_commits(
            count=base_offset,
            end_rev="HEAD",
        )
        builder = EventBuilder(
            git_repo,
            base_sha,
            remaining_commits,
            ReplayFilter(extensions=list(extensions)),
        )
        files = builder.load_base()
        source_label = resolved_repo.name

    texts = [t for _, t in files]
    fids_b = baseline.bulk_load(texts)
    fids_d = delta.bulk_load(texts)
    fids_o = oracle.bulk_load(texts)
    if not (fids_b == fids_d == fids_o):
        raise RuntimeError("bulk_load produced inconsistent file IDs across engines")

    baseline.compact()
    delta.compact()

    path_to_fid = {p: fid for (p, _), fid in zip(files, fids_d, strict=True)}
    fid_to_path = {fid: p for p, fid in path_to_fid.items()}

    return DemoSession(
        source_label=source_label,
        repo_path=resolved_repo,
        extensions=tuple(extensions),
        tau=tau,
        base_sha=base_sha,
        remaining_commits=remaining_commits,
        baseline=baseline,
        delta=delta,
        oracle=oracle,
        path_to_fid=path_to_fid,
        fid_to_path=fid_to_path,
        peak_buffer_bytes=peak_buf,
    )


def run_search(session: DemoSession, pattern: str) -> SearchComparison:
    """Execute ``pattern`` on Line-Delta, Baseline, and Oracle, timing each individually."""
    res_d, m_d = _timed_query(session.delta, pattern)
    res_b, m_b = _timed_query(session.baseline, pattern)
    res_o, m_o = _timed_query(session.oracle, pattern)

    parity = res_d == res_b == res_o
    sorted_fids = sorted(res_o)
    matched_paths = [session.fid_to_path.get(fid, f"fid:{fid}") for fid in sorted_fids]
    return SearchComparison(
        pattern=pattern,
        parity=parity,
        matched_paths=matched_paths,
        matched_fids=sorted_fids,
        delta=m_d,
        baseline=m_b,
        oracle=m_o,
    )


def apply_edit(
    session: DemoSession,
    path: str,
    start: int,
    end: int,
    replacement_text: str,
    *,
    record_undo: bool = True,
) -> EditOutcome:
    """Apply a line-range edit to all three engines and record counter deltas."""
    fid = session.path_to_fid[path]
    old_text = session.delta.file_text(fid)
    old_chunks = split_lines_lf(old_text)
    pre_chars = len(old_text)
    pre_lines = len(old_chunks)
    new_lines = split_lines_lf(normalize(replacement_text))

    d_delta = _timed_update_lines(session.delta, fid, start, end, new_lines)
    b_delta = _timed_update_lines(session.baseline, fid, start, end, new_lines)
    session.oracle.update_lines(fid, start, end, new_lines)

    _update_peak_now(session.delta, "delta", session.peak_buffer_bytes)
    _update_peak_now(session.baseline, "baseline", session.peak_buffer_bytes)

    post_d = session.delta.file_text(fid)
    post_b = session.baseline.file_text(fid)
    post_o = session.oracle.file_text(fid)
    parity = post_d == post_b == post_o

    post_chunks = split_lines_lf(post_o)
    if record_undo:
        s2, e2, spliced = canonical_splice(old_chunks, start, end, normalize("".join(new_lines)))
        session.edit_history.append(
            EditHistoryItem(
                path=path,
                fid=fid,
                start=s2,
                end_after=s2 + len(spliced),
                old_lines=tuple(old_chunks[s2:e2]),
                new_lines=tuple(spliced),
            )
        )

    return EditOutcome(
        path=path,
        pre_chars=pre_chars,
        pre_lines=pre_lines,
        post_chars=len(post_o),
        post_lines=len(post_chunks),
        parity=parity,
        delta=d_delta,
        baseline=b_delta,
    )


def undo_last_edit(session: DemoSession) -> EditOutcome | None:
    """Revert the most recent edit in ``session.edit_history`` (demonstrates TC-07 revert)."""
    if not session.edit_history:
        return None
    item = session.edit_history.pop()
    return apply_edit(
        session,
        item.path,
        item.start,
        item.end_after,
        "".join(item.old_lines),
        record_undo=False,
    )


def run_replay_commits(session: DemoSession, n_commits: int) -> list[ReplayPoint]:
    """Replay ``n_commits`` from the loaded repo using strictly public ``Replayer`` APIs."""
    if session.repo_path is None or not session.remaining_commits:
        return []

    slice_commits = session.remaining_commits[:n_commits]
    if not slice_commits:
        return []

    git_repo = GitRepo(session.repo_path)
    builder = EventBuilder(
        git_repo,
        session.base_sha,
        slice_commits,
        ReplayFilter(extensions=list(session.extensions)),
    )
    base_files = builder.load_base()

    cfg = IndexConfig(tau=session.tau)
    r_base = create_engine("baseline", cfg)
    r_delta = create_engine("delta", cfg)
    r_oracle = create_engine("oracle", cfg)

    _attach_peak_hook(r_base, "baseline", session.peak_buffer_bytes)
    _attach_peak_hook(r_delta, "delta", session.peak_buffer_bytes)

    rep_b = Replayer(r_base, "file")
    rep_d = Replayer(r_delta, "hunk")
    rep_o = Replayer(r_oracle, "file")

    rep_b.load_base(base_files)
    rep_d.load_base(base_files)
    rep_o.load_base(base_files)
    r_base.compact()
    r_delta.compact()

    points: list[ReplayPoint] = []
    cum_b_tok = 0
    cum_d_tok = 0
    ev_counter = 0

    for ev in builder.iter_events():
        if isinstance(ev, CommitStart):
            rep_b.apply(ev)
            rep_d.apply(ev)
            rep_o.apply(ev)
            continue

        rec_b: EventRecord | None = rep_b.apply(ev)
        rec_d: EventRecord | None = rep_d.apply(ev)
        rep_o.apply(ev)
        assert rec_b is not None and rec_d is not None

        _update_peak_now(r_base, "baseline", session.peak_buffer_bytes)
        _update_peak_now(r_delta, "delta", session.peak_buffer_bytes)

        cum_b_tok += rec_b.chars_tokenized_delta
        cum_d_tok += rec_d.chars_tokenized_delta
        ev_counter += 1
        points.append(
            ReplayPoint(
                event_idx=ev_counter,
                commit_index=rec_d.commit_index,
                path=rec_d.path,
                event_kind=rec_d.event_kind,
                baseline_ns=rec_b.latency_ns,
                delta_ns=rec_d.latency_ns,
                baseline_compacted=rec_b.compactions_triggered > 0,
                delta_compacted=rec_d.compactions_triggered > 0,
                baseline_cum_tok=cum_b_tok,
                delta_cum_tok=cum_d_tok,
            )
        )

    session.replay_commits_done = len(slice_commits)
    session.replay_events_log = points
    return points


def get_memory_snapshot(session: DemoSession) -> MemorySnapshot:
    """Measure component memory for Baseline, Line-Delta, and shared LineStore."""
    b_mem = measure_engine_memory(session.baseline)
    d_mem = measure_engine_memory(session.delta)
    _update_peak_now(session.baseline, "baseline", session.peak_buffer_bytes)
    _update_peak_now(session.delta, "delta", session.peak_buffer_bytes)
    return MemorySnapshot(
        baseline_main_bytes=b_mem.main_bytes,
        baseline_peak_buf_bytes=session.peak_buffer_bytes["baseline"],
        delta_main_bytes=d_mem.main_bytes,
        delta_peak_buf_bytes=session.peak_buffer_bytes["delta"],
        store_bytes=d_mem.store_bytes,
        store_cache_bytes=d_mem.store_cache_bytes,
        store_chunks_bytes=max(0, d_mem.store_bytes - d_mem.store_cache_bytes),
    )


class DuplicateTrigramWalkthrough:
    """Interactive 3-step walkthrough for Tab 3 (Duplicate Trigram & Cancellation)."""

    def __init__(self, tau: float = 0.10) -> None:
        self.tau = tau
        self.baseline: TrigramIndex = create_engine("baseline", IndexConfig(tau=tau))
        self.delta: TrigramIndex = create_engine("delta", IndexConfig(tau=tau))
        self.oracle: TrigramIndex = create_engine("oracle", IndexConfig(tau=tau))
        self.step_index = 0
        self.step_title = "Initial State (5x return, 1x compute_tax)"
        self.reset()

    def reset(self) -> WalkthroughSnapshot:
        """Reset all three walkthrough engines to the initial 5-return file."""
        cfg = IndexConfig(tau=self.tau)
        self.baseline = create_engine("baseline", cfg)
        self.delta = create_engine("delta", cfg)
        self.oracle = create_engine("oracle", cfg)
        for eng in (self.baseline, self.delta, self.oracle):
            eng.bulk_load([_WALKTHROUGH_INITIAL])
        self.step_index = 0
        self.step_title = "Initial State (5x return, 1x compute_tax)"
        return self.snapshot(0, 0, 0, 0, 0, 0)

    def step_delete_one_return(self) -> WalkthroughSnapshot:
        """Step 1: Delete one of the 5 ``return`` lines; ``return`` must still match."""
        return self._apply_walkthrough_edit(
            1,
            "Step 1: Removed 1 of 5 'return' statements (live count 5 -> 4 > 0)",
            start=2,
            end=3,
            new_lines=["        pass\n"],
        )

    def step_replace_unique(self) -> WalkthroughSnapshot:
        """Step 2: Rename ``compute_tax`` -> ``calc_vat``; old name vanishes immediately."""
        return self._apply_walkthrough_edit(
            2,
            "Step 2: Renamed unique 'compute_tax' -> 'calc_vat' (1 -> 0 immediately)",
            start=0,
            end=1,
            new_lines=["def calc_vat(amount: float, tier: int) -> float:\n"],
        )

    def step_undo_replace(self) -> WalkthroughSnapshot:
        """Step 3: Undo Step 2 rename; demonstrates cross-edit revert cancellation."""
        return self._apply_walkthrough_edit(
            3,
            "Step 3: Undid rename (cross-edit revert shrinks |B|)",
            start=0,
            end=1,
            new_lines=["def compute_tax(amount: float, tier: int) -> float:\n"],
        )

    def _apply_walkthrough_edit(
        self,
        step_idx: int,
        title: str,
        *,
        start: int,
        end: int,
        new_lines: Sequence[str],
    ) -> WalkthroughSnapshot:
        d0 = self.delta.stats.as_dict()
        b0 = self.baseline.stats.as_dict()

        self.delta.update_lines(0, start, end, new_lines)
        self.baseline.update_lines(0, start, end, new_lines)
        self.oracle.update_lines(0, start, end, new_lines)

        d1 = self.delta.stats.as_dict()
        b1 = self.baseline.stats.as_dict()
        self.step_index = step_idx
        self.step_title = title
        return self.snapshot(
            d_tok=d1["chars_tokenized"] - d0["chars_tokenized"],
            d_bw=d1["buffer_writes"] - d0["buffer_writes"],
            d_loc=d1["cancelled_local"] - d0["cancelled_local"],
            d_rev=d1["cancelled_revert"] - d0["cancelled_revert"],
            b_tok=b1["chars_tokenized"] - b0["chars_tokenized"],
            b_bw=b1["buffer_writes"] - b0["buffer_writes"],
        )

    def snapshot(
        self,
        d_tok: int,
        d_bw: int,
        d_loc: int,
        d_rev: int,
        b_tok: int,
        b_bw: int,
    ) -> WalkthroughSnapshot:
        """Return the current walkthrough state and Oracle parity check."""
        ret_d, ret_b, ret_o = (
            self.delta.query("return"),
            self.baseline.query("return"),
            self.oracle.query("return"),
        )
        tax_d, tax_b, tax_o = (
            self.delta.query("compute_tax"),
            self.baseline.query("compute_tax"),
            self.oracle.query("compute_tax"),
        )
        vat_d, vat_b, vat_o = (
            self.delta.query("calc_vat"),
            self.baseline.query("calc_vat"),
            self.oracle.query("calc_vat"),
        )
        parity = (
            (ret_d == ret_b == ret_o)
            and (tax_d == tax_b == tax_o)
            and (vat_d == vat_b == vat_o)
        )
        return WalkthroughSnapshot(
            step_index=self.step_index,
            step_title=self.step_title,
            text=self.delta.file_text(0),
            return_matches=bool(ret_o),
            compute_tax_matches=bool(tax_o),
            calc_vat_matches=bool(vat_o),
            parity=parity,
            delta_buffer_entries=self.delta.buffer_entries,
            delta_chars_tokenized=d_tok,
            delta_buffer_writes=d_bw,
            delta_cancelled_local=d_loc,
            delta_cancelled_revert=d_rev,
            baseline_chars_tokenized=b_tok,
            baseline_buffer_writes=b_bw,
        )


# --------------------------------------------------------------------------- internal helpers


def _attach_peak_hook(
    engine: TrigramIndex, key: str, peak_map: dict[str, int]
) -> None:
    def _hook(eng: TrigramIndex) -> None:
        _update_peak_now(eng, key, peak_map)

    engine.before_compact = _hook


def _update_peak_now(engine: TrigramIndex, key: str, peak_map: dict[str, int]) -> None:
    cur = measure_buffer_bytes(engine)
    if cur > peak_map[key]:
        peak_map[key] = cur


def _timed_query(engine: TrigramIndex, pattern: str) -> tuple[set[int], SearchMetrics]:
    before = engine.stats.as_dict()
    t0 = time.perf_counter_ns()
    res = engine.query(pattern)
    lat_ns = time.perf_counter_ns() - t0
    after = engine.stats.as_dict()
    return res, SearchMetrics(
        engine_name=engine.name,
        latency_ns=lat_ns,
        match_count=len(res),
        candidates_verified=after["candidates_verified"] - before["candidates_verified"],
        short_scan=(after["short_query_scans"] - before["short_query_scans"]) > 0,
    )


def _timed_update_lines(
    engine: TrigramIndex,
    fid: int,
    start: int,
    end: int,
    new_lines: Sequence[str],
) -> EngineEditDelta:
    before = engine.stats.as_dict()
    t0 = time.perf_counter_ns()
    engine.update_lines(fid, start, end, new_lines)
    lat_ns = time.perf_counter_ns() - t0
    after = engine.stats.as_dict()
    return EngineEditDelta(
        latency_ns=lat_ns,
        chars_tokenized=after["chars_tokenized"] - before["chars_tokenized"],
        buffer_writes=after["buffer_writes"] - before["buffer_writes"],
        cancelled_local=after["cancelled_local"] - before["cancelled_local"],
        cancelled_revert=after["cancelled_revert"] - before["cancelled_revert"],
        compactions_triggered=after["compactions"] - before["compactions"],
        buffer_entries_after=engine.buffer_entries,
        threshold_after=engine.config.compaction_threshold(engine.main_entries),
    )
