"""M10: timing pass, Oracle pass, memory pass, consistency verification, and CSV/JSON output."""

from __future__ import annotations

import contextlib
import csv
import datetime as dt
import gc
import hashlib
import json
import logging
import os
import platform
import random
import subprocess
import time
import tracemalloc
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import trigram_delta
from trigram_delta.bench.memory import (
    measure_buffer_bytes,
    measure_engine_memory,
    trace_peak_memory,
)
from trigram_delta.bench.metrics import RunSummary, summarize_latencies
from trigram_delta.bench.workload import QueryClass, SampledQuery, sample_queries, save_queries
from trigram_delta.core.config import IndexConfig
from trigram_delta.core.protocol import TrigramIndex
from trigram_delta.engines import create_engine
from trigram_delta.replay import (
    CommitStart,
    EventBuilder,
    EventRecord,
    FileAdded,
    FileDeleted,
    FileModified,
    GitRepo,
    Replayer,
    ReplayEvent,
    ReplayFilter,
    ReplayMode,
)

__all__ = [
    "ABLATION_ENGINE_CONFIG",
    "DEFAULT_ENGINE_CONFIGS",
    "BenchmarkConfig",
    "BenchmarkConsistencyError",
    "BenchmarkError",
    "EngineConfigSpec",
    "MemoryRecord",
    "QueryRecord",
    "RepoSpec",
    "ensure_repo_clone",
    "hash_result_set",
    "load_benchmark_config",
    "resolve_results_dir",
    "run_repo_benchmark",
]

_logger = logging.getLogger(__name__)


class BenchmarkError(RuntimeError):
    """Raised when benchmark configuration, cloning, or execution fails."""


class BenchmarkConsistencyError(BenchmarkError):
    """Raised when any engine configuration disagrees with another or the Oracle on any query."""


@dataclass(frozen=True, slots=True)
class EngineConfigSpec:
    """Named engine + replay-mode pair evaluated in the benchmark."""

    config_id: str
    engine_name: str
    mode: ReplayMode


DEFAULT_ENGINE_CONFIGS: tuple[EngineConfigSpec, ...] = (
    EngineConfigSpec(config_id="baseline-file", engine_name="baseline", mode="file"),
    EngineConfigSpec(config_id="delta-hunk", engine_name="delta", mode="hunk"),
    EngineConfigSpec(config_id="delta-file", engine_name="delta", mode="file"),
)

ABLATION_ENGINE_CONFIG = EngineConfigSpec(
    config_id="baseline-hunk",
    engine_name="baseline",
    mode="hunk",
)


@dataclass(frozen=True, slots=True)
class RepoSpec:
    """One target repository entry from ``benchmarks/repos.json``."""

    name: str
    url: str
    extensions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Top-level benchmark suite configuration loaded from ``benchmarks/repos.json``."""

    commits: int
    taus: tuple[float, ...]
    seed: int
    repos: tuple[RepoSpec, ...]


@dataclass(frozen=True, slots=True)
class QueryRecord:
    """Telemetry recorded for a single query checkpoint execution."""

    config_id: str
    engine: str
    tau: float
    mode: ReplayMode
    checkpoint_event_idx: int
    commit_index: int
    query_id: int
    query_class: QueryClass
    latency_ns: int
    result_count: int
    result_hash: str


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    """Memory breakdown and tracemalloc peak recorded in the isolated memory pass."""

    config_id: str
    engine: str
    tau: float
    mode: ReplayMode
    base_main_bytes: int
    base_store_bytes: int
    base_store_cache_bytes: int
    end_main_bytes: int
    end_buffer_bytes: int
    end_store_bytes: int
    end_store_cache_bytes: int
    peak_buffer_bytes: int
    peak_buffer_entries: int
    tracemalloc_current_bytes: int
    tracemalloc_peak_bytes: int


@dataclass(frozen=True, slots=True)
class _TimedRunStats:
    """Internal post-replay delta counters for one ``(config, tau)`` timing run."""

    chars_tokenized_total: int
    compactions: int
    compaction_ns_total: int
    compaction_ns_max: int
    buffer_writes_total: int
    peak_buffer_entries: int
    cancelled_local: int
    cancelled_revert: int


def hash_result_set(fids: Iterable[int]) -> str:
    """Compute a deterministic SHA-256 hex digest of a sorted set of file IDs. O(F log F)."""
    payload = ",".join(str(fid) for fid in sorted(fids)).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def load_benchmark_config(path: Path) -> BenchmarkConfig:
    """Load and validate a benchmark configuration JSON file (e.g. ``benchmarks/repos.json``)."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise BenchmarkError(f"failed to read benchmark config {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise BenchmarkError(f"invalid JSON in benchmark config {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise BenchmarkError(f"benchmark config {path} must be a JSON object")

    commits = raw.get("commits")
    if isinstance(commits, bool) or not isinstance(commits, int) or commits < 0:
        raise BenchmarkError(f"invalid 'commits' in {path}: {commits!r}")

    seed = raw.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise BenchmarkError(f"invalid 'seed' in {path}: {seed!r}")

    taus_raw = raw.get("taus")
    if not isinstance(taus_raw, list) or not taus_raw:
        raise BenchmarkError(f"invalid 'taus' in {path}: must be a non-empty list")
    taus: list[float] = []
    for t in taus_raw:
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0 < float(t) < 1:
            raise BenchmarkError(f"invalid tau {t!r} in {path}: must satisfy 0 < tau < 1")
        taus.append(float(t))

    repos_raw = raw.get("repos")
    if not isinstance(repos_raw, list) or not repos_raw:
        raise BenchmarkError(f"invalid 'repos' in {path}: must be a non-empty list")
    repos: list[RepoSpec] = []
    for entry in repos_raw:
        if not isinstance(entry, dict):
            raise BenchmarkError(f"invalid repo entry in {path}: {entry!r}")
        name = entry.get("name")
        url = entry.get("url")
        exts = entry.get("extensions")
        if not isinstance(name, str) or not name:
            raise BenchmarkError(f"invalid repo 'name' in {path}: {name!r}")
        if not isinstance(url, str) or not url:
            raise BenchmarkError(f"invalid repo 'url' in {path}: {url!r}")
        if not isinstance(exts, list) or not all(isinstance(e, str) and e for e in exts):
            raise BenchmarkError(f"invalid repo 'extensions' for {name!r} in {path}")
        repos.append(RepoSpec(name=name, url=url, extensions=tuple(exts)))

    return BenchmarkConfig(
        commits=commits,
        taus=tuple(taus),
        seed=seed,
        repos=tuple(repos),
    )


def ensure_repo_clone(spec: RepoSpec, repos_dir: Path) -> Path:
    """Return local clone path for ``spec``, cloning only if ``repos_dir / spec.name`` is absent."""
    dest = repos_dir / spec.name
    if dest.exists():
        probe = subprocess.run(
            ["git", "-C", str(dest), "rev-parse", "--git-dir"],
            capture_output=True,
            check=False,
        )
        if probe.returncode != 0:
            err = probe.stderr.decode("utf-8", errors="replace").strip()
            raise BenchmarkError(f"existing path {dest} is not a valid git repository: {err}")
        _logger.info("Using existing local clone: %s", dest)
        return dest

    repos_dir.mkdir(parents=True, exist_ok=True)
    _logger.info("Cloning %s into %s", spec.url, dest)
    proc = subprocess.run(
        ["git", "clone", "--single-branch", spec.url, str(dest)],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise BenchmarkError(f"git clone failed for {spec.url}: {err}")
    return dest


def resolve_results_dir(path: Path) -> Path:
    """Resolve a results directory or ``latest`` symlink / Windows ``latest.txt`` pointer."""
    if path.is_dir():
        return path.resolve()
    txt_pointer = path.with_name(f"{path.name}.txt")
    if txt_pointer.is_file():
        target = txt_pointer.read_text(encoding="utf-8").strip()
        if target:
            candidate = Path(target)
            if not candidate.is_absolute():
                candidate = path.parent / candidate
            if candidate.is_dir():
                return candidate.resolve()
    raise FileNotFoundError(f"benchmark results directory not found: {path}")


def run_repo_benchmark(
    repo_spec: RepoSpec,
    repo_path: Path,
    cache_dir: Path,
    out_root: Path,
    *,
    commits: int = 1000,
    taus: Sequence[float] = (0.02, 0.05, 0.10, 0.20),
    seed: int = 42,
    configs: Sequence[EngineConfigSpec] = DEFAULT_ENGINE_CONFIGS,
    verify: bool = False,
    verify_every: int = 50,
    n_queries_per_class: int = 100,
    n_multiline_queries: int = 20,
    query_every_events: int = 5,
    queries_per_checkpoint: int = 3,
    out_dir: Path | None = None,
    engine_factory: Callable[[str, IndexConfig | None], TrigramIndex] = create_engine,
) -> Path:
    """Execute the full benchmark protocol on one repository and write CSV/JSON artifacts.

    Runs four strictly separated phases (DESIGN.md §6 M10, §11.5):
    1. Untimed preparation: extract base snapshot, materialize events, sample queries.
    2. Timing pass (``tracemalloc`` OFF): replay events and run query checkpoints.
    3. Oracle query pass (``tracemalloc`` OFF): time brute-force queries and verify hashes.
    4. Memory pass (``tracemalloc`` ON): measure base/end/peak component bytes and heap peak.

    Raises:
        BenchmarkConsistencyError: if any engine disagrees with another or the Oracle on any query.
        BenchmarkError: on invalid parameters or Git/repository failures.
    """
    if commits < 0:
        raise BenchmarkError(f"commits must be >= 0, got {commits}")
    if not taus:
        raise BenchmarkError("taus must not be empty")
    if query_every_events < 1 or queries_per_checkpoint < 1:
        raise BenchmarkError("query_every_events and queries_per_checkpoint must be >= 1")
    if verify_every < 1:
        raise BenchmarkError(f"verify_every must be >= 1, got {verify_every}")
    if tracemalloc.is_tracing():
        raise RuntimeError("tracemalloc must be off before starting run_repo_benchmark()")

    run_dir = out_dir if out_dir is not None else _allocate_run_dir(out_root, repo_spec.name)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)

    # 1. Untimed preparation (outside timing & tracemalloc)
    git_repo = GitRepo(repo_path, cache_dir=cache_dir / repo_spec.name)
    base_sha, commit_shas = git_repo.resolve_base_and_commits(count=commits, end_rev="HEAD")
    head_sha = commit_shas[-1] if commit_shas else base_sha
    builder = EventBuilder(
        git_repo,
        base_sha,
        commit_shas,
        ReplayFilter(extensions=repo_spec.extensions),
    )
    base_files = builder.load_base()
    events = list(builder.iter_events())

    rng = random.Random(seed)
    queries = sample_queries(
        [text for _, text in base_files],
        rng,
        n_per_class=n_queries_per_class,
        n_multiline=n_multiline_queries,
    )
    save_queries(queries, run_dir / "queries.json")

    all_events: list[tuple[str, EventRecord]] = []
    all_queries: list[QueryRecord] = []
    run_records_by_key: dict[tuple[str, float], list[EventRecord]] = {}
    run_queries_by_key: dict[tuple[str, float], list[QueryRecord]] = {}
    run_stats_by_key: dict[tuple[str, float], _TimedRunStats] = {}
    reference_hashes: dict[tuple[int, int], str] = {}

    # 2. Timing pass (tracemalloc OFF)
    for spec in configs:
        for tau in taus:
            gc.collect()
            engine = engine_factory(spec.engine_name, IndexConfig(tau=tau))
            records, q_records, timed_stats = _run_timed_single(
                engine=engine,
                config_id=spec.config_id,
                mode=spec.mode,
                tau=tau,
                base_files=base_files,
                events=events,
                queries=queries,
                query_every_events=query_every_events,
                queries_per_checkpoint=queries_per_checkpoint,
                reference_hashes=reference_hashes,
                verify=verify,
                verify_every=verify_every,
            )
            key = (spec.config_id, float(tau))
            run_records_by_key[key] = records
            run_queries_by_key[key] = q_records
            run_stats_by_key[key] = timed_stats
            all_events.extend((spec.config_id, r) for r in records)
            all_queries.extend(q_records)

    # 3. Oracle query pass (tracemalloc OFF)
    gc.collect()
    oracle = engine_factory("oracle", None)
    _, oracle_queries, _ = _run_timed_single(
        engine=oracle,
        config_id="oracle",
        mode="file",
        tau=0.0,
        base_files=base_files,
        events=events,
        queries=queries,
        query_every_events=query_every_events,
        queries_per_checkpoint=queries_per_checkpoint,
        reference_hashes=reference_hashes,
        verify=verify,
        verify_every=verify_every,
    )
    all_queries.extend(oracle_queries)

    # 4. Separate memory pass (tracemalloc ON per run)
    memory_records: list[MemoryRecord] = []
    memory_by_key: dict[tuple[str, float], MemoryRecord] = {}
    for spec in configs:
        for tau in taus:
            mem_rec = _run_memory_single(
                spec=spec,
                tau=float(tau),
                base_files=base_files,
                events=events,
                engine_factory=engine_factory,
            )
            memory_records.append(mem_rec)
            memory_by_key[(spec.config_id, float(tau))] = mem_rec

    # 5. Summary aggregation & artifact output
    summaries = _build_summaries(
        repo_name=repo_spec.name,
        configs=configs,
        taus=taus,
        records_by_key=run_records_by_key,
        queries_by_key=run_queries_by_key,
        stats_by_key=run_stats_by_key,
        memory_by_key=memory_by_key,
    )

    _write_events_csv(run_dir / "events.csv", all_events)
    _write_queries_csv(run_dir / "queries.csv", all_queries)
    _write_memory_csv(run_dir / "memory.csv", memory_records)
    _write_summary_csv(run_dir / "summary.csv", summaries)

    meta = {
        "base_files_count": len(base_files),
        "base_sha": base_sha,
        "commits_replayed": len(commit_shas),
        "commits_requested": commits,
        "configs": [asdict(c) for c in configs],
        "consistency_checkpoints": len(reference_hashes),
        "consistency_verified": True,
        "cpu_count": os.cpu_count(),
        "events_count": sum(1 for ev in events if not isinstance(ev, CommitStart)),
        "extensions": list(repo_spec.extensions),
        "filter_stats": builder.filter_stats.as_dict(),
        "head_sha": head_sha,
        "machine": platform.machine(),
        "package_version": trigram_delta.__version__,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "queries_per_checkpoint": queries_per_checkpoint,
        "queries_sampled": len(queries),
        "query_every_events": query_every_events,
        "repo": repo_spec.name,
        "repo_url": repo_spec.url,
        "seed": seed,
        "taus": [float(t) for t in taus],
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    (run_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if out_dir is None:
        _update_latest_pointer(out_root, run_dir)

    return run_dir


# --------------------------------------------------------------------------- internal passes


def _run_timed_single(
    *,
    engine: TrigramIndex,
    config_id: str,
    mode: ReplayMode,
    tau: float,
    base_files: Sequence[tuple[str, str]],
    events: Sequence[ReplayEvent],
    queries: Sequence[SampledQuery],
    query_every_events: int,
    queries_per_checkpoint: int,
    reference_hashes: dict[tuple[int, int], str],
    verify: bool,
    verify_every: int,
) -> tuple[list[EventRecord], list[QueryRecord], _TimedRunStats]:
    """Execute one timed replay + query checkpoint pass with ``tracemalloc`` off."""
    replayer = Replayer(engine, mode)
    replayer.load_base(base_files)
    engine.compact()

    base_stats = engine.stats.as_dict()
    shadow: dict[str, str] | None = dict(base_files) if verify else None

    event_records: list[EventRecord] = []
    query_records: list[QueryRecord] = []
    file_event_count = 0
    commits_seen = 0
    commit_index = -1
    q_cursor = 0

    for ev in events:
        if isinstance(ev, CommitStart):
            if shadow is not None and commits_seen > 0 and commits_seen % verify_every == 0:
                replayer.verify_against(shadow.__getitem__)
            replayer.apply(ev)
            commit_index = ev.index
            commits_seen += 1
            continue

        rec = replayer.apply(ev)
        assert rec is not None
        event_records.append(rec)

        if shadow is not None:
            if isinstance(ev, FileAdded):
                shadow[ev.path] = ev.text
            elif isinstance(ev, FileDeleted):
                del shadow[ev.path]
            elif isinstance(ev, FileModified):
                shadow[ev.path] = ev.new_text

        file_event_count += 1
        if queries and file_event_count % query_every_events == 0:
            for _ in range(queries_per_checkpoint):
                q = queries[q_cursor]
                q_cursor = (q_cursor + 1) % len(queries)

                t0 = time.perf_counter_ns()
                res = engine.query(q.pattern)
                q_ns = time.perf_counter_ns() - t0

                r_hash = hash_result_set(res)
                key = (file_event_count, q.query_id)
                expected_hash = reference_hashes.get(key)
                if expected_hash is None:
                    reference_hashes[key] = r_hash
                elif expected_hash != r_hash:
                    raise BenchmarkConsistencyError(
                        f"query result mismatch at event={file_event_count} "
                        f"commit={commit_index} query_id={q.query_id} ({q.query_class}) "
                        f"for {config_id} (tau={tau}): expected {expected_hash[:16]}, "
                        f"got {r_hash[:16]}"
                    )

                query_records.append(
                    QueryRecord(
                        config_id=config_id,
                        engine=engine.name,
                        tau=tau,
                        mode=mode,
                        checkpoint_event_idx=file_event_count,
                        commit_index=commit_index,
                        query_id=q.query_id,
                        query_class=q.query_class,
                        latency_ns=q_ns,
                        result_count=len(res),
                        result_hash=r_hash,
                    )
                )

    if shadow is not None:
        replayer.verify_against(shadow.__getitem__)
        engine.audit()

    end_stats = engine.stats.as_dict()
    timed_stats = _TimedRunStats(
        chars_tokenized_total=end_stats["chars_tokenized"] - base_stats["chars_tokenized"],
        compactions=end_stats["compactions"] - base_stats["compactions"],
        compaction_ns_total=end_stats["compaction_ns_total"] - base_stats["compaction_ns_total"],
        compaction_ns_max=max((r.compaction_ns for r in event_records), default=0),
        buffer_writes_total=end_stats["buffer_writes"] - base_stats["buffer_writes"],
        peak_buffer_entries=end_stats["peak_buffer_entries"],
        cancelled_local=end_stats["cancelled_local"] - base_stats["cancelled_local"],
        cancelled_revert=end_stats["cancelled_revert"] - base_stats["cancelled_revert"],
    )
    return event_records, query_records, timed_stats


def _run_memory_single(
    *,
    spec: EngineConfigSpec,
    tau: float,
    base_files: Sequence[tuple[str, str]],
    events: Sequence[ReplayEvent],
    engine_factory: Callable[[str, IndexConfig | None], TrigramIndex],
) -> MemoryRecord:
    """Execute one isolated memory pass under ``tracemalloc``."""

    def _measure() -> tuple[
        int,
        int,
        int,
        int,
        int,
        int,
        int,
        int,
        int,
    ]:
        engine = engine_factory(spec.engine_name, IndexConfig(tau=tau))
        replayer = Replayer(engine, spec.mode)
        replayer.load_base(base_files)
        engine.compact()

        base_mem = measure_engine_memory(engine)
        peak_buf_bytes = 0
        peak_buf_entries = 0

        def _on_before_compact(eng: TrigramIndex) -> None:
            nonlocal peak_buf_bytes, peak_buf_entries
            buf_bytes = measure_buffer_bytes(eng)
            if buf_bytes > peak_buf_bytes:
                peak_buf_bytes = buf_bytes
            if eng.buffer_entries > peak_buf_entries:
                peak_buf_entries = eng.buffer_entries

        engine.before_compact = _on_before_compact
        for ev in events:
            replayer.apply(ev)

        end_mem = measure_engine_memory(engine)
        if end_mem.buffer_bytes > peak_buf_bytes:
            peak_buf_bytes = end_mem.buffer_bytes
        if engine.buffer_entries > peak_buf_entries:
            peak_buf_entries = engine.buffer_entries

        return (
            base_mem.main_bytes,
            base_mem.store_bytes,
            base_mem.store_cache_bytes,
            end_mem.main_bytes,
            end_mem.buffer_bytes,
            end_mem.store_bytes,
            end_mem.store_cache_bytes,
            peak_buf_bytes,
            peak_buf_entries,
        )

    measured, peak = trace_peak_memory(_measure)
    (
        base_main,
        base_store,
        base_cache,
        end_main,
        end_buf,
        end_store,
        end_cache,
        peak_buf_bytes,
        peak_buf_entries,
    ) = measured

    return MemoryRecord(
        config_id=spec.config_id,
        engine=spec.engine_name,
        tau=tau,
        mode=spec.mode,
        base_main_bytes=base_main,
        base_store_bytes=base_store,
        base_store_cache_bytes=base_cache,
        end_main_bytes=end_main,
        end_buffer_bytes=end_buf,
        end_store_bytes=end_store,
        end_store_cache_bytes=end_cache,
        peak_buffer_bytes=peak_buf_bytes,
        peak_buffer_entries=peak_buf_entries,
        tracemalloc_current_bytes=peak.current_bytes,
        tracemalloc_peak_bytes=peak.peak_bytes,
    )


def _build_summaries(
    *,
    repo_name: str,
    configs: Sequence[EngineConfigSpec],
    taus: Sequence[float],
    records_by_key: dict[tuple[str, float], list[EventRecord]],
    queries_by_key: dict[tuple[str, float], list[QueryRecord]],
    stats_by_key: dict[tuple[str, float], _TimedRunStats],
    memory_by_key: dict[tuple[str, float], MemoryRecord],
) -> list[RunSummary]:
    """Combine event, query, stats, and memory measurements into ``RunSummary`` rows."""
    baseline_bw_by_tau: dict[float, int] = {}
    for spec in configs:
        if spec.config_id == "baseline-file":
            for tau in taus:
                t = float(tau)
                baseline_bw_by_tau[t] = stats_by_key[(spec.config_id, t)].buffer_writes_total

    summaries: list[RunSummary] = []
    for spec in configs:
        for tau in taus:
            t = float(tau)
            key = (spec.config_id, t)
            ev_recs = records_by_key[key]
            q_recs = queries_by_key[key]
            st = stats_by_key[key]
            mem = memory_by_key[key]

            mod_latencies = [r.latency_ns for r in ev_recs if r.event_kind == "modify"]
            edit_lat_input = mod_latencies if mod_latencies else [r.latency_ns for r in ev_recs]
            edit_summary = summarize_latencies(edit_lat_input)
            query_summary = summarize_latencies([q.latency_ns for q in q_recs])

            events_total = len(ev_recs)
            chars_tok_mean = (
                st.chars_tokenized_total / events_total if events_total > 0 else 0.0
            )
            buf_growth_mean = (
                st.buffer_writes_total / events_total if events_total > 0 else 0.0
            )

            if spec.engine_name == "baseline":
                uf_over_u = 1.0 if st.buffer_writes_total > 0 else 0.0
            elif t in baseline_bw_by_tau and st.buffer_writes_total > 0:
                uf_over_u = baseline_bw_by_tau[t] / st.buffer_writes_total
            else:
                uf_over_u = 0.0

            summaries.append(
                RunSummary(
                    repo=repo_name,
                    config_id=spec.config_id,
                    engine=spec.engine_name,
                    mode=spec.mode,
                    tau=t,
                    events_total=events_total,
                    modify_events=len(mod_latencies),
                    edit_latency_p50_ns=edit_summary.p50_ns,
                    edit_latency_p95_ns=edit_summary.p95_ns,
                    edit_latency_p99_ns=edit_summary.p99_ns,
                    edit_latency_mean_ns=edit_summary.mean_ns,
                    chars_tokenized_total=st.chars_tokenized_total,
                    chars_tokenized_mean=chars_tok_mean,
                    compactions=st.compactions,
                    compaction_ns_total=st.compaction_ns_total,
                    compaction_ns_max=st.compaction_ns_max,
                    buffer_writes_total=st.buffer_writes_total,
                    buffer_growth_mean=buf_growth_mean,
                    peak_buffer_entries=st.peak_buffer_entries,
                    cancelled_local=st.cancelled_local,
                    cancelled_revert=st.cancelled_revert,
                    empirical_uf_over_u=uf_over_u,
                    base_main_bytes=mem.base_main_bytes,
                    end_main_bytes=mem.end_main_bytes,
                    peak_buffer_bytes=mem.peak_buffer_bytes,
                    end_store_bytes=mem.end_store_bytes,
                    end_store_cache_bytes=mem.end_store_cache_bytes,
                    tracemalloc_peak_bytes=mem.tracemalloc_peak_bytes,
                    queries_total=query_summary.count,
                    query_latency_p50_ns=query_summary.p50_ns,
                    query_latency_p95_ns=query_summary.p95_ns,
                    query_latency_p99_ns=query_summary.p99_ns,
                )
            )
    return summaries


# --------------------------------------------------------------------------- CSV & pointer I/O


def _write_events_csv(path: Path, rows: Sequence[tuple[str, EventRecord]]) -> None:
    fieldnames = ["config_id", *(f.name for f in fields(EventRecord))]
    _write_csv_dicts(
        path,
        fieldnames,
        ({**asdict(rec), "config_id": config_id} for config_id, rec in rows),
    )


def _write_queries_csv(path: Path, rows: Sequence[QueryRecord]) -> None:
    fieldnames = [f.name for f in fields(QueryRecord)]
    _write_csv_dicts(path, fieldnames, (asdict(row) for row in rows))


def _write_memory_csv(path: Path, rows: Sequence[MemoryRecord]) -> None:
    fieldnames = [f.name for f in fields(MemoryRecord)]
    _write_csv_dicts(path, fieldnames, (asdict(row) for row in rows))


def _write_summary_csv(path: Path, rows: Sequence[RunSummary]) -> None:
    fieldnames = [f.name for f in fields(RunSummary)]
    _write_csv_dicts(path, fieldnames, (asdict(row) for row in rows))


def _write_csv_dicts(
    path: Path,
    fieldnames: Sequence[str],
    rows: Iterable[dict[str, object]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _allocate_run_dir(out_root: Path, repo_name: str) -> Path:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    base = out_root / f"{stamp}_{repo_name}"
    if not base.exists():
        return base
    suffix = 1
    while True:
        candidate = out_root / f"{stamp}_{repo_name}_{suffix:02d}"
        if not candidate.exists():
            return candidate
        suffix += 1


def _update_latest_pointer(out_root: Path, run_dir: Path) -> None:
    latest_link = out_root / "latest"
    latest_txt = out_root / "latest.txt"
    tmp_link = out_root / f".latest.tmp.{os.getpid()}"
    try:
        if tmp_link.is_symlink() or tmp_link.exists():
            tmp_link.unlink()
        tmp_link.symlink_to(run_dir.name, target_is_directory=True)
        if latest_link.is_symlink():
            latest_link.unlink()
        os.replace(tmp_link, latest_link)
        if latest_txt.exists():
            latest_txt.unlink()
    except OSError:
        with contextlib.suppress(OSError):
            if tmp_link.is_symlink() or tmp_link.exists():
                tmp_link.unlink()
        latest_txt.write_text(run_dir.name + "\n", encoding="utf-8")
