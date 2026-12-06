"""M10: nearest-rank percentiles, summary aggregation, and table formatting."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "LatencySummary",
    "RunSummary",
    "format_summary_table",
    "percentile",
    "summarize_latencies",
]


@dataclass(frozen=True, slots=True)
class LatencySummary:
    """Descriptive latency statistics in nanoseconds."""

    count: int
    mean_ns: float
    p50_ns: float
    p95_ns: float
    p99_ns: float
    max_ns: int
    total_ns: int


@dataclass(frozen=True, slots=True)
class RunSummary:
    """Aggregated M-01..M-05 metrics for one ``(repo, config_id, tau)`` benchmark run.

    ``empirical_uf_over_u`` is ``baseline_buffer_writes / delta_buffer_writes`` at matching
    ``tau`` when a baseline-file run is available (and ``1.0`` for baseline configs, ``0.0`` if
    undefined).
    """

    repo: str
    config_id: str
    engine: str
    mode: str
    tau: float
    events_total: int
    modify_events: int
    edit_latency_p50_ns: float
    edit_latency_p95_ns: float
    edit_latency_p99_ns: float
    edit_latency_mean_ns: float
    chars_tokenized_total: int
    chars_tokenized_mean: float
    compactions: int
    compaction_ns_total: int
    compaction_ns_max: int
    buffer_writes_total: int
    buffer_growth_mean: float
    peak_buffer_entries: int
    cancelled_local: int
    cancelled_revert: int
    empirical_uf_over_u: float
    base_main_bytes: int
    end_main_bytes: int
    peak_buffer_bytes: int
    end_store_bytes: int
    end_store_cache_bytes: int
    tracemalloc_peak_bytes: int
    queries_total: int
    query_latency_p50_ns: float
    query_latency_p95_ns: float
    query_latency_p99_ns: float


def percentile(values: Sequence[int | float], p: float) -> float:
    """Compute the nearest-rank ``p``-th percentile of ``values`` (``0 <= p <= 100``).

    Returns ``0.0`` when ``values`` is empty. Cost: O(n log n).
    """
    if not 0.0 <= p <= 100.0:
        raise ValueError(f"percentile p must satisfy 0 <= p <= 100, got {p}")
    if not values:
        return 0.0
    ordered = sorted(values)
    if p == 0.0:
        return float(ordered[0])
    rank = math.ceil((p / 100.0) * len(ordered))
    idx = max(0, min(len(ordered) - 1, rank - 1))
    return float(ordered[idx])


def summarize_latencies(values: Sequence[int]) -> LatencySummary:
    """Compute count, mean, p50, p95, p99, max, and total over nanosecond samples. O(n log n)."""
    if not values:
        return LatencySummary(
            count=0,
            mean_ns=0.0,
            p50_ns=0.0,
            p95_ns=0.0,
            p99_ns=0.0,
            max_ns=0,
            total_ns=0,
        )
    ordered = sorted(values)
    total = sum(ordered)
    n = len(ordered)
    return LatencySummary(
        count=n,
        mean_ns=total / n,
        p50_ns=percentile(ordered, 50.0),
        p95_ns=percentile(ordered, 95.0),
        p99_ns=percentile(ordered, 99.0),
        max_ns=int(ordered[-1]),
        total_ns=int(total),
    )


def format_summary_table(
    rows: Sequence[Mapping[str, str]],
    meta: Mapping[str, object] | None = None,
) -> str:
    """Format ``summary.csv`` rows and optional ``meta.json`` into a readable ASCII table.

    Converts nanosecond latencies to microseconds/milliseconds and byte counts to MiB for display
    while preserving raw units in CSV files. Cost: O(rows).
    """
    lines: list[str] = []
    if meta:
        repo = meta.get("repo", "?")
        commits = meta.get("commits_replayed", meta.get("commits_requested", "?"))
        base_sha = str(meta.get("base_sha", ""))[:12]
        seed = meta.get("seed", "?")
        lines.append(
            f"Benchmark Summary — repo={repo} commits={commits} base={base_sha} seed={seed}"
        )

    if not rows:
        lines.append("(no summary rows)")
        return "\n".join(lines)

    headers = [
        "config",
        "tau",
        "events",
        "edit_p50(us)",
        "edit_p95(us)",
        "edit_p99(us)",
        "tok_chars",
        "comp",
        "comp(ms)",
        "Uf/u",
        "main(MiB)",
        "buf_pk(MiB)",
        "q_p50(us)",
        "q_p99(us)",
    ]

    formatted_rows: list[list[str]] = []
    for row in rows:
        formatted_rows.append(
            [
                row.get("config_id", ""),
                f"{float(row.get('tau', '0')):.2f}",
                row.get("events_total", "0"),
                f"{float(row.get('edit_latency_p50_ns', '0')) / 1_000.0:.1f}",
                f"{float(row.get('edit_latency_p95_ns', '0')) / 1_000.0:.1f}",
                f"{float(row.get('edit_latency_p99_ns', '0')) / 1_000.0:.1f}",
                row.get("chars_tokenized_total", "0"),
                row.get("compactions", "0"),
                f"{float(row.get('compaction_ns_total', '0')) / 1_000_000.0:.2f}",
                f"{float(row.get('empirical_uf_over_u', '0')):.2f}",
                f"{float(row.get('end_main_bytes', '0')) / (1024.0 * 1024.0):.2f}",
                f"{float(row.get('peak_buffer_bytes', '0')) / (1024.0 * 1024.0):.2f}",
                f"{float(row.get('query_latency_p50_ns', '0')) / 1_000.0:.1f}",
                f"{float(row.get('query_latency_p99_ns', '0')) / 1_000.0:.1f}",
            ]
        )

    widths = [len(h) for h in headers]
    for r in formatted_rows:
        for idx, cell in enumerate(r):
            widths[idx] = max(widths[idx], len(cell))

    def _fmt_line(cells: Sequence[str], right_align_from: int = 1) -> str:
        parts = [
            cell.ljust(widths[i]) if i < right_align_from else cell.rjust(widths[i])
            for i, cell in enumerate(cells)
        ]
        return "  ".join(parts)

    lines.append(_fmt_line(headers))
    lines.append("  ".join("-" * w for w in widths))
    for r in formatted_rows:
        lines.append(_fmt_line(r))

    return "\n".join(lines)
