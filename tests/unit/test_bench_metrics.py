"""Unit tests for M10 ``bench/metrics.py`` (DESIGN.md §6 M10, §11.3)."""

from __future__ import annotations

import pytest

from trigram_delta.bench.metrics import format_summary_table, percentile, summarize_latencies


def test_percentile_nearest_rank() -> None:
    assert percentile([], 50.0) == 0.0
    assert percentile([42], 0.0) == 42.0
    assert percentile([42], 50.0) == 42.0
    assert percentile([42], 99.0) == 42.0
    assert percentile([42], 100.0) == 42.0

    vals = list(range(100, 0, -1))  # unsorted 1..100
    assert percentile(vals, 0.0) == 1.0
    assert percentile(vals, 50.0) == 50.0
    assert percentile(vals, 95.0) == 95.0
    assert percentile(vals, 99.0) == 99.0
    assert percentile(vals, 100.0) == 100.0

    # Small list: ceil(0.95 * 4) = 4 -> index 3 (40)
    assert percentile([10, 20, 30, 40], 95.0) == 40.0
    # ceil(0.50 * 4) = 2 -> index 1 (20)
    assert percentile([10, 20, 30, 40], 50.0) == 20.0


@pytest.mark.parametrize("bad_p", [-0.1, 100.1])
def test_percentile_rejects_out_of_range(bad_p: float) -> None:
    with pytest.raises(ValueError):
        percentile([1, 2, 3], bad_p)


def test_summarize_latencies() -> None:
    empty = summarize_latencies([])
    assert empty.count == 0
    assert empty.mean_ns == 0.0
    assert empty.p99_ns == 0.0

    s = summarize_latencies([500, 100, 200, 400, 300])
    assert s.count == 5
    assert s.total_ns == 1500
    assert s.mean_ns == 300.0
    assert s.p50_ns == 300.0
    assert s.p95_ns == 500.0
    assert s.p99_ns == 500.0
    assert s.max_ns == 500


def test_format_summary_table() -> None:
    empty_out = format_summary_table([], meta={"repo": "demo", "commits_replayed": 0, "seed": 42})
    assert "repo=demo" in empty_out
    assert "(no summary rows)" in empty_out

    row = {
        "config_id": "delta-hunk",
        "tau": "0.10",
        "events_total": "25",
        "edit_latency_p50_ns": "12000",
        "edit_latency_p95_ns": "25000",
        "edit_latency_p99_ns": "40000",
        "chars_tokenized_total": "5000",
        "compactions": "2",
        "compaction_ns_total": "1500000",
        "empirical_uf_over_u": "4.25",
        "end_main_bytes": str(2 * 1024 * 1024),
        "peak_buffer_bytes": str(512 * 1024),
        "query_latency_p50_ns": "8000",
        "query_latency_p99_ns": "15000",
    }
    table = format_summary_table(
        [row],
        meta={"repo": "flask", "commits_replayed": 100, "base_sha": "abcdef1234567890", "seed": 42},
    )
    assert "Benchmark Summary" in table
    assert "delta-hunk" in table
    assert "12.0" in table
    assert "4.25" in table
    assert "2.00" in table
