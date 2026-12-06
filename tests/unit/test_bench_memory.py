"""Unit tests for M10 ``bench/memory.py`` (DESIGN.md §6 M10, §11.3 M-04)."""

from __future__ import annotations

import sys
import tracemalloc

import pytest

from trigram_delta.bench.memory import (
    deep_sizeof,
    measure_buffer_bytes,
    measure_engine_memory,
    trace_peak_memory,
)
from trigram_delta.core.config import IndexConfig
from trigram_delta.engines import create_engine


class _SlottedNode:
    __slots__ = ("label", "next_node")

    def __init__(self, label: str, next_node: _SlottedNode | None = None) -> None:
        self.label = label
        self.next_node = next_node


def test_deep_sizeof_deduplicates_shared_references() -> None:
    big = "x" * 2000
    pair_shared = [big, big]
    pair_distinct = ["x" * 2000, "y" * 2000]
    assert deep_sizeof(pair_distinct) - deep_sizeof(pair_shared) >= sys.getsizeof(big) - 64


def test_deep_sizeof_handles_cycles_and_deep_containers() -> None:
    cyclic: list[object] = []
    cyclic.append(cyclic)
    assert deep_sizeof(cyclic) == sys.getsizeof(cyclic)

    # 5,000-deep slotted chain must not trigger RecursionError
    head = _SlottedNode("0")
    cur = head
    for i in range(1, 5000):
        nxt = _SlottedNode(str(i))
        cur.next_node = nxt
        cur = nxt
    size = deep_sizeof(head)
    assert size > 5000 * sys.getsizeof(head)


def test_measure_engine_memory_across_engines_and_before_compact() -> None:
    corpus = [
        f"def func_{i}(arg_{i}):\n    return arg_{i} + {i}\n" * 5 for i in range(25)
    ]
    cfg = IndexConfig(tau=0.05, min_compact_entries=4)

    oracle = create_engine("oracle", cfg)
    oracle.bulk_load(corpus)
    o_mem = measure_engine_memory(oracle)
    assert o_mem.main_bytes == 0
    assert o_mem.buffer_bytes == 0
    assert o_mem.store_bytes > 0

    baseline = create_engine("baseline", cfg)
    baseline.bulk_load(corpus)
    b_mem = measure_engine_memory(baseline)
    assert b_mem.main_bytes > 0
    assert baseline.buffer_entries == 0
    assert b_mem.buffer_bytes < 512  # empty container overhead only (buf, buf_by_file, stale)
    assert b_mem.store_bytes > 0

    delta = create_engine("delta", cfg)
    delta.bulk_load(corpus)
    d_mem = measure_engine_memory(delta)
    # Line-Delta stores parallel frequency lists in main index (+1 int per posting)
    assert d_mem.main_bytes > b_mem.main_bytes
    assert delta.buffer_entries == 0
    assert d_mem.buffer_bytes < 512  # empty delta_buf dict overhead only

    # Capture peak buffer bytes via before_compact hook during mutations
    peaks: list[int] = []
    delta.before_compact = lambda eng: peaks.append(measure_buffer_bytes(eng))
    for fid in range(10):
        delta.update_lines(fid, 0, 1, [f"def modified_fn_{fid}(x):\n"])
    peak_seen = max(peaks) if peaks else measure_buffer_bytes(delta)
    assert peak_seen > d_mem.buffer_bytes


def test_trace_peak_memory_stops_tracemalloc_cleanly() -> None:
    assert not tracemalloc.is_tracing()

    def _work() -> int:
        assert tracemalloc.is_tracing()
        buf = [bytearray(4096) for _ in range(16)]
        return len(buf)

    res, peak = trace_peak_memory(_work)
    assert res == 16
    assert peak.peak_bytes >= 16 * 4096
    assert not tracemalloc.is_tracing()

    # Also stops tracemalloc if fn raises
    def _boom() -> None:
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        trace_peak_memory(_boom)
    assert not tracemalloc.is_tracing()
