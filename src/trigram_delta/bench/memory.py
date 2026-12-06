"""M10: deep_sizeof, protocol-safe component memory breakdown, and tracemalloc helpers."""

from __future__ import annotations

import gc
import sys
import tracemalloc
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from trigram_delta.core.protocol import TrigramIndex

__all__ = [
    "MemoryBreakdown",
    "TracemallocPeak",
    "deep_sizeof",
    "measure_buffer_bytes",
    "measure_engine_memory",
    "measure_main_bytes",
    "measure_store_bytes",
    "trace_peak_memory",
]

_T = TypeVar("_T")
_MISSING = object()
_ATOMIC_TYPES = (str, bytes, bytearray, int, float, bool, complex, range, memoryview)


@dataclass(frozen=True, slots=True)
class MemoryBreakdown:
    """Component memory sizes (in bytes) of a live :class:`TrigramIndex` instance."""

    main_bytes: int
    buffer_bytes: int
    store_bytes: int
    store_cache_bytes: int


@dataclass(frozen=True, slots=True)
class TracemallocPeak:
    """Traced Python heap allocations captured around an isolated run."""

    current_bytes: int
    peak_bytes: int


def deep_sizeof(obj: object, seen: set[int] | None = None) -> int:
    """Compute recursive, ``id``-deduplicated Python memory size in bytes.

    Uses an explicit heap-allocated stack (never Python recursion) so large posting lists and
    deep containers cannot exceed the call-stack recursion limit. Traverses ``dict``, ``list``,
    ``tuple``, ``set``, ``frozenset``, ``collections.deque``, and instance ``__dict__`` /
    ``__slots__``. Cost: O(reachable Python objects).
    """
    visited = seen if seen is not None else set()
    stack: list[object] = [obj]
    total = 0

    while stack:
        cur = stack.pop()
        obj_id = id(cur)
        if obj_id in visited:
            continue
        visited.add(obj_id)
        total += sys.getsizeof(cur)

        if cur is None or isinstance(cur, _ATOMIC_TYPES):
            continue
        if isinstance(cur, dict):
            stack.extend(cur.keys())
            stack.extend(cur.values())
            continue
        if isinstance(cur, (list, tuple, set, frozenset, deque)):
            stack.extend(cur)
            continue

        if not isinstance(cur, type):
            inst_dict = getattr(cur, "__dict__", None)
            if isinstance(inst_dict, dict):
                stack.append(inst_dict)
            for cls in type(cur).__mro__:
                slots = cls.__dict__.get("__slots__")
                if slots is None:
                    continue
                slot_names = (slots,) if isinstance(slots, str) else slots
                for slot in slot_names:
                    if slot in ("__dict__", "__weakref__"):
                        continue
                    val = getattr(cur, slot, _MISSING)
                    if val is not _MISSING:
                        stack.append(val)

    return total


def measure_main_bytes(engine: TrigramIndex) -> int:
    """Measure main-index memory in bytes via protocol-safe attribute inspection.

    Shares one ``seen`` set across ``main_fids`` and ``main_freqs`` so shared trigram key strings
    are counted once. Returns ``0`` for engines without a main index (``oracle``).
    Cost: O(main postings).
    """
    seen: set[int] = set()
    total = 0
    for attr in ("main_fids", "main_freqs"):
        part = getattr(engine, attr, None)
        if part is not None:
            total += deep_sizeof(part, seen)
    return total


def measure_buffer_bytes(engine: TrigramIndex) -> int:
    """Measure write-buffer and tombstone memory in bytes via attribute inspection.

    Shares one ``seen`` set across ``delta_buf``, ``buf``, ``buf_by_file``, and ``stale`` so
    shared trigram key strings are counted once. Returns ``0`` for ``oracle``.
    Cost: O(buffer entries).
    """
    seen: set[int] = set()
    total = 0
    for attr in ("delta_buf", "buf", "buf_by_file", "stale"):
        part = getattr(engine, attr, None)
        if part is not None:
            total += deep_sizeof(part, seen)
    return total


def measure_store_bytes(engine: TrigramIndex) -> tuple[int, int]:
    """Return ``(store_bytes, store_cache_bytes)`` for ``engine._store``.

    ``store_bytes`` measures the entire ``LineStore`` (chunks + text cache), while
    ``store_cache_bytes`` measures the cached joined-text dictionary separately so its memory
    overhead can be reported transparently (DESIGN.md §6 M3, §14 D9). Cost: O(stored chunks).
    """
    store = getattr(engine, "_store", None)
    if store is None:
        return 0, 0
    store_bytes = deep_sizeof(store)
    text_cache = getattr(store, "_text", None)
    cache_bytes = deep_sizeof(text_cache) if text_cache is not None else 0
    return store_bytes, cache_bytes


def measure_engine_memory(engine: TrigramIndex) -> MemoryBreakdown:
    """Measure main-index, buffer, and line-store memory for ``engine``. Cost: O(index size)."""
    main_bytes = measure_main_bytes(engine)
    buffer_bytes = measure_buffer_bytes(engine)
    store_bytes, store_cache_bytes = measure_store_bytes(engine)
    return MemoryBreakdown(
        main_bytes=main_bytes,
        buffer_bytes=buffer_bytes,
        store_bytes=store_bytes,
        store_cache_bytes=store_cache_bytes,
    )


def trace_peak_memory(fn: Callable[[], _T]) -> tuple[_T, TracemallocPeak]:
    """Run ``gc.collect()`` and execute ``fn()`` under ``tracemalloc``, returning result + peak.

    Always stops ``tracemalloc`` in a ``finally`` block. Raises ``RuntimeError`` if
    ``tracemalloc`` is already active so timing/memory passes cannot accidentally overlap.
    """
    if tracemalloc.is_tracing():
        raise RuntimeError("tracemalloc is already active before trace_peak_memory()")
    gc.collect()
    tracemalloc.start()
    try:
        result = fn()
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, TracemallocPeak(current_bytes=current, peak_bytes=peak)
