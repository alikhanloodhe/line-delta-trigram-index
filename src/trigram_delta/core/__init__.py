"""Shared, stdlib-only building blocks used by every engine (DESIGN.md §6 M1-M4)."""

from __future__ import annotations

from trigram_delta.core.compaction import bucket_sort_by_fid
from trigram_delta.core.config import IndexConfig
from trigram_delta.core.errors import (
    IndexStateError,
    InvalidRangeError,
    InvariantViolation,
    TrigramIndexError,
    UnknownFileError,
)
from trigram_delta.core.line_store import LineStore, SpliceResult
from trigram_delta.core.protocol import TrigramIndex
from trigram_delta.core.stats import CompactionHook, IndexStats
from trigram_delta.core.text import (
    boundary_context,
    canonical_splice,
    normalize,
    split_lines_lf,
    to_chunks,
)
from trigram_delta.core.trigrams import count_trigrams, query_trigrams, trigram_set

__all__ = [
    "CompactionHook",
    "IndexConfig",
    "IndexStateError",
    "IndexStats",
    "InvalidRangeError",
    "InvariantViolation",
    "LineStore",
    "SpliceResult",
    "TrigramIndex",
    "TrigramIndexError",
    "UnknownFileError",
    "boundary_context",
    "bucket_sort_by_fid",
    "canonical_splice",
    "count_trigrams",
    "normalize",
    "query_trigrams",
    "split_lines_lf",
    "to_chunks",
    "trigram_set",
]
