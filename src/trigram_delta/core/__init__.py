"""Shared, stdlib-only building blocks used by every engine (DESIGN.md §6 M1-M4)."""

from __future__ import annotations

from trigram_delta.core.text import (
    boundary_context,
    canonical_splice,
    normalize,
    split_lines_lf,
    to_chunks,
)
from trigram_delta.core.trigrams import count_trigrams, query_trigrams, trigram_set

__all__ = [
    "boundary_context",
    "canonical_splice",
    "count_trigrams",
    "normalize",
    "query_trigrams",
    "split_lines_lf",
    "to_chunks",
    "trigram_set",
]
