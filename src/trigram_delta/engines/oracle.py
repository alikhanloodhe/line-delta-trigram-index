"""M5: BruteForceOracle, the ground-truth exact substring scan (DESIGN.md §6 M5).

The oracle is the reference that every correctness test compares the other engines against.
It must stay **trivially simple**: no index, no buffer, and every query scans every live file.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from trigram_delta.core.config import IndexConfig
from trigram_delta.core.errors import IndexStateError, InvariantViolation
from trigram_delta.core.line_store import LineStore
from trigram_delta.core.stats import CompactionHook, IndexStats
from trigram_delta.core.text import normalize, split_lines_lf

__all__ = ["BruteForceOracle"]


class BruteForceOracle:
    """Exact substring search by scanning every live file. Implements ``TrigramIndex``.

    Every mutation costs only the line-store work. ``query`` costs O(total characters).
    """

    name: ClassVar[str] = "oracle"

    def __init__(self, config: IndexConfig | None = None) -> None:
        self.config = config if config is not None else IndexConfig()
        self.stats = IndexStats()
        self.before_compact: CompactionHook | None = None
        self._store = LineStore(cache_text=self.config.cache_text)
        self._next_file_id = 0

    # ------------------------------------------------------------------ mutation

    def bulk_load(self, texts: Sequence[str]) -> list[int]:
        """Load the initial corpus into a fresh oracle. O(total chars)."""
        if self._next_file_id != 0:
            raise IndexStateError("bulk_load requires a fresh index")
        return [self.add_file(text) for text in texts]

    def add_file(self, text: str) -> int:
        """Add a file and return its fid. O(L)."""
        fid = self._next_file_id
        self._store.add(fid, text)
        self._next_file_id += 1
        self.stats.adds += 1
        return fid

    def delete_file(self, fid: int) -> None:
        """Delete a live file. O(L)."""
        self._store.remove(fid)
        self.stats.deletes += 1

    def update_lines(self, fid: int, start: int, end: int, new_lines: Sequence[str]) -> None:
        """Replace lines ``[start, end)``. O(k) plus the list-shift caveat."""
        self._store.replace_lines(fid, start, end, new_lines)
        self.stats.line_edits += 1

    def update_file_full(self, fid: int, new_text: str) -> None:
        """Replace the whole file content. O(L)."""
        self._store.replace_all(fid, new_text)
        self.stats.full_updates += 1

    def compact(self) -> None:
        """No-op: the oracle has no buffer."""

    # ------------------------------------------------------------------ queries

    def query(self, pattern: str) -> set[int]:
        """Return every live fid whose text contains ``pattern``. O(total chars)."""
        p = normalize(pattern)
        self.stats.queries += 1
        if len(p) < 3:
            self.stats.short_query_scans += 1
        ids = self._store.ids()
        self.stats.candidates_verified += len(ids)
        return {fid for fid in ids if p in self._store.text(fid)}

    def file_text(self, fid: int) -> str:
        return self._store.text(fid)

    def file_ids(self) -> list[int]:
        return self._store.ids()

    def line_count(self, fid: int) -> int:
        return self._store.line_count(fid)

    @property
    def main_entries(self) -> int:
        return 0

    @property
    def buffer_entries(self) -> int:
        return 0

    def audit(self) -> None:
        """Check INV-01 (canonical chunks and a consistent text cache) for every live file."""
        for fid in self._store.ids():
            chunks = list(self._store.chunks(fid))
            joined = "".join(chunks)
            if chunks != split_lines_lf(joined):
                raise InvariantViolation(f"INV-01: file {fid} chunks are not canonical")
            if self._store.text(fid) != joined:
                raise InvariantViolation(f"INV-01: file {fid} text cache is stale")
