"""M4: TrigramIndex Protocol, the single interface implemented by all engines.

Tests, the replayer, the benchmark and the demo depend only on this interface
(DESIGN.md §3 principle 3, §6 M4, §13.3 rule 2).

Semantics every engine must follow
----------------------------------
* ``bulk_load(texts)``: only on a fresh index (otherwise ``IndexStateError``). Assigns fids
  ``0..len-1`` in input order and builds the main index directly, leaving the buffer empty.
* ``add_file(text)``: assigns ``next_file_id`` and increments it. Searchable immediately.
* ``delete_file(fid)``: invisible to queries immediately. Unknown fid → ``UnknownFileError``.
* ``update_lines(fid, s, e, new_lines)``: replaces lines ``[s, e)`` with
  ``normalize("".join(new_lines))``. The pieces are concatenated and re-split canonically.
  A bad range raises ``InvalidRangeError``.
* ``update_file_full(fid, text)``: replaces the whole content of the file.
* ``query(p)``: returns ``{fid : normalize(p) in file_text(fid)}``. ``query("")`` returns every
  live fid.
* ``compact()``: afterwards ``buffer_entries == 0``. A no-op, not counted, if nothing is pending.
* Auto-compaction: after every mutating operation, if
  ``config.should_compact(buffer_entries, main_entries)`` then ``compact()``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar, Protocol, runtime_checkable

from trigram_delta.core.config import IndexConfig
from trigram_delta.core.stats import CompactionHook, IndexStats

__all__ = ["TrigramIndex"]


@runtime_checkable
class TrigramIndex(Protocol):
    """Common interface of the Oracle, Baseline and Line-Delta engines."""

    name: ClassVar[str]
    """Engine identifier: ``"oracle"``, ``"baseline"`` or ``"delta"``."""
    config: IndexConfig
    stats: IndexStats
    before_compact: CompactionHook | None

    def bulk_load(self, texts: Sequence[str]) -> list[int]:
        """Load an initial corpus into a fresh index and return the assigned fids."""
        ...

    def add_file(self, text: str) -> int:
        """Add one file and return its new fid."""
        ...

    def delete_file(self, fid: int) -> None:
        """Delete a live file."""
        ...

    def update_lines(self, fid: int, start: int, end: int, new_lines: Sequence[str]) -> None:
        """Replace lines ``[start, end)`` of a file (IDE hunk mode)."""
        ...

    def update_file_full(self, fid: int, new_text: str) -> None:
        """Replace the full content of a file (file-watcher mode)."""
        ...

    def compact(self) -> None:
        """Merge the buffer into the main index."""
        ...

    def query(self, pattern: str) -> set[int]:
        """Return the fids of live files that contain ``pattern`` as a substring."""
        ...

    def file_text(self, fid: int) -> str:
        """Return the normalized text of a live file."""
        ...

    def file_ids(self) -> list[int]:
        """Return the live fids in ascending order."""
        ...

    def line_count(self, fid: int) -> int:
        """Return the number of lines (chunks) of a live file."""
        ...

    @property
    def main_entries(self) -> int:
        """Number of postings in the main index."""
        ...

    @property
    def buffer_entries(self) -> int:
        """Number of ``(trigram, fid)`` entries in the buffer."""
        ...

    def audit(self) -> None:
        """Check every applicable invariant. Raises ``InvariantViolation``. Tests only."""
        ...
