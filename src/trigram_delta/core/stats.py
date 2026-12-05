"""M4: IndexStats counters and the CompactionHook type (DESIGN.md §6 M4).

Engines only increment these cheap counters. Wall-clock timing of operations is done by the
harness. The one exception is compaction, which times itself so stall time can be reported
separately (DESIGN.md §3, principle 7).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from trigram_delta.core.protocol import TrigramIndex

__all__ = ["CompactionHook", "IndexStats"]

CompactionHook = Callable[["TrigramIndex"], None]
"""Called with the engine right before a compaction starts (used by the memory pass)."""


@dataclass(slots=True)
class IndexStats:
    """Per-engine work counters. Every field is a non-negative integer."""

    # Operation counts
    adds: int = 0
    deletes: int = 0
    line_edits: int = 0
    full_updates: int = 0
    # Deterministic work proxies
    chars_tokenized: int = 0  # chars fed to count_trigrams / trigram_set
    chars_compared: int = 0  # chars scanned by trim_common (watcher mode)
    buffer_writes: int = 0  # (trigram, fid) buffer mutations
    cancelled_local: int = 0  # trigrams cancelled inside one edit (Line-Delta)
    cancelled_revert: int = 0  # buffer entries that returned to 0 across edits (Line-Delta)
    # Compaction
    compactions: int = 0
    compaction_ns_total: int = 0
    compaction_ns_max: int = 0
    last_compaction_ns: int = 0
    peak_buffer_entries: int = 0
    # Queries
    queries: int = 0
    short_query_scans: int = 0
    candidates_verified: int = 0

    def record_compaction(self, elapsed_ns: int) -> None:
        """Count one compaction and its duration."""
        self.compactions += 1
        self.compaction_ns_total += elapsed_ns
        self.last_compaction_ns = elapsed_ns
        if elapsed_ns > self.compaction_ns_max:
            self.compaction_ns_max = elapsed_ns

    def observe_buffer(self, buffer_entries: int) -> None:
        """Track the peak number of buffer entries seen."""
        if buffer_entries > self.peak_buffer_entries:
            self.peak_buffer_entries = buffer_entries

    def as_dict(self) -> dict[str, int]:
        """Snapshot of all counters (used for CSV rows and deltas between events)."""
        return asdict(self)
