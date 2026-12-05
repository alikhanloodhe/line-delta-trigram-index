"""M6: FileDirtyBufferIndex, the file-level dirty-buffer baseline (GIN / Lucene / Zoekt style).

This is the industry-standard design the proposed engine is measured against
(DESIGN.md §6 M6). The main index stores presence-only sorted posting lists. When any part of a
file changes, the **whole file** is marked stale (a tombstone), its **entire** new text is
re-tokenized, and all of its trigrams go into a secondary buffer. Compaction rebuilds the
posting lists without stale postings and merges the buffer in.

Fairness (DESIGN.md §3 principle 2): this engine shares the tokenizer, line store, compaction
trigger, bucket sort, query procedure and verification with the Line-Delta engine. The only
differences are the algorithmic ones under test. Do not weaken it.
"""

from __future__ import annotations

import bisect
import time
from collections import defaultdict
from collections.abc import Sequence
from itertools import pairwise
from typing import ClassVar

from trigram_delta.core.compaction import bucket_sort_by_fid
from trigram_delta.core.config import IndexConfig
from trigram_delta.core.errors import IndexStateError, InvariantViolation
from trigram_delta.core.line_store import LineStore
from trigram_delta.core.stats import CompactionHook, IndexStats
from trigram_delta.core.text import normalize
from trigram_delta.core.trigrams import trigram_set
from trigram_delta.engines._shared import audit_store, merge_sorted_disjoint, rarest_first_query

__all__ = ["FileDirtyBufferIndex"]


class FileDirtyBufferIndex:
    """File-level dirty-buffer trigram index. Implements ``TrigramIndex``.

    State (DESIGN.md §6 M6):
        main_fids: trigram → strictly ascending fids (presence only).
        stale: fids whose main postings are invalid (edited or deleted files).
        buf: trigram → fids, holding the current trigrams of edited/added files.
        buf_by_file: fid → the trigrams that file currently has in ``buf``.
    """

    name: ClassVar[str] = "baseline"

    def __init__(self, config: IndexConfig | None = None) -> None:
        self.config = config if config is not None else IndexConfig()
        self.stats = IndexStats()
        self.before_compact: CompactionHook | None = None
        self.main_fids: dict[str, list[int]] = {}
        self.stale: set[int] = set()
        self.buf: dict[str, set[int]] = {}
        self.buf_by_file: dict[int, set[str]] = {}
        self._main_entries = 0
        self._buffer_entries = 0
        self._next_file_id = 0
        self._store = LineStore(cache_text=self.config.cache_text)

    # ------------------------------------------------------------------ loading

    def bulk_load(self, texts: Sequence[str]) -> list[int]:
        """Build the main index directly from an initial corpus. O(total chars).

        Fids increase, so appending keeps every posting list sorted (DESIGN.md §7.6).
        """
        if self._next_file_id != 0:
            raise IndexStateError("bulk_load requires a fresh index")
        main_fids = self.main_fids
        for fid, raw in enumerate(texts):
            self._store.add(fid, raw)
            text = self._store.text(fid)
            grams = trigram_set(text)
            self.stats.chars_tokenized += len(text)
            for g in grams:
                lst = main_fids.get(g)
                if lst is None:
                    main_fids[g] = [fid]
                else:
                    lst.append(fid)
            self._main_entries += len(grams)
        self._next_file_id = len(texts)
        self.stats.adds += len(texts)
        return list(range(len(texts)))

    # ------------------------------------------------------------------ mutation

    def add_file(self, text: str) -> int:
        """Add a file: tokenize all of it into the buffer. O(L)."""
        fid = self._next_file_id
        self._store.add(fid, text)
        self._next_file_id += 1
        self._reindex(fid)
        self.stats.adds += 1
        self._maybe_compact()
        return fid

    def delete_file(self, fid: int) -> None:
        """Tombstone a file and drop its buffered trigrams. O(U_F)."""
        self._store.remove(fid)  # raises UnknownFileError before any state changes
        self._drop_buffered(fid)
        self.stale.add(fid)
        self.stats.deletes += 1
        self._maybe_compact()

    def update_lines(self, fid: int, start: int, end: int, new_lines: Sequence[str]) -> None:
        """Apply a line edit, then re-tokenize the **whole** file. O(L + U_F)."""
        self._store.replace_lines(fid, start, end, new_lines)
        self._reindex(fid)
        self.stats.line_edits += 1
        self._maybe_compact()

    def update_file_full(self, fid: int, new_text: str) -> None:
        """Replace the file's content and re-tokenize all of it. O(L + U_F).

        An unchanged (normalized) text is a no-op, as in any file-level engine that skips
        unmodified documents (TC-15). The equality test is one O(L) string comparison.
        """
        unchanged = normalize(new_text) == self._store.text(fid)  # raises UnknownFileError
        self.stats.full_updates += 1
        if unchanged:
            return
        self._store.replace_all(fid, new_text)
        self._reindex(fid)
        self._maybe_compact()

    def compact(self) -> None:
        """Rebuild every posting list without stale fids and merge the buffer in.

        Tombstones can sit in any posting list, so every main posting is visited.
        Cost: O(N + |B| + D).
        """
        if self._buffer_entries == 0 and not self.stale:
            return
        if self.before_compact is not None:
            self.before_compact(self)
        t0 = time.perf_counter_ns()

        sorted_buf = bucket_sort_by_fid(
            {g: ((fid, None) for fid in fids) for g, fids in self.buf.items()},
            self._next_file_id,
        )
        stale = self.stale
        main_fids = self.main_fids
        total = 0
        for g in list(main_fids.keys() | sorted_buf.keys()):
            old = main_fids.get(g, [])
            kept = [fid for fid in old if fid not in stale] if stale else old
            added = sorted_buf.get(g)
            # Buffered fids are always stale, so `kept` and `added` are disjoint.
            merged = merge_sorted_disjoint(kept, [fid for fid, _ in added]) if added else kept
            if merged:
                main_fids[g] = merged
                total += len(merged)
            else:
                main_fids.pop(g, None)

        self._main_entries = total
        self.buf.clear()
        self.buf_by_file.clear()
        self.stale.clear()
        self._buffer_entries = 0
        self.stats.record_compaction(time.perf_counter_ns() - t0)

    # ------------------------------------------------------------------ queries

    def query(self, pattern: str) -> set[int]:
        """Rarest-first trigram filter, then exact verification (DESIGN.md §7.4)."""
        return rarest_first_query(
            pattern, self._store, self.stats, self._size, self._candidates, self._live
        )

    def file_text(self, fid: int) -> str:
        return self._store.text(fid)

    def file_ids(self) -> list[int]:
        return self._store.ids()

    def line_count(self, fid: int) -> int:
        return self._store.line_count(fid)

    @property
    def main_entries(self) -> int:
        return self._main_entries

    @property
    def buffer_entries(self) -> int:
        return self._buffer_entries

    # ------------------------------------------------------------------ internals

    def _reindex(self, fid: int) -> None:
        """Replace the file's buffered trigrams with those of its whole current text. O(L)."""
        self._drop_buffered(fid)
        text = self._store.text(fid)
        grams = trigram_set(text)
        self.stats.chars_tokenized += len(text)
        buf = self.buf
        for g in grams:
            s = buf.get(g)
            if s is None:
                buf[g] = {fid}
            else:
                s.add(fid)
        if grams:
            self.buf_by_file[fid] = grams
        self._buffer_entries += len(grams)
        self.stats.buffer_writes += len(grams)
        self.stale.add(fid)
        self.stats.observe_buffer(self._buffer_entries)

    def _drop_buffered(self, fid: int) -> None:
        """Remove every buffer entry of ``fid``. O(entries removed)."""
        grams = self.buf_by_file.pop(fid, None)
        if not grams:
            return
        buf = self.buf
        for g in grams:
            s = buf[g]
            s.discard(fid)
            if not s:
                del buf[g]
        self._buffer_entries -= len(grams)
        self.stats.buffer_writes += len(grams)

    def _maybe_compact(self) -> None:
        if self.config.should_compact(self._buffer_entries, self._main_entries):
            self.compact()

    def _in_main(self, g: str, fid: int) -> bool:
        fids = self.main_fids.get(g)
        if not fids:
            return False
        pos = bisect.bisect_left(fids, fid)
        return pos < len(fids) and fids[pos] == fid

    def _live(self, g: str, fid: int) -> bool:
        s = self.buf.get(g)
        if s is not None and fid in s:
            return True
        return fid not in self.stale and self._in_main(g, fid)

    def _size(self, g: str) -> int:
        return len(self.main_fids.get(g, ())) + len(self.buf.get(g, ()))

    def _candidates(self, g: str) -> set[int]:
        stale = self.stale
        out = {fid for fid in self.main_fids.get(g, ()) if fid not in stale}
        out.update(self.buf.get(g, ()))
        return out

    # ------------------------------------------------------------------ audit

    def audit(self) -> None:
        """Check INV-01, INV-02b, INV-04, INV-05 and the tombstone rule.

        For tests only: O(N + total chars).
        """
        audit_store(self._store)
        live_ids = set(self._store.ids())

        # INV-05: strictly ascending, non-empty main lists with a correct entry count.
        total = 0
        for g, fids in self.main_fids.items():
            if not fids:
                raise InvariantViolation(f"INV-05: empty posting list for {g!r}")
            if any(a >= b for a, b in pairwise(fids)):
                raise InvariantViolation(
                    f"INV-05: posting list for {g!r} is not strictly ascending"
                )
            for fid in fids:
                if fid not in live_ids and fid not in self.stale:
                    raise InvariantViolation(f"INV-06: dead fid {fid} in main list {g!r}")
            total += len(fids)
        if total != self._main_entries:
            raise InvariantViolation(f"INV-05: main_entries {self._main_entries} != {total}")

        # INV-04: buf, buf_by_file and the counter agree. Buffered files are live and stale.
        buf_total = 0
        for g, members in self.buf.items():
            if not members:
                raise InvariantViolation(f"INV-04: empty buffer set for {g!r}")
            for fid in members:
                if g not in self.buf_by_file.get(fid, ()):
                    raise InvariantViolation(
                        f"INV-04: buf[{g!r}] has {fid} but buf_by_file lacks it"
                    )
            buf_total += len(members)
        by_file_total = sum(len(grams) for grams in self.buf_by_file.values())
        if not buf_total == by_file_total == self._buffer_entries:
            raise InvariantViolation(
                f"INV-04: buffer counts disagree ({buf_total}, {by_file_total}, "
                f"{self._buffer_entries})"
            )
        for fid in self.buf_by_file:
            if fid not in live_ids or fid not in self.stale:
                raise InvariantViolation(f"INV-04: buffered fid {fid} must be live and stale")

        # INV-02b: the live trigram set of every file equals the trigrams of its text.
        live_sets: dict[int, set[str]] = defaultdict(set)
        for g, fids in self.main_fids.items():
            for fid in fids:
                if fid not in self.stale:
                    live_sets[fid].add(g)
        for g, members in self.buf.items():
            for fid in members:
                live_sets[fid].add(g)
        for fid in live_ids:
            if live_sets.get(fid, set()) != trigram_set(self._store.text(fid)):
                raise InvariantViolation(f"INV-02b: live trigrams of file {fid} are wrong")
        extra = set(live_sets) - live_ids
        if extra:
            raise InvariantViolation(f"INV-02b: deleted fids still visible: {sorted(extra)}")
