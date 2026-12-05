"""M7: LineDeltaIndex, the line-level signed frequency-delta trigram index (the proposed engine).

The main index stores per-file trigram **frequencies** in sorted posting lists. An edit
re-tokenizes only the changed lines plus a 2-character context on each side (the boundary-window
lemma, DESIGN.md §6 M1), and the resulting **signed** count changes go into a delta buffer.
Changes that cancel, either inside one edit or across edits (edit then undo), never reach the
buffer or leave it again. Compaction merges only the trigrams present in the buffer.

The live count of trigram ``g`` in file ``f`` is ``main_freq(g, f) + delta_buf[g][f]``, and a file
contains ``g`` iff that count is > 0. With a fixed ``tau`` the amortized cost of an edit is
O(k + u/tau), independent of the file length L and the index size N (DESIGN.md §9.2).

Fairness (DESIGN.md §3 principle 2): this engine shares the tokenizer, line store, compaction
trigger, bucket sort, query procedure and verification with the baseline. The only differences
are the algorithmic ones under test.
"""

from __future__ import annotations

import bisect
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import ClassVar

from trigram_delta.core.compaction import bucket_sort_by_fid
from trigram_delta.core.config import IndexConfig
from trigram_delta.core.errors import IndexStateError, InvariantViolation
from trigram_delta.core.line_store import LineStore
from trigram_delta.core.stats import CompactionHook, IndexStats
from trigram_delta.core.text import to_chunks
from trigram_delta.core.trigrams import count_trigrams
from trigram_delta.diffing.line_diff import trim_common
from trigram_delta.engines._shared import audit_store, rarest_first_query

__all__ = ["LineDeltaIndex"]


class LineDeltaIndex:
    """Line-level signed frequency-delta trigram index. Implements ``TrigramIndex``.

    State (DESIGN.md §6 M7):
        main_fids: trigram → strictly ascending fids.
        main_freqs: trigram → frequencies, parallel to ``main_fids``. Every value is > 0.
        delta_buf: trigram → {fid: signed non-zero delta}. A plain dict, never a defaultdict, so
            reads cannot create empty entries (DESIGN.md §14, D6).
    """

    name: ClassVar[str] = "delta"

    def __init__(self, config: IndexConfig | None = None) -> None:
        self.config = config if config is not None else IndexConfig()
        self.stats = IndexStats()
        self.before_compact: CompactionHook | None = None
        self.main_fids: dict[str, list[int]] = {}
        self.main_freqs: dict[str, list[int]] = {}
        self.delta_buf: dict[str, dict[int, int]] = {}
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
        main_freqs = self.main_freqs
        for fid, raw in enumerate(texts):
            self._store.add(fid, raw)
            text = self._store.text(fid)
            counts = count_trigrams(text)
            self.stats.chars_tokenized += len(text)
            for g, c in counts.items():
                fids = main_fids.get(g)
                if fids is None:
                    main_fids[g] = [fid]
                    main_freqs[g] = [c]
                else:
                    fids.append(fid)
                    main_freqs[g].append(c)
            self._main_entries += len(counts)
        self._next_file_id = len(texts)
        self.stats.adds += len(texts)
        return list(range(len(texts)))

    # ------------------------------------------------------------------ mutation

    def add_file(self, text: str) -> int:
        """Add a file: its full trigram counts go into the buffer as positive deltas. O(L)."""
        fid = self._next_file_id
        self._store.add(fid, text)
        self._next_file_id += 1
        stored = self._store.text(fid)
        self.stats.chars_tokenized += len(stored)
        self._apply_delta(fid, count_trigrams(stored))
        self.stats.adds += 1
        self._maybe_compact()
        return fid

    def delete_file(self, fid: int) -> None:
        """Delete a file by buffering the negation of all its counts. O(L).

        Compaction then only touches trigrams present in the buffer (SDLC Edge Case 5, option a).
        """
        text = self._store.remove(fid)  # raises UnknownFileError before any state changes
        self.stats.chars_tokenized += len(text)
        self._apply_delta(fid, {g: -c for g, c in count_trigrams(text).items()})
        self.stats.deletes += 1
        self._maybe_compact()

    def update_lines(self, fid: int, start: int, end: int, new_lines: Sequence[str]) -> None:
        """Replace lines ``[start, end)`` and buffer the signed trigram change (DESIGN.md §7.1).

        Only the edit window (the replaced lines plus 2 characters of context on each side) is
        tokenized. Cost: O(k) for ``k = len(old_window) + len(new_window)``, plus the list-shift
        caveat of DESIGN.md §9.3.
        """
        sp = self._store.replace_lines(fid, start, end, new_lines)
        self._apply_window_delta(fid, sp.old_window, sp.new_window)
        self.stats.line_edits += 1
        self._maybe_compact()

    def update_file_full(self, fid: int, new_text: str) -> None:
        """Replace the file's whole content (watcher mode, DESIGN.md §6 M7).

        :func:`~trigram_delta.diffing.line_diff.trim_common` finds the one line range that
        changed, and only that range is spliced and tokenized, exactly as in
        :meth:`update_lines`. If nothing changed, nothing else happens.

        ``stats.chars_compared`` grows by the old file's characters in the common prefix and
        suffix, which ``trim_common`` compares in full.

        Cost: O(L) to split and compare, O(k) to tokenize, O(u) buffer writes.
        """
        old = self._store.chunks(fid)  # raises UnknownFileError
        new_chunks = to_chunks(new_text)
        start, end, middle = trim_common(old, new_chunks)
        self.stats.full_updates += 1
        self.stats.chars_compared += self._store.char_count(fid) - sum(
            len(chunk) for chunk in old[start:end]
        )
        if start == end and not middle:  # identical text: a no-op, |B| unchanged (TC-15)
            return
        sp = self._store.replace_lines(fid, start, end, middle)
        self._apply_window_delta(fid, sp.old_window, sp.new_window)
        self._maybe_compact()

    def compact(self) -> None:
        """Merge the delta buffer into the main index (DESIGN.md §7.3).

        Only trigrams present in the buffer are visited. For each one, its fid-sorted deltas are
        two-pointer merged with the main postings. Postings whose sum is 0 are dropped. All new
        lists are built before any is installed, so a failed compaction leaves the index as it was.
        Cost: O(N_touched + |B| + D).

        Raises:
            InvariantViolation: if a merged count would be negative (INV-03).
        """
        if self._buffer_entries == 0:
            return
        if self.before_compact is not None:
            self.before_compact(self)
        t0 = time.perf_counter_ns()

        sorted_deltas = bucket_sort_by_fid(
            {g: m.items() for g, m in self.delta_buf.items()}, self._next_file_id
        )
        main_fids = self.main_fids
        main_freqs = self.main_freqs
        merged: list[tuple[str, list[int], list[int]]] = []
        change = 0
        for g, deltas in sorted_deltas.items():
            old_f = main_fids.get(g, [])
            old_q = main_freqs.get(g, [])
            new_f, new_q = _merge_postings(g, old_f, old_q, deltas)
            change += len(new_f) - len(old_f)
            merged.append((g, new_f, new_q))

        for g, new_f, new_q in merged:  # swap references only after every merge succeeded
            if new_f:
                main_fids[g] = new_f
                main_freqs[g] = new_q
            else:
                main_fids.pop(g, None)
                main_freqs.pop(g, None)
        self._main_entries += change
        self.delta_buf.clear()
        self._buffer_entries = 0
        self.stats.record_compaction(time.perf_counter_ns() - t0)

    # ------------------------------------------------------------------ queries

    def query(self, pattern: str) -> set[int]:
        """Rarest-first trigram filter on live counts, then exact verification (DESIGN.md §7.4)."""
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

    def _apply_window_delta(self, fid: int, old_window: str, new_window: str) -> None:
        """Buffer ``count(new_window) - count(old_window)``, dropping net-zero trigrams (§7.1).

        Cost: O(len(old_window) + len(new_window)).
        """
        self.stats.chars_tokenized += len(old_window) + len(new_window)
        local = {g: -c for g, c in count_trigrams(old_window).items()}
        cancelled = 0
        for g, c in count_trigrams(new_window).items():
            v = local.get(g, 0) + c
            if v == 0:  # c > 0, so v == 0 implies g was in the old window
                del local[g]
                cancelled += 1
            else:
                local[g] = v
        self.stats.cancelled_local += cancelled
        self._apply_delta(fid, local)

    def _apply_delta(self, fid: int, local: Mapping[str, int]) -> None:
        """Add signed, non-zero deltas for ``fid`` into the buffer (DESIGN.md §7.2).

        An entry that returns to 0 is deleted, and so is an inner dict that becomes empty, which
        keeps INV-04. Cost: O(len(local)).
        """
        buf = self.delta_buf
        entries = self._buffer_entries
        reverted = 0
        for g, d in local.items():
            gm = buf.get(g)
            if gm is None:
                buf[g] = {fid: d}
                entries += 1
                continue
            prev = gm.get(fid, 0)
            new = prev + d
            if new == 0:  # d != 0, so prev != 0 here
                del gm[fid]
                entries -= 1
                reverted += 1
                if not gm:
                    del buf[g]
            else:
                if prev == 0:
                    entries += 1
                gm[fid] = new
        self._buffer_entries = entries
        self.stats.buffer_writes += len(local)
        self.stats.cancelled_revert += reverted
        self.stats.observe_buffer(entries)

    def _maybe_compact(self) -> None:
        if self.config.should_compact(self._buffer_entries, self._main_entries):
            self.compact()

    def _main_freq(self, g: str, fid: int) -> int:
        """Frequency of ``g`` in ``fid`` in the main index (0 if absent). O(log |I[g]|)."""
        fids = self.main_fids.get(g)
        if not fids:
            return 0
        pos = bisect.bisect_left(fids, fid)
        if pos < len(fids) and fids[pos] == fid:
            return self.main_freqs[g][pos]
        return 0

    def _live(self, g: str, fid: int) -> bool:
        gm = self.delta_buf.get(g)
        d = gm.get(fid, 0) if gm else 0
        return self._main_freq(g, fid) + d > 0

    def _size(self, g: str) -> int:
        return len(self.main_fids.get(g, ())) + len(self.delta_buf.get(g, ()))

    def _candidates(self, g: str) -> set[int]:
        """Live fids for one trigram. O(|I[g]| + |B[g]|)."""
        fids = self.main_fids.get(g, [])
        gm = self.delta_buf.get(g)
        if not gm:
            return set(fids)  # every main frequency is > 0 (INV-03)
        freqs = self.main_freqs.get(g, [])
        out = {fid for fid, q in zip(fids, freqs, strict=True) if q + gm.get(fid, 0) > 0}
        # A positive delta means a positive live count, whether or not the fid is in main.
        out.update(fid for fid, d in gm.items() if d > 0)
        return out

    # ------------------------------------------------------------------ audit

    def audit(self) -> None:
        """Check INV-01 to INV-05 (and so INV-06 right after a compaction).

        For tests only: it recounts every file, which costs O(N + |B| + total chars).
        """
        audit_store(self._store)
        live_ids = set(self._store.ids())

        # INV-05 and INV-03 (main part): parallel, strictly ascending, non-empty, positive lists.
        if self.main_fids.keys() != self.main_freqs.keys():
            raise InvariantViolation("INV-05: main_fids and main_freqs have different trigrams")
        total = 0
        for g, fids in self.main_fids.items():
            freqs = self.main_freqs[g]
            if not fids:
                raise InvariantViolation(f"INV-05: empty posting list for {g!r}")
            if len(fids) != len(freqs):
                raise InvariantViolation(f"INV-05: fids/freqs lengths differ for {g!r}")
            if any(a >= b for a, b in pairwise(fids)):
                raise InvariantViolation(
                    f"INV-05: posting list for {g!r} is not strictly ascending"
                )
            if any(q <= 0 for q in freqs):
                raise InvariantViolation(f"INV-03: non-positive main frequency for {g!r}")
            total += len(fids)
        if total != self._main_entries:
            raise InvariantViolation(f"INV-05: main_entries {self._main_entries} != {total}")

        # INV-04: no zero deltas, no empty inner dicts, a correct counter, fids in range.
        buf_total = 0
        for g, gm in self.delta_buf.items():
            if not gm:
                raise InvariantViolation(f"INV-04: empty delta dict for {g!r}")
            for fid, d in gm.items():
                if d == 0:
                    raise InvariantViolation(f"INV-04: zero delta for ({g!r}, {fid})")
                if not 0 <= fid < self._next_file_id:
                    raise InvariantViolation(f"INV-04: fid {fid} out of range in delta_buf")
            buf_total += len(gm)
        if buf_total != self._buffer_entries:
            raise InvariantViolation(
                f"INV-04: buffer_entries {self._buffer_entries} != {buf_total}"
            )

        # INV-02 and INV-03 (live part): main + delta equals a fresh recount for live files, and
        # is 0 for deleted ones.
        live: dict[int, Counter[str]] = defaultdict(Counter)
        for g, fids in self.main_fids.items():
            for fid, q in zip(fids, self.main_freqs[g], strict=True):
                live[fid][g] += q
        for g, gm in self.delta_buf.items():
            for fid, d in gm.items():
                live[fid][g] += d
        for fid in sorted(live.keys() | live_ids):
            counts = {g: c for g, c in live.get(fid, Counter()).items() if c != 0}
            if any(c < 0 for c in counts.values()):
                raise InvariantViolation(f"INV-03: negative live count in file {fid}")
            if fid in live_ids:
                if counts != count_trigrams(self._store.text(fid)):
                    raise InvariantViolation(f"INV-02: live counts of file {fid} are wrong")
            elif counts:
                raise InvariantViolation(f"INV-02: deleted file {fid} still has live trigrams")


def _merge_postings(
    g: str, fids: list[int], freqs: list[int], deltas: list[tuple[int, int]]
) -> tuple[list[int], list[int]]:
    """Two-pointer merge of one main posting list with its fid-sorted deltas (DESIGN.md §7.3).

    Main-only postings are kept, delta-only postings must be positive, and a shared posting keeps
    its sum if that is positive. Cost: O(len(fids) + len(deltas)).

    Raises:
        InvariantViolation: if a resulting count would be negative (INV-03).
    """
    new_f: list[int] = []
    new_q: list[int] = []
    i = 0
    n = len(fids)
    for fid, d in deltas:
        j = i
        while j < n and fids[j] < fid:
            j += 1
        if j > i:  # copy the run of main-only postings in one slice
            new_f.extend(fids[i:j])
            new_q.extend(freqs[i:j])
        if j < n and fids[j] == fid:
            s = freqs[j] + d
            i = j + 1
        else:
            s = d
            i = j
        if s > 0:
            new_f.append(fid)
            new_q.append(s)
        elif s < 0:
            raise InvariantViolation(f"INV-03: negative count {s} for ({g!r}, {fid})")
    if i < n:
        new_f.extend(fids[i:])
        new_q.extend(freqs[i:])
    return new_f, new_q
