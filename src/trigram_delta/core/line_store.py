"""M3: LineStore, the canonical chunks of every live file, with a cached joined text.

All three engines share this class, so line handling and text caching are identical everywhere
(DESIGN.md §3 principle 2, §6 M3). Invariant INV-01 holds for every stored file:
``chunks(fid) == split_lines_lf(text(fid))``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from trigram_delta.core.errors import IndexStateError, InvalidRangeError, UnknownFileError
from trigram_delta.core.text import boundary_context, canonical_splice, normalize, to_chunks

__all__ = ["LineStore", "SpliceResult"]


@dataclass(frozen=True, slots=True)
class SpliceResult:
    """Outcome of :meth:`LineStore.replace_lines`.

    Attributes:
        start: Effective first replaced line after canonicalization (old coordinates).
        end: Effective end of the replaced range (exclusive, old coordinates).
        old_window: ``left_ctx + old slice + right_ctx``.
        new_window: ``left_ctx + new slice + right_ctx``.
        old_line_count: Lines removed (``end - start``).
        new_line_count: Lines inserted.

    The trigram multiset change of the whole file equals
    ``count(new_window) - count(old_window)`` (boundary-window lemma, DESIGN.md §6 M1).
    """

    start: int
    end: int
    old_window: str
    new_window: str
    old_line_count: int
    new_line_count: int


class LineStore:
    """Canonical line chunks per live file id.

    Args:
        cache_text: Cache each file's joined text until the file next changes.
    """

    __slots__ = ("_cache_text", "_chunks", "_text")

    def __init__(self, cache_text: bool = True) -> None:
        self._cache_text = cache_text
        self._chunks: dict[int, list[str]] = {}
        self._text: dict[int, str] = {}

    # ------------------------------------------------------------------ mutation

    def add(self, fid: int, text: str) -> None:
        """Store a new file. ``text`` is normalized. O(L).

        Raises:
            IndexStateError: if ``fid`` is already present.
        """
        if fid in self._chunks:
            raise IndexStateError(f"file id {fid} is already present")
        self._chunks[fid] = to_chunks(text)

    def remove(self, fid: int) -> str:
        """Remove a file and return its (normalized) text. O(L)."""
        chunks = self._get(fid)
        text = self._text.pop(fid, None)
        del self._chunks[fid]
        return text if text is not None else "".join(chunks)

    def replace_lines(
        self, fid: int, start: int, end: int, new_lines: Sequence[str]
    ) -> SpliceResult:
        """Replace lines ``[start, end)`` with ``normalize("".join(new_lines))``.

        The range may widen by one line on each side to keep the chunks canonical (SDLC Edge
        Case 2). The returned windows are computed before the splice, from the effective range.

        Cost: O(k) character work, plus an O(m) pointer shift inside the list when the number
        of lines changes in an m-line file (DESIGN.md §9.3 caveat 1).

        Raises:
            UnknownFileError: if ``fid`` is not live.
            InvalidRangeError: if not ``0 <= start <= end <= line_count(fid)``.
        """
        chunks = self._get(fid)
        n = len(chunks)
        if not 0 <= start <= end <= n:
            raise InvalidRangeError(
                f"invalid line range [{start}, {end}) for file {fid} with {n} lines"
            )
        new_text = normalize("".join(new_lines))
        s2, e2, new_chunks = canonical_splice(chunks, start, end, new_text)
        left, right = boundary_context(chunks, s2, e2)
        old_slice = "".join(chunks[s2:e2])
        chunks[s2:e2] = new_chunks
        self._text.pop(fid, None)
        return SpliceResult(
            start=s2,
            end=e2,
            old_window=left + old_slice + right,
            new_window=left + "".join(new_chunks) + right,
            old_line_count=e2 - s2,
            new_line_count=len(new_chunks),
        )

    def replace_all(self, fid: int, new_text: str) -> str:
        """Replace a file's whole content and return the old (normalized) text. O(L)."""
        old = self.remove(fid)
        self._chunks[fid] = to_chunks(new_text)
        return old

    # ------------------------------------------------------------------ queries

    def text(self, fid: int) -> str:
        """Return the joined, normalized text. O(L) on a cache miss, O(1) on a hit."""
        cached = self._text.get(fid)
        if cached is not None:
            return cached
        text = "".join(self._get(fid))
        if self._cache_text:
            self._text[fid] = text
        return text

    def chunks(self, fid: int) -> Sequence[str]:
        """Return the file's chunks. A read-only view: callers must not mutate it. O(1)."""
        return self._get(fid)

    def line_count(self, fid: int) -> int:
        """Number of lines (chunks). O(1)."""
        return len(self._get(fid))

    def char_count(self, fid: int) -> int:
        """Number of characters. Uses the text cache (O(L) on a miss)."""
        return len(self.text(fid))

    def ids(self) -> list[int]:
        """Live file ids in ascending order. O(F log F) for F live files."""
        return sorted(self._chunks)

    def cached_text_chars(self) -> int:
        """Total characters held in the text cache (memory reporting). O(cached files)."""
        return sum(len(t) for t in self._text.values())

    def __contains__(self, fid: object) -> bool:
        return fid in self._chunks

    def __len__(self) -> int:
        return len(self._chunks)

    # ------------------------------------------------------------------ helpers

    def _get(self, fid: int) -> list[str]:
        try:
            return self._chunks[fid]
        except KeyError:
            raise UnknownFileError(fid) from None
