"""M1: normalization, LF-only canonical line splitting, canonical splice, boundary context.

This module is the single definition of what "a file's text" and "its lines" mean
(DESIGN.md §6 M1). Every engine and the replay workload go through these functions.

Terminology
-----------
* **chunk**: one line *including* its trailing ``"\\n"``. Only the final chunk may lack it.
* **canonical chunks**: ``split_lines_lf(text)``. The text is split on ``"\\n"`` only, there are
  no empty chunks, and ``"".join(chunks) == text``.
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = [
    "boundary_context",
    "canonical_splice",
    "normalize",
    "split_lines_lf",
    "to_chunks",
]


def normalize(text: str) -> str:
    """Convert ``"\\r\\n"`` and lone ``"\\r"`` line endings to ``"\\n"``.

    The engines and queries use this normalization so that results do not depend on the
    operating system's line endings (SDLC Edge Case 7). Cost: O(len(text)).
    """
    if "\r" not in text:
        return text
    return text.replace("\r\n", "\n").replace("\r", "\n")


def split_lines_lf(text: str) -> list[str]:
    """Split ``text`` into canonical chunks, breaking on ``"\\n"`` only.

    Unlike :meth:`str.splitlines`, this does **not** split on ``\\v``, ``\\f``, ``\\x1c``-``\\x1e``,
    ``\\x85``, ``\\u2028`` or ``\\u2029``. Git counts lines by ``"\\n"`` alone, and INV-01 requires
    every non-final chunk to end with ``"\\n"`` (DESIGN.md §14, D1).

    Guarantees: ``"".join(result) == text``, every chunk is non-empty, and every chunk except
    possibly the last ends with ``"\\n"``. Cost: O(len(text)).

    >>> split_lines_lf("a\\n\\nb")
    ['a\\n', '\\n', 'b']
    >>> split_lines_lf("a\\n")
    ['a\\n']
    >>> split_lines_lf("")
    []
    """
    if not text:
        return []
    parts = text.split("\n")
    out = [part + "\n" for part in parts[:-1]]
    if parts[-1]:
        out.append(parts[-1])
    return out


def to_chunks(text: str) -> list[str]:
    """Normalize line endings, then split into canonical chunks. Cost: O(len(text))."""
    return split_lines_lf(normalize(text))


def canonical_splice(
    chunks: Sequence[str], start: int, end: int, new_text: str
) -> tuple[int, int, list[str]]:
    """Compute a splice that replaces ``chunks[start:end]`` with ``new_text`` and stays canonical.

    ``chunks`` must be canonical, and ``new_text`` must already be normalized (see
    :func:`normalize`). The range may be widened by at most one line on each side (SDLC Edge
    Case 2, DESIGN.md §6 M1):

    1. **Left merge.** If the chunk before ``start`` lacks ``"\\n"`` (so it is the final chunk and
       ``start == end == len(chunks)``) and ``new_text`` is non-empty, prepend that chunk to
       ``new_text`` and move ``start`` back by one.
    2. **Right merge.** If ``end < len(chunks)`` and ``new_text`` is non-empty but does not end
       with ``"\\n"``, append ``chunks[end]`` to ``new_text`` and move ``end`` forward by one.

    Returns ``(start', end', new_chunks)``. **Postcondition:** the list
    ``chunks[:start'] + new_chunks + chunks[end':]`` is exactly
    ``split_lines_lf(prefix + new_text + suffix)``, where ``prefix = "".join(chunks[:start])``
    and ``suffix = "".join(chunks[end:])`` use the *original* range.

    Cost: O(len(new_text) + length of at most two neighbouring lines).

    Raises:
        ValueError: if the range does not satisfy ``0 <= start <= end <= len(chunks)``.
    """
    n = len(chunks)
    if not 0 <= start <= end <= n:
        raise ValueError(f"invalid line range [{start}, {end}) for a file with {n} lines")

    if new_text and start > 0 and not chunks[start - 1].endswith("\n"):
        start -= 1
        new_text = chunks[start] + new_text
    if new_text and end < n and not new_text.endswith("\n"):
        new_text = new_text + chunks[end]
        end += 1
    return start, end, split_lines_lf(new_text)


def boundary_context(chunks: Sequence[str], start: int, end: int) -> tuple[str, str]:
    """Return up to 2 characters immediately before and after the line range ``[start, end)``.

    ``left`` is the last ≤ 2 characters of ``"".join(chunks[:start])``, and ``right`` is the
    first ≤ 2 characters of ``"".join(chunks[end:])``. Canonical chunks are never empty, so at
    most 2 chunks are inspected on each side, even across blank lines (SDLC Edge Case 1).
    Cost: O(1) chunks.

    These contexts make the edit window exact. For text ``P + X + S`` with ``l = P[-2:]`` and
    ``r = S[:2]``, every trigram not lying wholly inside ``P`` or wholly inside ``S`` lies inside
    ``l + X + r`` (DESIGN.md §6 M1, boundary-window lemma).

    Raises:
        ValueError: if the range does not satisfy ``0 <= start <= end <= len(chunks)``.
    """
    n = len(chunks)
    if not 0 <= start <= end <= n:
        raise ValueError(f"invalid line range [{start}, {end}) for a file with {n} lines")

    left_parts: list[str] = []
    collected = 0
    idx = start - 1
    while idx >= 0 and collected < 2:
        left_parts.append(chunks[idx])
        collected += len(chunks[idx])
        idx -= 1
    left = "".join(reversed(left_parts))[-2:]

    right_parts: list[str] = []
    collected = 0
    idx = end
    while idx < n and collected < 2:
        right_parts.append(chunks[idx])
        collected += len(chunks[idx])
        idx += 1
    right = "".join(right_parts)[:2]

    return left, right
