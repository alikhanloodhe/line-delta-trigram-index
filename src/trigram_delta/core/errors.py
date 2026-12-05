"""M4: exception hierarchy (DESIGN.md §6 M4).

Every error raised by the library derives from :class:`TrigramIndexError`. The subclasses also
derive from the matching built-in exception, so callers can catch either one.
"""

from __future__ import annotations

__all__ = [
    "IndexStateError",
    "InvalidRangeError",
    "InvariantViolation",
    "TrigramIndexError",
    "UnknownFileError",
]


class TrigramIndexError(Exception):
    """Base class for all errors raised by ``trigram_delta``."""


class UnknownFileError(TrigramIndexError, KeyError):
    """A file id that is not live (never added, or already deleted)."""

    def __init__(self, fid: int) -> None:
        super().__init__(fid)
        self.fid = fid

    def __str__(self) -> str:  # KeyError would otherwise print only repr(fid)
        return f"unknown file id: {self.fid}"


class InvalidRangeError(TrigramIndexError, ValueError):
    """A line range that does not satisfy ``0 <= start <= end <= line_count``."""


class IndexStateError(TrigramIndexError):
    """An operation that is not allowed in the index's current state.

    Examples: ``bulk_load`` on a non-fresh index, or adding a file id that already exists.
    """


class InvariantViolation(TrigramIndexError, AssertionError):
    """Raised by ``audit()`` when a formal invariant (INV-01..INV-06, DESIGN.md §8) fails."""
