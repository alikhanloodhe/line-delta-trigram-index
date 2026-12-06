"""M9d: path, size, binary and lone-CR filters for Git replay (DESIGN.md §6 M9d)."""

from __future__ import annotations

import posixpath
from collections.abc import Collection
from dataclasses import asdict, dataclass
from typing import Literal

from trigram_delta.core.text import normalize

__all__ = [
    "DEFAULT_MAX_FILE_BYTES",
    "FilterStats",
    "RejectionReason",
    "ReplayFilter",
    "has_lone_cr",
    "has_lone_cr_bytes",
    "is_binary_bytes",
]

DEFAULT_MAX_FILE_BYTES: int = 1_048_576  # 1 MiB (DESIGN.md §6 M9d, §16 R-07)

RejectionReason = Literal["extension", "too_large", "binary", "lone_cr"]


@dataclass(slots=True)
class FilterStats:
    """Exact counts of files and edits skipped or evicted by :class:`ReplayFilter`.

    ``lone_cr_evictions`` and ``size_evictions`` track mid-history evictions of previously
    tracked files and are also included in ``lone_cr`` and ``too_large`` respectively.
    """

    extension: int = 0
    too_large: int = 0
    binary: int = 0
    lone_cr: int = 0
    quoted_path: int = 0
    untracked_skip: int = 0
    lone_cr_evictions: int = 0
    size_evictions: int = 0

    def total_excluded(self) -> int:
        """Total exclusion events across all categories without double-counting evictions. O(1)."""
        return (
            self.extension
            + self.too_large
            + self.binary
            + self.lone_cr
            + self.quoted_path
            + self.untracked_skip
        )

    def as_dict(self) -> dict[str, int]:
        """Return a plain dict snapshot of all filter counters. O(1)."""
        return asdict(self)


def has_lone_cr(text: str) -> bool:
    """Return True iff ``text`` contains a ``"\\r"`` not immediately followed by ``"\\n"``.

    Normalization turns lone ``"\\r"`` into ``"\\n"``, which would change line counts and shift
    Git hunk coordinates (DESIGN.md §6 M9d). Cost: O(len(text)).
    """
    if "\r" not in text:
        return False
    return "\r" in text.replace("\r\n", "")


def has_lone_cr_bytes(data: bytes) -> bool:
    """Return True iff raw ``data`` contains ``0x0D`` not immediately followed by ``0x0A``.

    Because UTF-8 multi-byte sequences never emit ASCII bytes ``0x0D`` or ``0x0A``, checking raw
    bytes is equivalent to checking decoded text. Cost: O(len(data)).
    """
    if b"\r" not in data:
        return False
    return b"\r" in data.replace(b"\r\n", b"")


def is_binary_bytes(data: bytes) -> bool:
    """Return True iff ``data`` contains a NUL byte (``0x00``). Cost: O(len(data))."""
    return b"\x00" in data


class ReplayFilter:
    """Policy deciding which files and edits enter the replayed trigram index.

    Args:
        extensions: Optional allowlist of file extensions (e.g. ``[".py"]`` or ``["c", "h"]``).
            Normalized to lowercase with a leading dot. ``None`` allows all extensions.
        max_file_bytes: Maximum UTF-8 / raw byte size allowed per file (default 1 MiB).
    """

    def __init__(
        self,
        extensions: Collection[str] | None = None,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    ) -> None:
        if max_file_bytes < 0:
            raise ValueError(f"max_file_bytes must be >= 0, got {max_file_bytes}")
        self.max_file_bytes = max_file_bytes
        if extensions is None:
            self.extensions: frozenset[str] | None = None
        else:
            normalized: set[str] = set()
            for ext in extensions:
                low = ext.lower()
                if not low or low == ".":
                    raise ValueError(f"invalid file extension in allowlist: {ext!r}")
                normalized.add(low if low.startswith(".") else f".{low}")
            self.extensions = frozenset(normalized)

    def path_allowed(self, path: str) -> bool:
        """Return True iff ``path`` matches the extension allowlist. O(len(path))."""
        if self.extensions is None:
            return True
        _, ext = posixpath.splitext(path)
        return ext.lower() in self.extensions

    def check_blob(self, path: str, data: bytes) -> tuple[str | None, RejectionReason | None]:
        """Validate a raw Git blob against extension, size, binary, and lone-CR rules.

        Returns ``(normalized_text, None)`` on acceptance, or ``(None, reason)`` on rejection.
        Cost: O(len(data)).
        """
        if not self.path_allowed(path):
            return None, "extension"
        if len(data) > self.max_file_bytes:
            return None, "too_large"
        if is_binary_bytes(data):
            return None, "binary"
        if has_lone_cr_bytes(data):
            return None, "lone_cr"
        decoded = data.decode("utf-8", errors="replace")
        return normalize(decoded), None

    def check_text(self, path: str, raw_text: str) -> RejectionReason | None:
        """Validate un-normalized text (from parsed diff lines) against all filter rules.

        Returns ``None`` if accepted, or the rejection reason string. Cost: O(len(raw_text)).
        """
        if not self.path_allowed(path):
            return "extension"
        if len(raw_text.encode("utf-8", errors="replace")) > self.max_file_bytes:
            return "too_large"
        if "\x00" in raw_text:
            return "binary"
        if has_lone_cr(raw_text):
            return "lone_cr"
        return None
