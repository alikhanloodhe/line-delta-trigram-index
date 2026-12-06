"""Git-history replay workload (DESIGN.md §6 M9)."""

from __future__ import annotations

from trigram_delta.replay.diff_parser import DiffParseError, FilePatch, Hunk, parse_diff
from trigram_delta.replay.events import (
    CommitStart,
    EventBuilder,
    FileAdded,
    FileDeleted,
    FileModified,
    ReplayDivergenceError,
    ReplayEvent,
)
from trigram_delta.replay.filters import (
    DEFAULT_MAX_FILE_BYTES,
    FilterStats,
    ReplayFilter,
    has_lone_cr,
    has_lone_cr_bytes,
    is_binary_bytes,
)
from trigram_delta.replay.git_source import GitError, GitRepo
from trigram_delta.replay.replayer import EventRecord, Replayer, ReplayMode

__all__ = [
    "DEFAULT_MAX_FILE_BYTES",
    "CommitStart",
    "DiffParseError",
    "EventBuilder",
    "EventRecord",
    "FileAdded",
    "FileDeleted",
    "FileModified",
    "FilePatch",
    "FilterStats",
    "GitError",
    "GitRepo",
    "Hunk",
    "ReplayDivergenceError",
    "ReplayEvent",
    "ReplayFilter",
    "ReplayMode",
    "Replayer",
    "has_lone_cr",
    "has_lone_cr_bytes",
    "is_binary_bytes",
    "parse_diff",
]
