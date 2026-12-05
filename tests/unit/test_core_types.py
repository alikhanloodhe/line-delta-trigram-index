"""Unit tests for M4 config, stats, errors and protocol (DESIGN.md §6 M4)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

import pytest

from trigram_delta.core import (
    CompactionHook,
    IndexConfig,
    IndexStateError,
    IndexStats,
    InvalidRangeError,
    InvariantViolation,
    TrigramIndex,
    TrigramIndexError,
    UnknownFileError,
)

# --------------------------------------------------------------------------- IndexConfig


def test_config_defaults() -> None:
    cfg = IndexConfig()
    assert cfg.tau == 0.10
    assert cfg.min_compact_entries == 64
    assert cfg.auto_compact is True
    assert cfg.cache_text is True


@pytest.mark.parametrize("tau", [0, 1, -0.1, 1.5])
def test_config_rejects_bad_tau(tau: float) -> None:
    with pytest.raises(ValueError):
        IndexConfig(tau=tau)


def test_config_rejects_bad_types() -> None:
    with pytest.raises(TypeError):
        IndexConfig(tau="0.1")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        IndexConfig(min_compact_entries=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        IndexConfig(min_compact_entries=0)


def test_config_is_frozen_and_comparable() -> None:
    cfg = IndexConfig(tau=0.05)
    with pytest.raises(AttributeError):
        cfg.tau = 0.2  # type: ignore[misc]
    assert cfg == IndexConfig(tau=0.05)
    assert "_tau_num" not in repr(cfg)


@pytest.mark.parametrize(
    ("tau", "floor", "main", "expected"),
    [
        (0.10, 1, 30, 3),  # float math would give ceil(3.0000000000000004) == 4
        (0.10, 1, 31, 4),
        (0.10, 64, 30, 64),  # the floor dominates on small indexes
        (0.10, 64, 1000, 100),
        (0.05, 1, 0, 1),
        (0.02, 8, 1_000_000, 20_000),
        (0.20, 1, 7, 2),
    ],
)
def test_compaction_threshold_exact(tau: float, floor: int, main: int, expected: int) -> None:
    assert IndexConfig(tau=tau, min_compact_entries=floor).compaction_threshold(main) == expected


def test_should_compact() -> None:
    cfg = IndexConfig(tau=0.1, min_compact_entries=10)
    assert not cfg.should_compact(0, 0)
    assert not cfg.should_compact(9, 50)
    assert cfg.should_compact(10, 50)
    assert not cfg.should_compact(10, 200)  # threshold 20
    assert cfg.should_compact(20, 200)
    off = IndexConfig(tau=0.1, min_compact_entries=10, auto_compact=False)
    assert not off.should_compact(10_000, 0)


# --------------------------------------------------------------------------- IndexStats


def test_stats_record_compaction_and_peak() -> None:
    stats = IndexStats()
    stats.record_compaction(50)
    stats.record_compaction(20)
    assert stats.compactions == 2
    assert stats.compaction_ns_total == 70
    assert stats.compaction_ns_max == 50
    assert stats.last_compaction_ns == 20
    stats.observe_buffer(5)
    stats.observe_buffer(3)
    assert stats.peak_buffer_entries == 5


def test_stats_as_dict() -> None:
    stats = IndexStats(adds=2)
    snap = stats.as_dict()
    assert snap["adds"] == 2
    assert all(v == 0 for k, v in snap.items() if k != "adds")
    stats.adds += 1
    assert snap["adds"] == 2  # a snapshot, not a live view


# --------------------------------------------------------------------------- errors


def test_error_hierarchy() -> None:
    assert issubclass(UnknownFileError, TrigramIndexError)
    assert issubclass(UnknownFileError, KeyError)
    assert issubclass(InvalidRangeError, TrigramIndexError)
    assert issubclass(InvalidRangeError, ValueError)
    assert issubclass(IndexStateError, TrigramIndexError)
    assert issubclass(InvariantViolation, TrigramIndexError)
    assert issubclass(InvariantViolation, AssertionError)
    err = UnknownFileError(4)
    assert err.fid == 4
    assert str(err) == "unknown file id: 4"


# --------------------------------------------------------------------------- protocol


class _MinimalEngine:
    """Smallest possible conforming class, used to check the protocol shape."""

    name: ClassVar[str] = "minimal"

    def __init__(self) -> None:
        self.config = IndexConfig()
        self.stats = IndexStats()
        self.before_compact: CompactionHook | None = None

    def bulk_load(self, texts: Sequence[str]) -> list[int]:
        return []

    def add_file(self, text: str) -> int:
        return 0

    def delete_file(self, fid: int) -> None:
        pass

    def update_lines(self, fid: int, start: int, end: int, new_lines: Sequence[str]) -> None:
        pass

    def update_file_full(self, fid: int, new_text: str) -> None:
        pass

    def compact(self) -> None:
        pass

    def query(self, pattern: str) -> set[int]:
        return set()

    def file_text(self, fid: int) -> str:
        return ""

    def file_ids(self) -> list[int]:
        return []

    def line_count(self, fid: int) -> int:
        return 0

    @property
    def main_entries(self) -> int:
        return 0

    @property
    def buffer_entries(self) -> int:
        return 0

    def audit(self) -> None:
        pass


def test_protocol_runtime_check() -> None:
    engine: TrigramIndex = _MinimalEngine()  # also checked statically by mypy
    assert isinstance(engine, TrigramIndex)
    assert not isinstance(object(), TrigramIndex)
