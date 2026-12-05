"""Oracle-specific tests (DESIGN.md §6 M5)."""

from __future__ import annotations

import pytest

from trigram_delta.core.config import IndexConfig
from trigram_delta.core.errors import InvariantViolation
from trigram_delta.engines.oracle import BruteForceOracle


def test_oracle_never_indexes_or_compacts() -> None:
    oracle = BruteForceOracle(IndexConfig(tau=0.05, min_compact_entries=1))
    oracle.bulk_load(["abc def", "ghi"])
    for i in range(50):
        oracle.add_file(f"file {i}")
    oracle.compact()
    assert oracle.main_entries == 0
    assert oracle.buffer_entries == 0
    assert oracle.stats.compactions == 0
    assert oracle.stats.chars_tokenized == 0


def test_oracle_scans_every_live_file() -> None:
    oracle = BruteForceOracle()
    oracle.bulk_load(["a", "b", "c"])
    oracle.query("abc")
    assert oracle.stats.candidates_verified == 3


@pytest.mark.parametrize("cache_text", [True, False])
def test_oracle_cache_setting(cache_text: bool) -> None:
    oracle = BruteForceOracle(IndexConfig(cache_text=cache_text))
    oracle.bulk_load(["hello world\n"])
    oracle.update_lines(0, 0, 1, ["goodbye world\n"])
    assert oracle.query("goodbye") == {0}
    assert oracle.query("hello") == set()


def test_audit_detects_corrupted_chunks() -> None:
    oracle = BruteForceOracle()
    oracle.bulk_load(["a\nb\n"])
    oracle._store._chunks[0][0] = "a"  # break INV-01 on purpose: non-final chunk without LF
    with pytest.raises(InvariantViolation, match="INV-01"):
        oracle.audit()


def test_audit_detects_stale_cache() -> None:
    oracle = BruteForceOracle()
    oracle.bulk_load(["abc\n"])
    oracle.file_text(0)  # fill the cache
    oracle._store._chunks[0][0] = "xyz\n"  # mutate behind the cache's back
    with pytest.raises(InvariantViolation, match="stale"):
        oracle.audit()
