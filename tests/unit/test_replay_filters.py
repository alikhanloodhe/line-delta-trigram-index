"""Unit tests for M9d ``replay/filters.py`` (DESIGN.md §6 M9d)."""

from __future__ import annotations

import pytest

from trigram_delta.replay.filters import (
    DEFAULT_MAX_FILE_BYTES,
    FilterStats,
    ReplayFilter,
    has_lone_cr,
    has_lone_cr_bytes,
    is_binary_bytes,
)


def test_default_max_file_bytes() -> None:
    assert DEFAULT_MAX_FILE_BYTES == 1_048_576


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", False),
        ("hello\nworld\n", False),
        ("hello\r\nworld\r\n", False),
        ("\r\n", False),
        ("a\rb", True),
        ("\ra", True),
        ("a\r", True),
        ("a\r\r\nb", True),
        ("a\r\n\r", True),
        ("\r\n\r\n", False),
    ],
)
def test_has_lone_cr_and_bytes(text: str, expected: bool) -> None:
    assert has_lone_cr(text) is expected
    assert has_lone_cr_bytes(text.encode("utf-8")) is expected


def test_is_binary_bytes() -> None:
    assert is_binary_bytes(b"") is False
    assert is_binary_bytes(b"hello\nworld") is False
    assert is_binary_bytes(b"abc\x00def") is True
    assert is_binary_bytes(b"\x00") is True


def test_extension_allowlist_normalization() -> None:
    flt = ReplayFilter(extensions=["py", ".C", "H"])
    assert flt.path_allowed("src/main.py") is True
    assert flt.path_allowed("src/MAIN.PY") is True
    assert flt.path_allowed("include/a.h") is True
    assert flt.path_allowed("src/a.c") is True
    assert flt.path_allowed("README.md") is False
    assert flt.path_allowed(".gitignore") is False

    flt_all = ReplayFilter(extensions=None)
    assert flt_all.path_allowed("README.md") is True
    assert flt_all.path_allowed("Makefile") is True


def test_invalid_filter_args() -> None:
    with pytest.raises(ValueError):
        ReplayFilter(max_file_bytes=-1)
    with pytest.raises(ValueError):
        ReplayFilter(extensions=[""])
    with pytest.raises(ValueError):
        ReplayFilter(extensions=["."])


def test_size_boundary_and_check_blob() -> None:
    flt = ReplayFilter(extensions=[".py"], max_file_bytes=8)
    assert flt.check_blob("a.md", b"x = 1\n") == (None, "extension")
    assert flt.check_blob("a.py", b"12345678") == ("12345678", None)
    assert flt.check_blob("a.py", b"123456789") == (None, "too_large")
    assert flt.check_blob("a.py", b"a\x00b") == (None, "binary")
    assert flt.check_blob("a.py", b"a\rb") == (None, "lone_cr")
    assert flt.check_blob("a.py", b"a\r\nb\r\n") == ("a\nb\n", None)
    # Invalid UTF-8 bytes are decoded cleanly with U+FFFD replacement.
    assert flt.check_blob("a.py", b"x = \xff\n") == ("x = \ufffd\n", None)


def test_check_text_utf8_byte_size_and_policies() -> None:
    flt = ReplayFilter(extensions=[".py"], max_file_bytes=5)
    # 'é' is 2 bytes in UTF-8, so "ééé" is 6 bytes > 5.
    assert flt.check_text("a.py", "ééé") == "too_large"
    assert flt.check_text("a.py", "éé") is None
    assert flt.check_text("a.py", "ab\x00c") == "binary"
    assert flt.check_text("a.py", "ab\rc") == "lone_cr"
    assert flt.check_text("a.md", "ok") == "extension"


def test_filter_stats_accounting() -> None:
    stats = FilterStats(
        extension=3,
        too_large=2,
        binary=1,
        lone_cr=4,
        quoted_path=1,
        untracked_skip=5,
        lone_cr_evictions=2,
        size_evictions=1,
    )
    # Evictions are subsets of lone_cr and too_large, so total_excluded does not double-count.
    assert stats.total_excluded() == 16
    d = stats.as_dict()
    assert d["lone_cr_evictions"] == 2
    assert d["size_evictions"] == 1
