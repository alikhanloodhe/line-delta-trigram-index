"""Unit and property tests for M1 ``core/text.py`` (DESIGN.md §6 M1, §10.1)."""

from __future__ import annotations

import doctest
import random

import pytest

import trigram_delta.core.text as text_mod
from trigram_delta.core.text import (
    boundary_context,
    canonical_splice,
    normalize,
    split_lines_lf,
    to_chunks,
)
from trigram_delta.core.trigrams import count_trigrams

# Small alphabet so that blank lines, missing final LFs and non-LF separators are common.
_ALPHABET = ["a", "b", "x", " ", ":", "\n", "\n", "\n", "\x0b", "\u2028", "é"]


def _random_text(rng: random.Random, max_len: int = 12) -> str:
    return "".join(rng.choice(_ALPHABET) for _ in range(rng.randint(0, max_len)))


def _is_canonical(chunks: list[str]) -> bool:
    return chunks == split_lines_lf("".join(chunks))


def test_doctests() -> None:
    result = doctest.testmod(text_mod)
    assert result.failed == 0


# --------------------------------------------------------------------------- normalize


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", ""),
        ("abc", "abc"),
        ("a\r\nb", "a\nb"),
        ("a\rb", "a\nb"),
        ("a\r\r\nb", "a\n\nb"),
        ("def f():\r\n  pass\r\n", "def f():\n  pass\n"),
        ("\r", "\n"),
    ],
)
def test_normalize(raw: str, expected: str) -> None:
    assert normalize(raw) == expected


def test_normalize_is_idempotent() -> None:
    rng = random.Random(7)
    for _ in range(500):
        raw = "".join(rng.choice(["a", "\r", "\n", "\r\n"]) for _ in range(rng.randint(0, 10)))
        once = normalize(raw)
        assert "\r" not in once
        assert normalize(once) == once


# --------------------------------------------------------------------------- split_lines_lf


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", []),
        ("a", ["a"]),
        ("a\n", ["a\n"]),
        ("\n", ["\n"]),
        ("\n\n", ["\n", "\n"]),
        ("a\n\nb", ["a\n", "\n", "b"]),
        ("a\nb\n", ["a\n", "b\n"]),
    ],
)
def test_split_lines_lf(text: str, expected: list[str]) -> None:
    assert split_lines_lf(text) == expected


@pytest.mark.parametrize(
    "sep", ["\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"]
)
def test_split_lines_lf_ignores_non_lf_separators(sep: str) -> None:
    """TC-13 (unit level): only '\\n' breaks lines, unlike str.splitlines."""
    text = f"a{sep}b\nc"
    assert split_lines_lf(text) == [f"a{sep}b\n", "c"]
    assert len(text.splitlines()) == 3  # documents why splitlines is banned


def test_split_lines_lf_properties() -> None:
    rng = random.Random(11)
    for _ in range(2000):
        text = _random_text(rng, 20)
        chunks = split_lines_lf(text)
        assert "".join(chunks) == text
        assert all(chunks)
        assert all(c.endswith("\n") for c in chunks[:-1])
        assert all("\n" not in c[:-1] for c in chunks)
        assert len(chunks) == text.count("\n") + (0 if text == "" or text.endswith("\n") else 1)


def test_to_chunks_normalizes() -> None:
    assert to_chunks("a\r\nb\rc") == ["a\n", "b\n", "c"]


# --------------------------------------------------------------------------- canonical_splice


def test_splice_simple_replace() -> None:
    chunks = ["a\n", "b\n", "c\n"]
    assert canonical_splice(chunks, 1, 2, "B\n") == (1, 2, ["B\n"])


def test_splice_pure_insert_and_delete() -> None:
    chunks = ["a\n", "b\n"]
    assert canonical_splice(chunks, 1, 1, "x\ny\n") == (1, 1, ["x\n", "y\n"])
    assert canonical_splice(chunks, 0, 1, "") == (0, 1, [])
    assert canonical_splice(chunks, 0, 2, "") == (0, 2, [])


def test_splice_right_merge_missing_lf_mid_file() -> None:
    """TC-05 (unit level): 'abc' without LF inserted before 'def\\n' merges into 'abcdef\\n'."""
    chunks = ["x\n", "def\n"]
    assert canonical_splice(chunks, 1, 1, "abc") == (1, 2, ["abcdef\n"])


def test_splice_left_merge_append_after_final_line_without_lf() -> None:
    chunks = ["a\n", "b"]
    assert canonical_splice(chunks, 2, 2, "c\n") == (1, 2, ["bc\n"])
    assert canonical_splice(chunks, 2, 2, "") == (2, 2, [])


def test_splice_new_final_line_without_lf_is_allowed() -> None:
    chunks = ["a\n", "b\n"]
    assert canonical_splice(chunks, 2, 2, "c") == (2, 2, ["c"])
    assert canonical_splice(chunks, 1, 2, "z") == (1, 2, ["z"])


def test_splice_empty_file() -> None:
    assert canonical_splice([], 0, 0, "") == (0, 0, [])
    assert canonical_splice([], 0, 0, "ab") == (0, 0, ["ab"])


@pytest.mark.parametrize(("start", "end"), [(-1, 0), (2, 1), (0, 4), (4, 4)])
def test_splice_rejects_invalid_range(start: int, end: int) -> None:
    with pytest.raises(ValueError):
        canonical_splice(["a\n", "b\n", "c"], start, end, "x")


def _random_case(rng: random.Random) -> tuple[list[str], int, int, str]:
    chunks = split_lines_lf(_random_text(rng, 30))
    n = len(chunks)
    start = rng.randint(0, n)
    end = rng.randint(start, n)
    new_text = _random_text(rng, 10)
    return chunks, start, end, new_text


def test_splice_postcondition_property() -> None:
    """DoD for S1: seeded 2,000-case property test of the canonical-splice postcondition."""
    rng = random.Random(42)
    for case in range(2000):
        chunks, start, end, new_text = _random_case(rng)
        s2, e2, new_chunks = canonical_splice(chunks, start, end, new_text)

        expected_text = "".join(chunks[:start]) + new_text + "".join(chunks[end:])
        result = chunks[:s2] + new_chunks + chunks[e2:]

        ctx = f"case={case} chunks={chunks!r} range=[{start},{end}) new={new_text!r}"
        assert result == split_lines_lf(expected_text), ctx
        assert _is_canonical(result), ctx
        assert 0 <= s2 <= start and start - s2 <= 1, ctx
        assert end <= e2 <= len(chunks) and e2 - end <= 1, ctx


# --------------------------------------------------------------------------- boundary_context


def test_boundary_context_basic() -> None:
    chunks = ["def f():\n", "  return a\n", "  return b\n"]
    assert boundary_context(chunks, 1, 2) == (":\n", "  ")


def test_boundary_context_spans_blank_lines() -> None:
    """TC-04 (unit level): two blank lines before the edit give a two-chunk left context."""
    chunks = ["a\n", "\n", "\n", "x\n"]
    assert boundary_context(chunks, 3, 4) == ("\n\n", "")


def test_boundary_context_file_edges() -> None:
    chunks = ["ab\n", "c"]
    assert boundary_context(chunks, 0, 0) == ("", "ab")
    assert boundary_context(chunks, 2, 2) == ("\nc", "")
    assert boundary_context(chunks, 0, 2) == ("", "")
    assert boundary_context([], 0, 0) == ("", "")
    assert boundary_context(["\n", "c"], 1, 1) == ("\n", "c")


def test_boundary_context_rejects_invalid_range() -> None:
    with pytest.raises(ValueError):
        boundary_context(["a\n"], 1, 0)


def test_boundary_context_matches_naive_definition() -> None:
    rng = random.Random(5)
    for _ in range(2000):
        chunks = split_lines_lf(_random_text(rng, 25))
        start = rng.randint(0, len(chunks))
        end = rng.randint(start, len(chunks))
        left, right = boundary_context(chunks, start, end)
        assert left == "".join(chunks[:start])[-2:]
        assert right == "".join(chunks[end:])[:2]


def test_boundary_window_lemma_property() -> None:
    """The edit window (2-char contexts + slice) captures the exact trigram multiset delta."""
    rng = random.Random(42)
    for case in range(2000):
        chunks, start, end, new_text = _random_case(rng)
        s2, e2, new_chunks = canonical_splice(chunks, start, end, new_text)
        left, right = boundary_context(chunks, s2, e2)

        old_full = "".join(chunks)
        new_full = "".join(chunks[:s2] + new_chunks + chunks[e2:])
        old_window = left + "".join(chunks[s2:e2]) + right
        new_window = left + "".join(new_chunks) + right

        full_delta = count_trigrams(new_full)
        full_delta.subtract(count_trigrams(old_full))
        window_delta = count_trigrams(new_window)
        window_delta.subtract(count_trigrams(old_window))

        ctx = f"case={case} chunks={chunks!r} range=[{start},{end}) new={new_text!r}"
        assert {g: c for g, c in full_delta.items() if c} == {
            g: c for g, c in window_delta.items() if c
        }, ctx
