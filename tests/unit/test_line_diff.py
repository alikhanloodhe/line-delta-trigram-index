"""Unit and property tests for M8 ``diffing/line_diff.py`` (DESIGN.md §6 M8, §10.1)."""

from __future__ import annotations

import doctest
import random

import pytest

import trigram_delta.diffing.line_diff as line_diff_mod
from trigram_delta.core.text import canonical_splice, split_lines_lf
from trigram_delta.diffing import trim_common

# Small alphabet so that repeated lines, blank lines and missing final LFs are common.
_ALPHABET = ["a", "b", "x", " ", "\n", "\n", "\n", "\x0b", "\u2028"]


def _random_text(rng: random.Random, max_len: int = 20) -> str:
    return "".join(rng.choice(_ALPHABET) for _ in range(rng.randint(0, max_len)))


def _mutate(rng: random.Random, chunks: list[str]) -> list[str]:
    """Replace a random line range with random text, so old and new usually share lines."""
    s = rng.randint(0, len(chunks))
    e = rng.randint(s, len(chunks))
    return split_lines_lf("".join(chunks[:s]) + _random_text(rng, 8) + "".join(chunks[e:]))


def test_doctests() -> None:
    result = doctest.testmod(line_diff_mod)
    assert result.failed == 0


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ([], [], (0, 0, [])),
        (["a\n"], ["a\n"], (1, 1, [])),
        ([], ["a\n", "b"], (0, 0, ["a\n", "b"])),  # empty file filled
        (["a\n", "b"], [], (0, 2, [])),  # file emptied
        (["a\n", "b\n", "c\n"], ["a\n", "B\n", "c\n"], (1, 2, ["B\n"])),  # replace
        (["a\n", "c\n"], ["a\n", "b\n", "c\n"], (1, 1, ["b\n"])),  # pure insert
        (["a\n", "b\n", "c\n"], ["a\n", "c\n"], (1, 2, [])),  # pure delete
        (["a\n", "b"], ["a\n", "b\n"], (1, 2, ["b\n"])),  # final LF added
        (["a\n", "b\n"], ["a\n", "b"], (1, 2, ["b"])),  # final LF removed
        (
            ["x\n", "a\n", "b\n", "y\n"],
            ["X\n", "a\n", "b\n", "Y\n"],
            (0, 4, ["X\n", "a\n", "b\n", "Y\n"]),
        ),
    ],
)
def test_trim_common_examples(
    old: list[str], new: list[str], expected: tuple[int, int, list[str]]
) -> None:
    assert trim_common(old, new) == expected


def test_suffix_does_not_overlap_prefix() -> None:
    """Repeated lines: the prefix is taken first, and the suffix cannot reuse those lines."""
    assert trim_common(["a\n"] * 2, ["a\n"] * 3) == (2, 2, ["a\n"])
    assert trim_common(["a\n"] * 3, ["a\n"] * 2) == (2, 3, [])
    assert trim_common(["a\n", "b\n", "a\n"], ["a\n"]) == (1, 3, [])


def test_several_regions_become_one_span() -> None:
    """Two separate edits give one conservative span covering both (DESIGN.md §6 M8)."""
    old = [f"line {i}\n" for i in range(10)]
    new = list(old)
    new[2] = "changed 2\n"
    new[7] = "changed 7\n"
    assert trim_common(old, new) == (2, 8, new[2:8])


def test_accepts_any_sequence() -> None:
    assert trim_common(("a\n", "b\n"), ("a\n", "c\n")) == (1, 2, ["c\n"])


def test_trim_common_properties() -> None:
    """Reconstruction, maximal prefix/suffix, and splice canonicality (seeded, 2,000 cases)."""
    rng = random.Random(42)
    for case in range(2000):
        old = split_lines_lf(_random_text(rng))
        new = _mutate(rng, old) if rng.random() < 0.8 else split_lines_lf(_random_text(rng))
        start, end, middle = trim_common(old, new)
        msg = f"case={case} old={old!r} new={new!r}"

        # Postcondition: old[:start] + middle + old[end:] == new, with 0 <= start <= end.
        assert 0 <= start <= end <= len(old), msg
        assert old[:start] + middle + old[end:] == new, msg

        # The prefix is maximal, and the suffix is maximal given the prefix.
        suffix = len(old) - end
        assert start == len(old) or start == len(new) or old[start] != new[start], msg
        assert start + suffix == min(len(old), len(new)) or (
            old[len(old) - 1 - suffix] != new[len(new) - 1 - suffix]
        ), msg

        # Canonical inputs need no widening when the result is spliced in (DESIGN.md §6 M8).
        s2, e2, spliced = canonical_splice(old, start, end, "".join(middle))
        assert (s2, e2, spliced) == (start, end, middle), msg


def test_identical_inputs_give_empty_change() -> None:
    rng = random.Random(3)
    for _ in range(200):
        chunks = split_lines_lf(_random_text(rng))
        assert trim_common(chunks, list(chunks)) == (len(chunks), len(chunks), [])
