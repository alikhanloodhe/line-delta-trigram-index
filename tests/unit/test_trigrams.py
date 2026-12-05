"""Unit tests for M2 ``core/trigrams.py`` (DESIGN.md §6 M2, §10.1)."""

from __future__ import annotations

import doctest
import random
from collections import Counter

import pytest

import trigram_delta.core.trigrams as trigrams_mod
from trigram_delta.core.trigrams import count_trigrams, query_trigrams, trigram_set


def test_doctests() -> None:
    result = doctest.testmod(trigrams_mod)
    assert result.failed == 0


@pytest.mark.parametrize("text", ["", "a", "ab"])
def test_short_text_has_no_trigrams(text: str) -> None:
    assert count_trigrams(text) == Counter()
    assert trigram_set(text) == set()
    assert query_trigrams(text) == []


def test_count_trigrams_counts_duplicates() -> None:
    counts = count_trigrams("return x\nreturn y")
    assert counts["ret"] == 2
    assert counts["urn"] == 2
    assert counts["n x"] == 1
    assert counts["x\nr"] == 1  # cross-line trigram
    assert sum(counts.values()) == len("return x\nreturn y") - 2


def test_count_trigrams_overlapping() -> None:
    assert count_trigrams("aaaaa") == Counter({"aaa": 3})


def test_trigrams_are_code_points() -> None:
    assert count_trigrams("é\u2028x") == Counter({"é\u2028x": 1})


def test_query_trigrams_distinct_in_first_occurrence_order() -> None:
    assert query_trigrams("abcabc") == ["abc", "bca", "cab"]
    assert query_trigrams("foo:\n  ") == ["foo", "oo:", "o:\n", ":\n ", "\n  "]


def test_functions_agree_with_naive_reference() -> None:
    rng = random.Random(42)
    for _ in range(1000):
        text = "".join(rng.choice("ab \n:") for _ in range(rng.randint(0, 30)))
        naive = [text[i : i + 3] for i in range(len(text) - 2)]
        assert count_trigrams(text) == Counter(naive)
        assert trigram_set(text) == set(naive)
        assert query_trigrams(text) == list(dict.fromkeys(naive))
        assert set(query_trigrams(text)) == trigram_set(text)
