"""M2: trigram counting and extraction over normalized text.

A trigram is any 3 consecutive characters (Unicode code points) of the **normalized** text
(see :func:`trigram_delta.core.text.normalize`). Trigrams may contain ``"\\n"``. Text shorter
than 3 characters has no trigrams. These functions do not normalize; callers pass text that is
already normalized (DESIGN.md §6 M2).
"""

from __future__ import annotations

from collections import Counter

__all__ = ["count_trigrams", "query_trigrams", "trigram_set"]


def count_trigrams(text: str) -> Counter[str]:
    """Return the number of occurrences of every trigram in ``text``.

    Used by the Line-Delta engine, whose main index stores frequencies. Cost: O(len(text)).

    >>> sorted(count_trigrams("aaaa").items())
    [('aaa', 2)]
    """
    return Counter(text[i : i + 3] for i in range(len(text) - 2))


def trigram_set(text: str) -> set[str]:
    """Return the distinct trigrams of ``text``.

    Used by the presence-only Baseline engine. Cost: O(len(text)).
    """
    return {text[i : i + 3] for i in range(len(text) - 2)}


def query_trigrams(pattern: str) -> list[str]:
    """Return the distinct trigrams of ``pattern`` in order of first occurrence.

    The order is deterministic. The query engine re-sorts the result rarest-first.
    Cost: O(len(pattern)).

    >>> query_trigrams("abcab")
    ['abc', 'bca', 'cab']
    """
    return list(dict.fromkeys(pattern[i : i + 3] for i in range(len(pattern) - 2)))
