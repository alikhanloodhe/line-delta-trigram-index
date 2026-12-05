"""M8: trim_common, the common prefix/suffix chunk trim used by watcher mode (DESIGN.md §6 M8).

In watcher mode an engine only receives a file's new full text. The Line-Delta engine uses
:func:`trim_common` to turn that into the single line range that actually changed, so that it can
re-tokenize just that range (plus the 2-character contexts) instead of the whole file.

Approach: a simple prefix/suffix trim, not Myers' algorithm. It is deterministic, linear, and
isolates a single edited region exactly. If a file has several separate edit regions, the trim
returns one span covering all of them. That is still correct, and conservative in the
baseline's favour.
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = ["trim_common"]


def trim_common(old: Sequence[str], new: Sequence[str]) -> tuple[int, int, list[str]]:
    """Strip the longest common prefix of chunks, then the longest non-overlapping common suffix.

    Returns ``(start, end_in_old, new_middle)`` such that
    ``list(old[:start]) + new_middle + list(old[end_in_old:]) == list(new)``. The prefix is taken
    first, and the suffix never reaches into it in either list, so ``start <= end_in_old``. If the
    inputs are equal the result is ``(len(old), len(old), [])``.

    When both inputs are canonical chunk lists (DESIGN.md §2), replacing ``old[start:end_in_old]``
    by ``new_middle`` needs no widening by ``canonical_splice``: a chunk without ``"\\n"`` can only
    be last, so it can never sit just before a non-empty middle or end a middle that has a
    suffix after it.

    Cost: O(L) character comparisons in the worst case, for ``L`` the characters of both inputs.

    >>> trim_common(["a\\n", "b\\n", "c\\n"], ["a\\n", "X\\n", "Y\\n", "c\\n"])
    (1, 2, ['X\\n', 'Y\\n'])
    >>> trim_common(["a\\n", "a\\n"], ["a\\n", "a\\n", "a\\n"])
    (2, 2, ['a\\n'])
    >>> trim_common(["same\\n"], ["same\\n"])
    (1, 1, [])
    """
    n_old = len(old)
    n_new = len(new)
    limit = min(n_old, n_new)

    prefix = 0
    while prefix < limit and old[prefix] == new[prefix]:
        prefix += 1

    suffix = 0
    max_suffix = limit - prefix  # the suffix may not overlap the prefix in either list
    while suffix < max_suffix and old[n_old - 1 - suffix] == new[n_new - 1 - suffix]:
        suffix += 1

    return prefix, n_old - suffix, list(new[prefix : n_new - suffix])
