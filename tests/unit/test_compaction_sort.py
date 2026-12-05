"""Unit tests for M4 ``core/compaction.py`` (DESIGN.md §6 M4, NFR-02)."""

from __future__ import annotations

import doctest
import random

import pytest

import trigram_delta.core.compaction as compaction_mod
from trigram_delta.core.compaction import bucket_sort_by_fid


def test_doctests() -> None:
    assert doctest.testmod(compaction_mod).failed == 0


def test_empty_inputs() -> None:
    assert bucket_sort_by_fid({}, 0) == {}
    assert bucket_sort_by_fid({}, 5) == {}
    assert bucket_sort_by_fid({"abc": []}, 3) == {}


def test_accepts_dict_items_views() -> None:
    delta_buf = {"abc": {4: -1, 1: 2}, "bcd": {0: 1}}
    out = bucket_sort_by_fid({g: m.items() for g, m in delta_buf.items()}, 5)
    assert out == {"abc": [(1, 2), (4, -1)], "bcd": [(0, 1)]}


@pytest.mark.parametrize("bad_fid", [-1, 3, 10])
def test_rejects_fid_outside_range(bad_fid: int) -> None:
    with pytest.raises(ValueError):
        bucket_sort_by_fid({"abc": [(bad_fid, 1)]}, 3)


def test_matches_comparison_sort() -> None:
    rng = random.Random(42)
    for _ in range(300):
        d = rng.randint(1, 50)
        data: dict[str, dict[int, int]] = {}
        for _ in range(rng.randint(0, 40)):
            g = "".join(rng.choice("abc") for _ in range(3))
            data.setdefault(g, {})[rng.randrange(d)] = rng.choice([-2, -1, 1, 2])
        out = bucket_sort_by_fid({g: m.items() for g, m in data.items()}, d)
        expected = {g: sorted(m.items()) for g, m in data.items() if m}
        assert out == expected
        for lst in out.values():
            fids = [f for f, _ in lst]
            assert fids == sorted(set(fids))  # strictly ascending
