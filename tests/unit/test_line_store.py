"""Unit and property tests for M3 ``core/line_store.py`` (DESIGN.md §6 M3, §10.1)."""

from __future__ import annotations

import random

import pytest

from trigram_delta.core.errors import IndexStateError, InvalidRangeError, UnknownFileError
from trigram_delta.core.line_store import LineStore
from trigram_delta.core.text import normalize, split_lines_lf
from trigram_delta.core.trigrams import count_trigrams


def test_add_normalizes_and_splits() -> None:
    store = LineStore()
    store.add(0, "a\r\nb\rc")
    assert store.chunks(0) == ["a\n", "b\n", "c"]
    assert store.text(0) == "a\nb\nc"
    assert store.line_count(0) == 3
    assert store.char_count(0) == 5


def test_empty_file() -> None:
    store = LineStore()
    store.add(3, "")
    assert 3 in store
    assert store.text(3) == ""
    assert store.line_count(3) == 0


def test_add_duplicate_fid_rejected() -> None:
    store = LineStore()
    store.add(0, "x")
    with pytest.raises(IndexStateError):
        store.add(0, "y")


def test_remove_returns_text_and_forgets_file() -> None:
    store = LineStore()
    store.add(0, "a\nb")
    store.text(0)  # populate the cache
    assert store.remove(0) == "a\nb"
    assert 0 not in store
    assert len(store) == 0
    assert store.cached_text_chars() == 0


@pytest.mark.parametrize("method", ["text", "chunks", "line_count", "char_count", "remove"])
def test_unknown_fid(method: str) -> None:
    store = LineStore()
    with pytest.raises(UnknownFileError) as exc:
        getattr(store, method)(7)
    assert isinstance(exc.value, KeyError)
    assert str(exc.value) == "unknown file id: 7"


def test_unknown_fid_on_mutation() -> None:
    store = LineStore()
    with pytest.raises(UnknownFileError):
        store.replace_lines(1, 0, 0, ["x"])
    with pytest.raises(UnknownFileError):
        store.replace_all(1, "x")


@pytest.mark.parametrize(("start", "end"), [(-1, 0), (2, 1), (0, 4), (4, 4)])
def test_replace_lines_invalid_range(start: int, end: int) -> None:
    store = LineStore()
    store.add(0, "a\nb\nc")
    with pytest.raises(InvalidRangeError):
        store.replace_lines(0, start, end, ["x\n"])
    assert store.text(0) == "a\nb\nc"  # unchanged after a rejected edit


def test_replace_lines_windows() -> None:
    store = LineStore()
    store.add(0, "def f():\n  return a\n  return b\n")
    res = store.replace_lines(0, 1, 2, ["  return x\n"])
    assert (res.start, res.end) == (1, 2)
    assert res.old_window == ":\n  return a\n  "
    assert res.new_window == ":\n  return x\n  "
    assert (res.old_line_count, res.new_line_count) == (1, 1)
    assert store.text(0) == "def f():\n  return x\n  return b\n"


def test_replace_lines_joins_and_normalizes_pieces() -> None:
    store = LineStore()
    store.add(0, "a\nb\n")
    store.replace_lines(0, 1, 2, ["x", "y\r\n", "z\n"])
    assert store.chunks(0) == ["a\n", "xy\n", "z\n"]


def test_replace_lines_canonical_merge_reported() -> None:
    """TC-05 (store level): the effective range widens and is reported."""
    store = LineStore()
    store.add(0, "x\ndef\n")
    res = store.replace_lines(0, 1, 1, ["abc"])
    assert (res.start, res.end) == (1, 2)
    assert store.chunks(0) == ["x\n", "abcdef\n"]


def test_cache_invalidated_on_every_mutation() -> None:
    store = LineStore(cache_text=True)
    store.add(0, "a\nb\n")
    assert store.text(0) == "a\nb\n"
    store.replace_lines(0, 0, 1, ["z\n"])
    assert store.text(0) == "z\nb\n"
    assert store.replace_all(0, "q") == "z\nb\n"
    assert store.text(0) == "q"
    assert store.cached_text_chars() == 1


def test_cache_disabled() -> None:
    store = LineStore(cache_text=False)
    store.add(0, "abc")
    assert store.text(0) == "abc"
    assert store.cached_text_chars() == 0


def test_ids_sorted() -> None:
    store = LineStore()
    for fid in (5, 1, 3):
        store.add(fid, "")
    assert store.ids() == [1, 3, 5]
    assert len(store) == 3


def test_random_edits_match_reference_model() -> None:
    """Random edits keep INV-01, match a plain-string model, and report exact windows."""
    rng = random.Random(42)
    alphabet = ["a", "b", " ", ":", "\n", "\n", "\r\n", "\r"]

    def rand_text(max_len: int) -> str:
        return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, max_len)))

    for cache in (True, False):
        store = LineStore(cache_text=cache)
        model: dict[int, str] = {}
        for fid in range(4):
            raw = rand_text(20)
            store.add(fid, raw)
            model[fid] = normalize(raw)

        for step in range(2000):
            fid = rng.randrange(4)
            if rng.random() < 0.1:
                raw = rand_text(20)
                assert store.replace_all(fid, raw) == model[fid]
                model[fid] = normalize(raw)
            else:
                lines = split_lines_lf(model[fid])
                start = rng.randint(0, len(lines))
                end = rng.randint(start, len(lines))
                pieces = [rand_text(6) for _ in range(rng.randint(0, 3))]
                old_text = model[fid]
                res = store.replace_lines(fid, start, end, pieces)
                model[fid] = (
                    "".join(lines[:start]) + normalize("".join(pieces)) + "".join(lines[end:])
                )
                delta = count_trigrams(model[fid])
                delta.subtract(count_trigrams(old_text))
                win = count_trigrams(res.new_window)
                win.subtract(count_trigrams(res.old_window))
                assert {g: c for g, c in delta.items() if c} == {
                    g: c for g, c in win.items() if c
                }, f"step={step}"

            assert store.text(fid) == model[fid], f"step={step}"
            assert list(store.chunks(fid)) == split_lines_lf(model[fid]), f"step={step}"
