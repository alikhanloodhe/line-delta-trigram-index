"""Baseline-specific tests: tombstones, whole-file re-tokenization, buffer replacement.

See DESIGN.md §6 M6.

The general behaviour of the engine is covered by ``test_contract.py``. These tests check the
internal mechanics that make it the *file-level* baseline.
"""

from __future__ import annotations

import pytest

from trigram_delta.core.config import IndexConfig
from trigram_delta.core.errors import InvariantViolation
from trigram_delta.core.trigrams import trigram_set
from trigram_delta.engines.baseline import FileDirtyBufferIndex

BIG_FILE = "".join(f"def function_{i}(arg):\n    return arg + {i}\n" for i in range(50))


def _manual(**cfg: object) -> FileDirtyBufferIndex:
    """An engine that only compacts when asked, so the buffer can be inspected."""
    return FileDirtyBufferIndex(IndexConfig(auto_compact=False, **cfg))  # type: ignore[arg-type]


def _expected_main(texts: dict[int, str]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for fid in sorted(texts):
        for g in trigram_set(texts[fid]):
            out.setdefault(g, []).append(fid)
    return out


def test_bulk_load_builds_presence_only_main() -> None:
    eng = _manual()
    texts = ["aaaa", "abab\nab", ""]
    eng.bulk_load(texts)
    assert eng.main_fids == _expected_main(dict(enumerate(texts)))
    assert eng.main_entries == sum(len(trigram_set(t)) for t in texts)
    assert eng.stats.chars_tokenized == sum(len(t) for t in texts)
    eng.audit()


def test_one_line_edit_retokenizes_whole_file() -> None:
    """The file-level weakness under study: one changed line costs O(L) and +U_F buffer entries."""
    eng = _manual()
    eng.bulk_load([BIG_FILE])
    before = eng.stats.chars_tokenized
    eng.update_lines(0, 10, 11, ["def renamed_function(arg):\n"])
    text = eng.file_text(0)
    assert eng.stats.chars_tokenized - before == len(text)
    assert eng.buffer_entries == len(trigram_set(text))
    assert 0 in eng.stale
    eng.audit()


def test_repeated_edits_replace_rather_than_accumulate() -> None:
    eng = _manual()
    eng.bulk_load([BIG_FILE, "other file\n"])
    for i in range(5):
        eng.update_lines(0, 0, 1, [f"def edit_{i}(arg):\n"])
    assert eng.buffer_entries == len(trigram_set(eng.file_text(0)))
    assert set(eng.buf_by_file) == {0}
    eng.audit()


def test_update_file_full_unchanged_text_is_noop() -> None:
    """TC-15: an unchanged text is skipped, so the file is not tombstoned or re-buffered."""
    eng = _manual()
    eng.bulk_load([BIG_FILE])
    tokenized = eng.stats.chars_tokenized
    eng.update_file_full(0, BIG_FILE.replace("\n", "\r\n"))  # same text after normalization
    assert eng.buffer_entries == 0
    assert 0 not in eng.stale
    assert eng.stats.chars_tokenized == tokenized
    assert eng.stats.full_updates == 1
    eng.update_file_full(0, BIG_FILE + "tail\n")  # a real change re-tokenizes the whole file
    assert eng.stats.chars_tokenized - tokenized == len(BIG_FILE) + len("tail\n")
    assert 0 in eng.stale
    eng.audit()


def test_delete_tombstones_and_drops_buffer() -> None:
    eng = _manual()
    eng.bulk_load(["alpha beta\n", "gamma delta\n"])
    eng.update_lines(0, 0, 1, ["alpha zeta\n"])
    assert eng.buffer_entries > 0
    eng.delete_file(0)
    assert eng.buffer_entries == 0
    assert 0 in eng.stale
    assert 0 in eng.main_fids["alp"]  # still physically present, hidden by the tombstone
    assert eng.query("alpha") == set()
    eng.audit()
    eng.compact()
    assert all(0 not in fids for fids in eng.main_fids.values())
    assert not eng.stale
    eng.audit()


def test_compaction_with_only_tombstones_runs() -> None:
    eng = _manual()
    eng.bulk_load(["abcdef", "ghijkl"])
    eng.delete_file(1)
    assert eng.buffer_entries == 0
    eng.compact()
    assert eng.stats.compactions == 1
    assert eng.main_fids == _expected_main({0: "abcdef"})


def test_compaction_matches_fresh_build() -> None:
    eng = _manual()
    eng.bulk_load(["one two three\n", "four five\n", "six\n"])
    eng.update_lines(0, 0, 1, ["one 2 three\n"])
    eng.update_file_full(1, "four 5\nseven\n")
    eng.delete_file(2)
    eng.add_file("eight nine\n")
    eng.compact()
    live = {fid: eng.file_text(fid) for fid in eng.file_ids()}
    assert eng.main_fids == _expected_main(live)
    assert eng.main_entries == sum(len(v) for v in eng.main_fids.values())
    assert eng.buffer_entries == 0
    assert not eng.buf and not eng.buf_by_file and not eng.stale
    eng.audit()


def test_auto_compaction_trigger() -> None:
    eng = FileDirtyBufferIndex(IndexConfig(tau=0.5, min_compact_entries=1))
    eng.bulk_load(["abcdefghij"])  # 8 main entries, so the threshold is 4
    eng.add_file("xyz")  # 1 buffer entry: no compaction yet
    assert eng.stats.compactions == 0
    eng.add_file("klmnop")  # +4 entries, total 5 >= 4
    assert eng.stats.compactions == 1
    assert eng.buffer_entries == 0
    assert eng.query("mno") == {2}


def test_hook_sees_full_buffer() -> None:
    eng = _manual()
    seen: list[int] = []
    eng.before_compact = lambda e: seen.append(e.buffer_entries)
    eng.bulk_load(["abc"])
    eng.add_file("defg")
    eng.compact()
    assert seen == [2]


def test_audit_detects_unsorted_main_list() -> None:
    eng = _manual()
    eng.bulk_load(["abc", "abc"])
    eng.main_fids["abc"] = [1, 0]
    with pytest.raises(InvariantViolation, match="INV-05"):
        eng.audit()


def test_audit_detects_missing_trigram() -> None:
    eng = _manual()
    eng.bulk_load(["abcd"])
    del eng.main_fids["bcd"]
    eng._main_entries -= 1
    with pytest.raises(InvariantViolation, match="INV-02b"):
        eng.audit()


def test_audit_detects_buffer_counter_drift() -> None:
    eng = _manual()
    eng.bulk_load([""])
    eng.add_file("abcd")
    eng._buffer_entries += 1
    with pytest.raises(InvariantViolation, match="INV-04"):
        eng.audit()
