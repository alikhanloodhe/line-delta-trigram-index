"""Line-Delta-specific tests: window-only tokenization, signed deltas, cancellation counters,
buffer hygiene, frequency postings and touched-only compaction. See DESIGN.md §6 M7, §7.1-7.3.

The general behaviour of the engine is covered by ``test_contract.py``. These tests check the
internal mechanics that make it the *line-level* engine. Expected buffer contents are computed
independently from whole-file recounts (``count(new) - count(old)``), so they also check the
boundary-window lemma (DESIGN.md §6 M1).
"""

from __future__ import annotations

import random
from collections import Counter

import pytest

from trigram_delta.core.config import IndexConfig
from trigram_delta.core.errors import InvariantViolation
from trigram_delta.core.text import normalize, split_lines_lf
from trigram_delta.core.trigrams import count_trigrams
from trigram_delta.engines.delta import LineDeltaIndex

BIG_FILE = "".join(f"def function_{i}(arg):\n    return arg + {i}\n" for i in range(50))


def _manual(**cfg: object) -> LineDeltaIndex:
    """An engine that only compacts when asked, so the buffer can be inspected."""
    return LineDeltaIndex(IndexConfig(auto_compact=False, **cfg))  # type: ignore[arg-type]


def _expected_main(texts: dict[int, str]) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    fids: dict[str, list[int]] = {}
    freqs: dict[str, list[int]] = {}
    for fid in sorted(texts):
        for g, c in count_trigrams(texts[fid]).items():
            fids.setdefault(g, []).append(fid)
            freqs.setdefault(g, []).append(c)
    return fids, freqs


def _net_change(old: str, new: str) -> dict[str, int]:
    """Whole-file trigram change, with zero entries dropped."""
    diff = Counter(count_trigrams(new))
    diff.subtract(count_trigrams(old))
    return {g: c for g, c in diff.items() if c != 0}


def _buffer_of(eng: LineDeltaIndex, fid: int) -> dict[str, int]:
    return {g: m[fid] for g, m in eng.delta_buf.items() if fid in m}


def _live_count(eng: LineDeltaIndex, g: str, fid: int) -> int:
    fids = eng.main_fids.get(g, [])
    main = eng.main_freqs[g][fids.index(fid)] if fid in fids else 0
    return main + eng.delta_buf.get(g, {}).get(fid, 0)


# --------------------------------------------------------------------------- loading


def test_bulk_load_builds_frequency_main() -> None:
    eng = _manual()
    texts = ["aaaa", "abab\nab", ""]
    eng.bulk_load(texts)
    fids, freqs = _expected_main(dict(enumerate(texts)))
    assert eng.main_fids == fids
    assert eng.main_freqs == freqs
    assert eng.main_freqs["aaa"] == [2]  # frequencies, not presence
    assert eng.main_entries == sum(len(count_trigrams(t)) for t in texts)
    assert eng.stats.chars_tokenized == sum(len(t) for t in texts)
    assert eng.buffer_entries == 0
    eng.audit()


# --------------------------------------------------------------------------- edits


def test_one_line_edit_tokenizes_only_the_window() -> None:
    """The core claim: one changed line costs O(k), not O(L)."""
    eng = _manual()
    eng.bulk_load([BIG_FILE])
    before = eng.stats.chars_tokenized
    old_line = "def function_10(arg):\n"
    new_line = "def renamed_function(arg):\n"
    assert split_lines_lf(BIG_FILE)[20] == old_line
    eng.update_lines(0, 20, 21, [new_line])
    # Window = 2 chars of left context + the line + 2 chars of right context, old and new.
    assert eng.stats.chars_tokenized - before == len(old_line) + len(new_line) + 8
    assert eng.stats.chars_tokenized - before < len(BIG_FILE) // 20
    assert _buffer_of(eng, 0) == _net_change(BIG_FILE, eng.file_text(0))
    eng.audit()


def test_buffer_holds_exact_net_change_under_random_edits() -> None:
    """After every edit the buffer equals the whole-file change since the last compaction."""
    rng = random.Random(42)
    eng = _manual()
    original = "x = 1\nreturn x\n\nreturn y\nend"
    eng.bulk_load([original, "untouched file\n"])
    pieces = ["re", "turn", " x", "\n", "\n", "y", ":", "ab", "\r\n"]
    for step in range(300):
        n = eng.line_count(0)
        s = rng.randint(0, n)
        e = rng.randint(s, n)
        new = ["".join(rng.choice(pieces) for _ in range(rng.randint(0, 4)))]
        eng.update_lines(0, s, e, new)
        assert _buffer_of(eng, 0) == _net_change(original, eng.file_text(0)), step
        assert _buffer_of(eng, 1) == {}
    eng.audit()


def test_duplicate_trigram_decrement() -> None:
    """TC-01: removing one of five ``return`` lines lowers the live count 5 → 4."""
    eng = _manual()
    eng.bulk_load(["".join(f"return {c}\n" for c in "abcde")])
    assert _live_count(eng, "ret", 0) == 5
    eng.update_lines(0, 2, 3, [])
    assert _live_count(eng, "ret", 0) == 4
    assert eng.delta_buf["ret"] == {0: -1}
    assert eng.query("return") == {0}
    eng.audit()


def test_removing_last_occurrence() -> None:
    """TC-02: the old name's trigrams reach live count 0, the new name's appear."""
    eng = _manual()
    eng.bulk_load(["def f():\n    return compute_tax(x)\n", "unrelated\n"])
    eng.update_lines(0, 1, 2, ["    return calc_vat(x)\n"])
    assert _live_count(eng, "tax", 0) == 0
    assert eng.delta_buf["tax"] == {0: -1}
    assert eng.delta_buf["vat"] == {0: 1}
    assert eng.query("compute_tax") == set()
    assert eng.query("calc_vat") == {0}
    eng.audit()


def test_local_cancellation() -> None:
    """TC-06: trigrams shared by the old and new window never reach the buffer."""
    eng = _manual()
    text = "def f(x):\n    return x + 1\n"
    eng.bulk_load([text])
    eng.update_lines(0, 1, 2, ["    return x + 2\n"])
    net = _net_change(text, eng.file_text(0))
    assert _buffer_of(eng, 0) == net
    assert eng.buffer_entries == len(net)
    assert eng.stats.buffer_writes == len(net)
    assert eng.stats.cancelled_local > 0

    # An identical replacement cancels completely: no buffer writes at all.
    writes = eng.stats.buffer_writes
    cancelled = eng.stats.cancelled_local
    eng.update_lines(0, 0, 1, ["def f(x):\n"])
    assert eng.buffer_entries == len(net)
    assert eng.stats.buffer_writes == writes
    assert eng.stats.cancelled_local > cancelled
    eng.audit()


def test_edit_then_undo_reverts_buffer() -> None:
    """TC-07: undoing an edit returns |B| to its earlier value through cross-edit cancellation."""
    eng = _manual()
    eng.bulk_load([BIG_FILE])
    eng.update_lines(0, 0, 1, ["def edited(arg):\n"])
    entries = eng.buffer_entries
    assert entries > 0
    eng.update_lines(0, 0, 1, ["def function_0(arg):\n"])
    assert eng.buffer_entries == 0
    assert eng.delta_buf == {}  # no empty inner dicts left behind
    assert eng.stats.cancelled_revert == entries
    assert eng.file_text(0) == BIG_FILE
    eng.audit()


def test_update_file_full_unchanged_text_is_noop() -> None:
    eng = _manual()
    eng.bulk_load([BIG_FILE])
    tokenized = eng.stats.chars_tokenized
    eng.update_file_full(0, BIG_FILE.replace("\n", "\r\n"))  # same text after normalization
    assert eng.buffer_entries == 0
    assert eng.stats.buffer_writes == 0
    assert eng.stats.chars_tokenized == tokenized
    assert eng.stats.chars_compared == len(BIG_FILE)
    assert eng.stats.full_updates == 1


def test_watcher_mode_tokenizes_only_changed_lines() -> None:
    """S6: trim_common narrows a full-text update to the changed line, so tokenization is O(k)."""
    eng = _manual()
    eng.bulk_load([BIG_FILE])
    tokenized = eng.stats.chars_tokenized
    lines = split_lines_lf(BIG_FILE)
    old_line, new_line = lines[20], "def renamed_function(arg):\n"
    lines[20] = new_line
    eng.update_file_full(0, "".join(lines))
    assert eng.file_text(0) == "".join(lines)
    assert eng.stats.chars_tokenized - tokenized == len(old_line) + len(new_line) + 8
    assert eng.stats.chars_compared == len(BIG_FILE) - len(old_line)
    assert eng.stats.line_edits == 0
    assert _buffer_of(eng, 0) == _net_change(BIG_FILE, eng.file_text(0))
    eng.audit()


def test_watcher_mode_several_regions_use_one_span() -> None:
    eng = _manual()
    eng.bulk_load([BIG_FILE])
    lines = split_lines_lf(BIG_FILE)
    lines[3] = "    return 'first'\n"
    lines[90] = "    return 'second'\n"
    eng.update_file_full(0, "".join(lines))
    assert eng.file_text(0) == "".join(lines)
    assert _buffer_of(eng, 0) == _net_change(BIG_FILE, eng.file_text(0))
    assert eng.query("'first'") == eng.query("'second'") == {0}
    eng.audit()


def test_watcher_mode_matches_hunk_mode_buffer() -> None:
    """The same change through update_file_full and update_lines leaves the same buffer."""
    full, hunk = _manual(), _manual()
    full.bulk_load([BIG_FILE])
    hunk.bulk_load([BIG_FILE])
    lines = split_lines_lf(BIG_FILE)
    new_text = "".join([*lines[:10], "inserted line\n", "x", *lines[13:]])
    full.update_file_full(0, new_text)
    hunk.update_lines(0, 10, 13, ["inserted line\n", "x"])
    assert full.file_text(0) == hunk.file_text(0) == normalize(new_text)
    assert full.delta_buf == hunk.delta_buf
    full.audit()


def test_update_file_full_buffers_net_change() -> None:
    eng = _manual()
    eng.bulk_load(["alpha\nbeta\n"])
    eng.update_file_full(0, "alpha\r\ngamma\r\n")
    assert _buffer_of(eng, 0) == _net_change("alpha\nbeta\n", "alpha\ngamma\n")
    eng.audit()


# --------------------------------------------------------------------------- add / delete


def test_add_then_delete_leaves_no_trace() -> None:
    eng = _manual()
    eng.bulk_load(["base text\n"])
    fid = eng.add_file("temporary file\n")
    added = eng.buffer_entries
    assert _buffer_of(eng, fid) == dict(count_trigrams("temporary file\n"))
    eng.delete_file(fid)
    assert eng.buffer_entries == 0
    assert eng.delta_buf == {}
    assert eng.stats.cancelled_revert == added
    assert eng.query("temporary") == set()
    eng.audit()


def test_delete_buffers_negated_counts() -> None:
    """TC-08: a deleted file vanishes immediately and leaves no ghosts after compaction."""
    eng = _manual()
    eng.bulk_load(["alpha beta alpha\n", "gamma delta\n"])
    eng.delete_file(0)
    assert _buffer_of(eng, 0) == {g: -c for g, c in count_trigrams("alpha beta alpha\n").items()}
    assert 0 in eng.main_fids["alp"]  # still physically present, cancelled by the buffer
    assert eng.query("alpha") == set()
    eng.audit()
    eng.compact()
    assert all(0 not in fids for fids in eng.main_fids.values())  # INV-06
    assert (eng.main_fids, eng.main_freqs) == _expected_main({1: "gamma delta\n"})
    eng.audit()


# --------------------------------------------------------------------------- compaction


def test_compaction_matches_fresh_build() -> None:
    eng = _manual()
    eng.bulk_load(["one two three\n", "four five\n", "six six six\n"])
    eng.update_lines(0, 0, 1, ["one 2 three\n"])
    eng.update_file_full(1, "four 5\nseven\n")
    eng.update_lines(2, 0, 1, ["six six\n"])
    eng.add_file("eight nine\n")
    eng.delete_file(1)
    eng.compact()
    live = {fid: eng.file_text(fid) for fid in eng.file_ids()}
    assert (eng.main_fids, eng.main_freqs) == _expected_main(live)
    assert eng.main_entries == sum(len(v) for v in eng.main_fids.values())
    assert eng.buffer_entries == 0
    assert eng.delta_buf == {}
    assert eng.stats.compactions == 1
    eng.audit()


def test_compaction_touches_only_buffered_trigrams() -> None:
    """Compaction is O(N_touched + |B| + D): untouched posting lists are not rebuilt."""
    eng = _manual()
    eng.bulk_load([BIG_FILE, "other file\n"])
    eng.update_lines(0, 0, 1, ["def changed(arg):\n"])
    touched = set(eng.delta_buf)
    untouched = {g: lst for g, lst in eng.main_fids.items() if g not in touched}
    assert untouched
    eng.compact()
    for g, lst in untouched.items():
        assert eng.main_fids[g] is lst
    eng.audit()


def test_compaction_is_atomic_on_negative_count() -> None:
    eng = _manual()
    eng.bulk_load(["abcd", "abxy"])
    # Merges run in fid order (bucket sort), so the valid fid-0 entry is merged before the
    # corrupt fid-1 entry fails. Neither may be installed.
    eng.delta_buf["xyz"] = {0: 1}
    eng.delta_buf["abx"] = {1: -2}  # corrupt: live count would be -1
    eng._buffer_entries += 2
    main_before = ({g: list(v) for g, v in eng.main_fids.items()}, dict(eng.main_freqs))
    with pytest.raises(InvariantViolation, match="INV-03"):
        eng.compact()
    assert (eng.main_fids, eng.main_freqs) == main_before
    assert eng.buffer_entries == 2
    assert eng.stats.compactions == 0


def test_auto_compaction_trigger() -> None:
    eng = LineDeltaIndex(IndexConfig(tau=0.5, min_compact_entries=1))
    eng.bulk_load(["abcdefghij"])  # 8 main entries, so the threshold is 4
    eng.add_file("xyz")  # 1 buffer entry: no compaction yet
    assert eng.stats.compactions == 0
    eng.add_file("klmnop")  # +4 entries, total 5 >= 4
    assert eng.stats.compactions == 1
    assert eng.buffer_entries == 0
    assert eng.stats.peak_buffer_entries == 5
    assert eng.query("mno") == {2}


def test_hook_sees_full_buffer() -> None:
    eng = _manual()
    seen: list[int] = []
    eng.before_compact = lambda e: seen.append(e.buffer_entries)
    eng.bulk_load(["abc"])
    eng.add_file("defg")
    eng.compact()
    assert seen == [2]


# --------------------------------------------------------------------------- queries


def test_filter_respects_negative_deltas() -> None:
    """A trigram whose live count dropped to 0 is filtered out before verification."""
    eng = _manual()
    eng.bulk_load(["xx abc xx\n", "abc\n"])
    eng.update_lines(0, 0, 1, ["xx zzz xx\n"])
    assert eng.query("abc") == {1}
    assert eng.stats.candidates_verified == 1


def test_buffer_only_file_is_a_candidate() -> None:
    eng = _manual()
    eng.bulk_load(["abc\n"])
    eng.add_file("new_token\n")
    assert eng.query("new_token") == {1}
    assert eng.stats.candidates_verified == 1


@pytest.mark.parametrize("cache_text", [True, False])
def test_cache_setting(cache_text: bool) -> None:
    eng = LineDeltaIndex(IndexConfig(cache_text=cache_text))
    eng.bulk_load(["hello world\n"])
    eng.update_lines(0, 0, 1, ["goodbye world\n"])
    assert eng.query("goodbye") == {0}
    assert eng.query("hello") == set()
    eng.audit()


# --------------------------------------------------------------------------- audit


def test_audit_detects_unsorted_main_list() -> None:
    eng = _manual()
    eng.bulk_load(["abc", "abc"])
    eng.main_fids["abc"] = [1, 0]
    with pytest.raises(InvariantViolation, match="INV-05"):
        eng.audit()


def test_audit_detects_length_mismatch() -> None:
    eng = _manual()
    eng.bulk_load(["abc", "abc"])
    eng.main_freqs["abc"] = [1]
    with pytest.raises(InvariantViolation, match="INV-05"):
        eng.audit()


def test_audit_detects_non_positive_main_frequency() -> None:
    eng = _manual()
    eng.bulk_load(["abcd"])
    eng.main_freqs["abc"] = [0]
    with pytest.raises(InvariantViolation, match="INV-03"):
        eng.audit()


def test_audit_detects_wrong_frequency() -> None:
    eng = _manual()
    eng.bulk_load(["abcd"])
    eng.main_freqs["abc"] = [2]
    with pytest.raises(InvariantViolation, match="INV-02"):
        eng.audit()


def test_audit_detects_ghost_of_deleted_file() -> None:
    eng = _manual()
    eng.bulk_load(["abc", "xyz"])
    eng.delete_file(1)
    del eng.delta_buf["xyz"]  # lose the cancelling delta
    eng._buffer_entries -= 1
    with pytest.raises(InvariantViolation, match="INV-02: deleted"):
        eng.audit()


def test_audit_detects_zero_delta() -> None:
    eng = _manual()
    eng.bulk_load(["abcd"])
    eng.delta_buf["abc"] = {0: 0}
    eng._buffer_entries += 1
    with pytest.raises(InvariantViolation, match="INV-04"):
        eng.audit()


def test_audit_detects_empty_inner_dict() -> None:
    eng = _manual()
    eng.bulk_load(["abcd"])
    eng.delta_buf["abc"] = {}
    with pytest.raises(InvariantViolation, match="INV-04"):
        eng.audit()


def test_audit_detects_buffer_counter_drift() -> None:
    eng = _manual()
    eng.bulk_load([""])
    eng.add_file("abcd")
    eng._buffer_entries += 1
    with pytest.raises(InvariantViolation, match="INV-04"):
        eng.audit()
