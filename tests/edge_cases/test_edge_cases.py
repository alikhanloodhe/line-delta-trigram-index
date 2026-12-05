"""Edge-case matrix TC-01 ... TC-15 (DESIGN.md §10.2, build step S7).

TC-01 ... TC-12 come from SDLC §5.2, TC-13 ... TC-15 are new. Behavioural criteria are checked on
every registered engine through the ``engine`` / ``make_engine`` fixtures (``tests/conftest.py``).
Criteria that are about Line-Delta internals (live frequencies, cancellation counters, edit-window
size) have extra ``delta`` tests, and TC-12 runs on the two indexed engines.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise

import pytest

from trigram_delta.core.config import IndexConfig
from trigram_delta.core.errors import IndexStateError
from trigram_delta.core.protocol import TrigramIndex
from trigram_delta.core.text import boundary_context, normalize, split_lines_lf
from trigram_delta.engines import FileDirtyBufferIndex, LineDeltaIndex, create_engine

EngineMaker = Callable[..., TrigramIndex]
INDEXED = ["baseline", "delta"]


def _expected(model: dict[int, str], pattern: str) -> set[int]:
    p = normalize(pattern)
    return {fid for fid, text in model.items() if p in text}


def _manual_delta() -> LineDeltaIndex:
    return LineDeltaIndex(IndexConfig(auto_compact=False))


def _live_count(eng: LineDeltaIndex, g: str, fid: int) -> int:
    fids = eng.main_fids.get(g, [])
    main = eng.main_freqs[g][fids.index(fid)] if fid in fids else 0
    return main + eng.delta_buf.get(g, {}).get(fid, 0)


def _main_fids(eng: TrigramIndex) -> dict[str, list[int]]:
    """The main posting lists of an indexed engine (empty for the oracle)."""
    if isinstance(eng, (LineDeltaIndex, FileDirtyBufferIndex)):
        return eng.main_fids
    return {}


# --------------------------------------------------------------------------- TC-01


def test_tc01_duplicate_trigram_decrement(engine: TrigramIndex) -> None:
    """Removing one of five ``return`` lines keeps the file matching."""
    engine.bulk_load(["".join(f"    return {c}\n" for c in "abcde"), "unrelated\n"])
    engine.update_lines(0, 2, 3, [])
    assert engine.file_text(0).count("return") == 4
    assert engine.query("return") == {0}
    engine.compact()
    assert engine.query("return") == {0}
    engine.audit()


def test_tc01_live_frequency_goes_5_to_4() -> None:
    eng = _manual_delta()
    eng.bulk_load(["".join(f"    return {c}\n" for c in "abcde")])
    assert _live_count(eng, "ret", 0) == 5
    eng.update_lines(0, 2, 3, [])
    assert _live_count(eng, "ret", 0) == 4
    eng.compact()
    assert eng.main_freqs["ret"] == [4]
    eng.audit()


# --------------------------------------------------------------------------- TC-02


def test_tc02_removing_last_occurrence(make_engine: EngineMaker) -> None:
    """The old name stops matching immediately (before compaction) and the new name matches."""
    eng = make_engine(auto_compact=False)
    eng.bulk_load(["def f():\n    return compute_tax(x)\n", "compute_total = 1\n"])
    eng.update_lines(0, 1, 2, ["    return calc_vat(x)\n"])
    assert eng.query("compute_tax") == set()
    assert eng.query("calc_vat") == {0}
    assert eng.query("compute_") == {1}
    eng.compact()
    assert eng.query("compute_tax") == set()
    assert eng.query("calc_vat") == {0}
    eng.audit()


# --------------------------------------------------------------------------- TC-03


def test_tc03_cross_line_query_after_edit(make_engine: EngineMaker) -> None:
    eng = make_engine(auto_compact=False)
    eng.bulk_load(["x\nfoo:\n  ret\n"])
    eng.update_lines(0, 1, 2, ["bar:\n"])
    for _ in range(2):  # before and after compaction
        assert eng.query("bar:\n  ") == {0}
        assert eng.query("foo:\n  ") == set()
        assert eng.query("x\nbar") == {0}  # spans the left boundary too
        assert eng.query("x\nfoo") == set()
        eng.compact()
    eng.audit()


# --------------------------------------------------------------------------- TC-04


def test_tc04_edit_after_two_blank_lines(make_engine: EngineMaker) -> None:
    original = "a\n\n\nold\n"
    chunks = split_lines_lf(original)
    assert boundary_context(chunks, 3, 4) == ("\n\n", "")  # left context spans 2 chunks
    eng = make_engine(auto_compact=False)
    eng.bulk_load([original])
    eng.update_lines(0, 3, 4, ["xyz\n"])
    for _ in range(2):  # before and after compaction
        assert eng.query("\n\nx") == {0}
        assert eng.query("\n\nxyz\n") == {0}
        assert eng.query("\n\no") == set()
        assert eng.query("a\n\n\nx") == {0}
        eng.compact()
    eng.audit()


def test_tc04_delta_window_includes_two_chunk_context() -> None:
    eng = _manual_delta()
    eng.bulk_load(["a\n\n\nold\n"])
    before = eng.stats.chars_tokenized
    eng.update_lines(0, 3, 4, ["xyz\n"])
    assert eng.stats.chars_tokenized - before == len("\n\nold\n") + len("\n\nxyz\n")
    assert _live_count(eng, "\n\nx", 0) == 1
    assert _live_count(eng, "\n\no", 0) == 0


# --------------------------------------------------------------------------- TC-05


def test_tc05_splice_without_final_lf_before_later_line(engine: TrigramIndex) -> None:
    """Right merge: an inserted text without LF joins the following line."""
    engine.bulk_load(["x\ndef\n"])
    engine.update_lines(0, 1, 1, ["abc"])
    assert engine.file_text(0) == "x\nabcdef\n"
    assert engine.line_count(0) == 2
    assert engine.query("cde") == {0}
    assert engine.query("abc\n") == set()
    engine.audit()  # INV-01


def test_tc05_append_after_final_line_without_lf(engine: TrigramIndex) -> None:
    """Left merge: text appended after a final line without LF continues that line."""
    engine.bulk_load(["x\nab"])
    engine.update_lines(0, 2, 2, ["c\nd"])
    assert engine.file_text(0) == "x\nabc\nd"
    assert engine.line_count(0) == 3
    assert engine.query("abc") == {0}
    assert engine.query("bc\nd") == {0}
    engine.update_lines(0, 2, 3, ["tail"])  # replace a final line that has no LF
    assert engine.file_text(0) == "x\nabc\ntail"
    assert engine.query("c\ntai") == {0}
    engine.audit()


# --------------------------------------------------------------------------- TC-06


def test_tc06_net_zero_local_cancellation(engine: TrigramIndex) -> None:
    engine.bulk_load(["def f():\n    return value_1\n"])
    engine.update_lines(0, 1, 2, ["    return value_2\n"])
    assert engine.query("value_2") == {0}
    assert engine.query("value_1") == set()
    assert engine.query("return value_") == {0}


def test_tc06_shared_trigrams_leave_buffer_unchanged() -> None:
    eng = _manual_delta()
    eng.bulk_load(["def f():\n    return value_1\n"])
    eng.update_lines(0, 1, 2, ["    return value_1\n"])  # identical: everything cancels
    assert eng.buffer_entries == 0
    assert eng.stats.cancelled_local > 0
    eng.update_lines(0, 1, 2, ["    return value_2\n"])
    # Only trigrams touching the changed character reach the buffer: "e_1"/"_1\n" (-1 each)
    # and "e_2"/"_2\n" (+1 each). The other trigrams of the window cancel locally.
    assert eng.delta_buf == {"e_1": {0: -1}, "_1\n": {0: -1}, "e_2": {0: 1}, "_2\n": {0: 1}}
    assert eng.buffer_entries == 4
    eng.audit()


# --------------------------------------------------------------------------- TC-07


def test_tc07_edit_then_undo(engine: TrigramIndex) -> None:
    original = "alpha\nbeta\ngamma\n"
    engine.bulk_load([original])
    engine.update_lines(0, 1, 2, ["BETA\n"])
    assert engine.query("BETA") == {0}
    engine.update_lines(0, 1, 2, ["beta\n"])
    assert engine.file_text(0) == original
    assert engine.query("BETA") == set()
    assert engine.query("a\nbeta\ng") == {0}
    engine.audit()


def test_tc07_buffer_returns_to_earlier_value() -> None:
    eng = _manual_delta()
    eng.bulk_load(["alpha\nbeta\ngamma\ndelta\n"])
    eng.update_lines(0, 0, 1, ["ALPHA\n"])  # an unrelated earlier change stays buffered
    earlier = eng.buffer_entries
    eng.update_lines(0, 2, 3, ["GAMMA\n"])
    assert eng.buffer_entries > earlier
    eng.update_lines(0, 2, 3, ["gamma\n"])
    assert eng.buffer_entries == earlier
    assert eng.stats.cancelled_revert > 0
    eng.audit()


# --------------------------------------------------------------------------- TC-08


def test_tc08_delete_then_compact(make_engine: EngineMaker) -> None:
    eng = make_engine(auto_compact=False)
    # Repeated trigrams: a delete must remove every occurrence, not just one per trigram.
    eng.bulk_load(["unique_token = unique_token\n", "other\n", "unique_token in a third\n"])
    eng.update_lines(2, 0, 1, ["edited unique_token, unique_token\n"])  # buffered state
    eng.delete_file(0)
    eng.delete_file(2)
    assert eng.query("unique_token") == set()  # immediately
    assert eng.file_ids() == [1]
    eng.compact()
    assert eng.buffer_entries == 0
    assert eng.query("unique_token") == set()
    assert all(0 not in fids and 2 not in fids for fids in _main_fids(eng).values())  # no ghosts
    eng.audit()  # INV-06


# --------------------------------------------------------------------------- TC-09


def test_tc09_empty_and_tiny_files(engine: TrigramIndex) -> None:
    engine.bulk_load(["", "a", "ab"])
    assert engine.query("a") == {1, 2}
    assert engine.query("ab") == {2}
    assert engine.query("abc") == set()
    engine.update_lines(2, 0, 1, ["abc"])
    assert engine.query("abc") == {2}  # toggles on
    engine.update_lines(2, 0, 1, ["ab"])
    assert engine.query("abc") == set()  # and off again
    engine.update_lines(0, 0, 0, ["xyz"])  # edit an empty file
    assert engine.query("xyz") == {0}
    engine.update_lines(0, 0, 1, [])  # and empty it again
    assert engine.file_text(0) == ""
    assert engine.line_count(0) == 0
    assert engine.query("xyz") == set()
    engine.update_file_full(1, "")
    assert engine.add_file("") == 3
    assert engine.add_file("q") == 4
    assert engine.query("") == {0, 1, 2, 3, 4}
    engine.delete_file(3)
    engine.compact()
    assert engine.query("q") == {4}
    engine.audit()


# --------------------------------------------------------------------------- TC-10


@pytest.mark.parametrize("pattern", ["", "a", "xy", "\n", "\r\n", "\r", " \n", "y\n"])
def test_tc10_short_queries(engine: TrigramIndex, pattern: str) -> None:
    oracle = create_engine("oracle")
    corpus = ["", "a", "xy", "x\ny\n", "axyb\r\n", "\n\n"]
    for eng in (engine, oracle):
        eng.bulk_load(corpus)
        eng.update_lines(3, 0, 1, ["xy \n"])
    model = {fid: oracle.file_text(fid) for fid in oracle.file_ids()}
    scans = engine.stats.short_query_scans
    assert engine.query(pattern) == oracle.query(pattern) == _expected(model, pattern)
    assert engine.stats.short_query_scans == scans + 1


# --------------------------------------------------------------------------- TC-11


def test_tc11_crlf_input(engine: TrigramIndex) -> None:
    engine.bulk_load(["class Foo:\r\n    pass\r\n"])
    assert engine.file_text(0) == "class Foo:\n    pass\n"
    assert engine.query("Foo:\n    pass") == {0}
    assert engine.query("Foo:\r\n    pass") == {0}  # the query is normalized too
    engine.update_lines(0, 1, 2, ["    def bar():\r\n", "        return 1\r\n"])
    assert engine.line_count(0) == 3
    assert engine.query("bar():\n        return") == {0}
    engine.update_lines(0, 3, 3, ["x\r", "\ny\n"])  # a CRLF split across two pieces
    assert engine.file_text(0).endswith("        return 1\nx\ny\n")
    assert engine.line_count(0) == 5
    assert engine.add_file("lone\rcr") == 1  # a lone CR is a line break too
    assert engine.line_count(1) == 2
    assert engine.query("lone\ncr") == {1}
    engine.update_file_full(1, "crlf\r\nagain\r\n")
    assert engine.query("crlf\nagain") == {1}
    assert all("\r" not in engine.file_text(fid) for fid in engine.file_ids())
    engine.audit()


# --------------------------------------------------------------------------- TC-12


@pytest.mark.parametrize("name", INDEXED)
def test_tc12_many_compactions(name: str) -> None:
    """20+ compactions at tau = 0.05: lists sorted and frequencies positive after each one."""
    eng = create_engine(name, IndexConfig(tau=0.05, min_compact_entries=8))
    eng.bulk_load([f"def f{i}(x):\n    return x + {i}\n" for i in range(10)])
    checked = 0
    for step in range(400):
        fid = step % 10
        before = eng.stats.compactions
        if step % 7 == 0:
            eng.update_file_full(fid, f"def g{step}(y):\n    return y * {step}\n")
        else:
            eng.update_lines(fid, 1, 2, [f"    return x - {step}\n"])
        if eng.stats.compactions != before:
            assert eng.buffer_entries == 0
            for fids in _main_fids(eng).values():
                assert fids
                assert all(a < b for a, b in pairwise(fids))
            if isinstance(eng, LineDeltaIndex):
                assert all(q > 0 for freqs in eng.main_freqs.values() for q in freqs)
            eng.audit()
            checked += 1
    assert eng.stats.compactions >= 20
    assert checked == eng.stats.compactions
    assert eng.query("return y * 399") == {9}  # step 399 is a full update of file 9


# --------------------------------------------------------------------------- TC-13


@pytest.mark.parametrize(
    "sep",
    [
        "\x0b",
        "\x0c",
        "\x1c",
        "\x1d",
        "\x1e",
        "\x85",
        "\N{LINE SEPARATOR}",
        "\N{PARAGRAPH SEPARATOR}",
    ],
)
def test_tc13_non_lf_separators(engine: TrigramIndex, sep: str) -> None:
    """Separators that ``str.splitlines`` would split on are ordinary characters here."""
    text = f"alpha{sep}beta\ngamma{sep}delta\n"
    engine.bulk_load([text])
    assert engine.line_count(0) == text.count("\n") == 2
    assert engine.query(f"a{sep}b") == {0}
    engine.update_lines(0, 1, 2, [f"omega{sep}x\n"])  # line numbers follow "\n" only
    assert engine.file_text(0) == f"alpha{sep}beta\nomega{sep}x\n"
    assert engine.line_count(0) == 2
    assert engine.query(f"a{sep}x") == {0}
    assert engine.query(f"a{sep}d") == set()
    assert engine.query(f"beta\nomega{sep}") == {0}
    engine.audit()  # INV-01: chunks are split on "\n" only


# --------------------------------------------------------------------------- TC-14


def test_tc14_bulk_load_equals_repeated_add_file(
    make_engine: EngineMaker, sample_corpus: list[str]
) -> None:
    bulk = make_engine()
    added = make_engine()
    assert bulk.bulk_load(sample_corpus) == [added.add_file(t) for t in sample_corpus]
    assert bulk.stats.compactions == 0
    assert bulk.buffer_entries == 0
    model = {fid: normalize(t) for fid, t in enumerate(sample_corpus)}
    for pattern in ["compute_tax", "return", "Foo:\n    pass", "\n\n", "ab", "", "end"]:
        assert bulk.query(pattern) == added.query(pattern) == _expected(model, pattern)
    bulk.audit()
    added.audit()
    bulk.compact()
    added.compact()
    assert _main_fids(bulk) == _main_fids(added)
    if isinstance(bulk, LineDeltaIndex) and isinstance(added, LineDeltaIndex):
        assert bulk.main_freqs == added.main_freqs


def test_tc14_bulk_load_requires_fresh_index(make_engine: EngineMaker) -> None:
    after_add = make_engine()
    after_add.add_file("x")
    after_add.delete_file(0)  # empty again, but a fid has been assigned: not fresh
    with pytest.raises(IndexStateError):
        after_add.bulk_load(["y"])
    after_bulk = make_engine()
    after_bulk.bulk_load(["a"])
    with pytest.raises(IndexStateError):
        after_bulk.bulk_load(["b"])
    assert after_bulk.file_ids() == [0]


# --------------------------------------------------------------------------- TC-15

_TC15_CASES = [
    # (initial text, start, end, new_lines)
    ("a\nb\nc\n", 1, 2, ["B\n"]),  # replace a middle line
    ("a\nb\nc\n", 1, 1, ["new\n", "lines\n"]),  # pure insert
    ("a\nb\nc\n", 0, 2, []),  # delete lines
    ("a\nb", 2, 2, ["c\nd"]),  # append after a final line without LF
    ("x\ndef\n", 1, 1, ["abc"]),  # insert without LF (right merge)
    ("a\r\nb\r\n", 0, 1, ["A\r\n"]),  # CRLF
    ("only line\n", 0, 1, []),  # empty the file
    ("", 0, 0, ["fresh\ncontent"]),  # fill an empty file
]


@pytest.mark.parametrize(("text", "start", "end", "new_lines"), _TC15_CASES)
def test_tc15_full_update_equals_line_update(
    make_engine: EngineMaker, text: str, start: int, end: int, new_lines: list[str]
) -> None:
    lines = split_lines_lf(normalize(text))
    new_text = "".join(lines[:start]) + "".join(new_lines) + "".join(lines[end:])
    by_lines = make_engine(auto_compact=False)
    by_full = make_engine(auto_compact=False)
    for eng in (by_lines, by_full):
        eng.bulk_load([text, "unrelated\n"])
    by_lines.update_lines(0, start, end, new_lines)
    by_full.update_file_full(0, new_text)
    assert by_full.file_text(0) == by_lines.file_text(0) == normalize(new_text)
    assert by_full.line_count(0) == by_lines.line_count(0)
    assert by_full.buffer_entries == by_lines.buffer_entries
    if isinstance(by_full, LineDeltaIndex) and isinstance(by_lines, LineDeltaIndex):
        assert by_full.delta_buf == by_lines.delta_buf  # the same signed change
    model = {0: normalize(new_text), 1: "unrelated\n"}
    for pattern in ["B\n", "new\nlines", "abcdef", "A\nb", "fresh\ncon", "a\nb", "", "c\nd", "un"]:
        assert by_full.query(pattern) == by_lines.query(pattern) == _expected(model, pattern)
    by_full.audit()
    by_lines.audit()


@pytest.mark.parametrize("crlf", [False, True])
def test_tc15_unchanged_text_is_noop(make_engine: EngineMaker, crlf: bool) -> None:
    eng = make_engine(auto_compact=False)
    eng.bulk_load(["a\nb\nc\n", "other\n"])
    eng.update_lines(1, 0, 1, ["changed\n"])  # some unrelated buffered state
    entries = eng.buffer_entries
    writes = eng.stats.buffer_writes
    tokenized = eng.stats.chars_tokenized
    eng.update_file_full(0, "a\r\nb\r\nc\r\n" if crlf else "a\nb\nc\n")
    assert eng.buffer_entries == entries
    assert eng.stats.buffer_writes == writes
    assert eng.stats.chars_tokenized == tokenized
    assert eng.stats.full_updates == 1
    assert eng.query("a\nb") == {0}
    eng.audit()
