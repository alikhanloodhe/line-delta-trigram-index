"""Contract tests: behaviour every ``TrigramIndex`` engine must have (DESIGN.md §6 M4, §10.1).

Parametrized over every engine in ``ENGINE_REGISTRY`` through the ``engine`` / ``make_engine``
fixtures in ``tests/conftest.py``. Expected results come from a plain dict-of-strings model, so
these tests do not depend on the oracle being correct.
"""

from __future__ import annotations

import random
from collections.abc import Callable

import pytest

from trigram_delta.core.errors import IndexStateError, InvalidRangeError, UnknownFileError
from trigram_delta.core.protocol import TrigramIndex
from trigram_delta.core.text import normalize, split_lines_lf
from trigram_delta.engines import ENGINE_REGISTRY, create_engine

EngineMaker = Callable[..., TrigramIndex]


def _expected(model: dict[int, str], pattern: str) -> set[int]:
    p = normalize(pattern)
    return {fid for fid, text in model.items() if p in text}


# --------------------------------------------------------------------------- shape & registry


def test_satisfies_protocol(engine: TrigramIndex, engine_name: str) -> None:
    assert isinstance(engine, TrigramIndex)
    assert engine.name == engine_name
    assert engine.before_compact is None
    assert engine.main_entries == 0
    assert engine.buffer_entries == 0
    assert engine.file_ids() == []


def test_default_config(engine_name: str) -> None:
    eng = ENGINE_REGISTRY[engine_name](None)
    assert eng.config.tau == 0.10


def test_create_engine(engine_name: str) -> None:
    assert create_engine(engine_name).name == engine_name


def test_create_engine_unknown_name() -> None:
    with pytest.raises(KeyError, match="unknown engine"):
        create_engine("no-such-engine")


# --------------------------------------------------------------------------- loading


def test_bulk_load_assigns_dense_ids(engine: TrigramIndex, sample_corpus: list[str]) -> None:
    fids = engine.bulk_load(sample_corpus)
    assert fids == list(range(len(sample_corpus)))
    assert engine.file_ids() == fids
    for fid, text in zip(fids, sample_corpus, strict=True):
        assert engine.file_text(fid) == normalize(text)
        assert engine.line_count(fid) == len(split_lines_lf(normalize(text)))
    assert engine.buffer_entries == 0
    engine.audit()


def test_bulk_load_then_add_continues_numbering(engine: TrigramIndex) -> None:
    engine.bulk_load(["aaa", "bbb"])
    assert engine.add_file("ccc") == 2
    assert engine.query("ccc") == {2}
    assert engine.query("aaa") == {0}


def test_bulk_load_requires_fresh_index(make_engine: EngineMaker) -> None:
    eng = make_engine()
    eng.add_file("x")
    with pytest.raises(IndexStateError):
        eng.bulk_load(["y"])
    eng2 = make_engine()
    eng2.bulk_load(["a"])
    with pytest.raises(IndexStateError):
        eng2.bulk_load(["b"])


def test_bulk_load_empty(engine: TrigramIndex) -> None:
    assert engine.bulk_load([]) == []
    assert engine.add_file("abc") == 0


def test_add_file_ids_sequential(engine: TrigramIndex) -> None:
    assert [engine.add_file(t) for t in ("one", "two", "three")] == [0, 1, 2]
    assert engine.stats.adds == 3


# --------------------------------------------------------------------------- queries


def test_query_identifiers_and_cross_line(engine: TrigramIndex, sample_corpus: list[str]) -> None:
    engine.bulk_load(sample_corpus)
    model = {i: normalize(t) for i, t in enumerate(sample_corpus)}
    for pattern in [
        "compute_tax",
        "return",
        "def ",
        "Foo:\n    pass",  # cross-line, file was CRLF
        "Foo:\r\n    pass",  # CRLF query is normalized too
        "\n\n\n",
        "end",
        "absent_identifier",
        "x * 0.2\n\n\ndef",
    ]:
        assert engine.query(pattern) == _expected(model, pattern), pattern


@pytest.mark.parametrize("pattern", ["", "a", "ab", "\n", "re", " "])
def test_short_queries(engine: TrigramIndex, sample_corpus: list[str], pattern: str) -> None:
    """TC-10 at the contract level: queries shorter than 3 chars fall back to a scan."""
    engine.bulk_load(sample_corpus)
    model = {i: normalize(t) for i, t in enumerate(sample_corpus)}
    assert engine.query(pattern) == _expected(model, pattern)


def test_empty_query_returns_all_live_files(engine: TrigramIndex) -> None:
    engine.bulk_load(["", "a", "abc"])
    engine.delete_file(1)
    assert engine.query("") == {0, 2}


def test_query_on_empty_index(engine: TrigramIndex) -> None:
    assert engine.query("abc") == set()
    assert engine.query("") == set()


def test_query_counts(engine: TrigramIndex) -> None:
    engine.add_file("abcdef")
    engine.query("abc")
    engine.query("ab")
    assert engine.stats.queries == 2
    assert engine.stats.short_query_scans == 1


# --------------------------------------------------------------------------- deletion


def test_delete_is_immediate_and_ids_not_reused(engine: TrigramIndex) -> None:
    """TC-08 at the contract level (the post-compaction part is checked here too)."""
    engine.bulk_load(["unique_token here", "other"])
    engine.delete_file(0)
    assert engine.query("unique_token") == set()
    assert engine.file_ids() == [1]
    assert engine.add_file("unique_token again") == 2
    assert engine.query("unique_token") == {2}
    engine.compact()
    assert engine.buffer_entries == 0
    assert engine.query("unique_token") == {2}
    engine.audit()


def test_operations_on_unknown_or_deleted_file(engine: TrigramIndex) -> None:
    engine.add_file("abc\n")
    engine.delete_file(0)
    for call in (
        lambda: engine.delete_file(0),
        lambda: engine.delete_file(99),
        lambda: engine.file_text(0),
        lambda: engine.line_count(0),
        lambda: engine.update_lines(0, 0, 0, ["x\n"]),
        lambda: engine.update_file_full(0, "x"),
    ):
        with pytest.raises(UnknownFileError):
            call()


# --------------------------------------------------------------------------- edits


def test_update_lines_replace(engine: TrigramIndex) -> None:
    """TC-02 at the contract level: rename the only occurrence of an identifier."""
    engine.bulk_load(["def f():\n    return compute_tax(x)\n"])
    engine.update_lines(0, 1, 2, ["    return calc_vat(x)\n"])
    assert engine.file_text(0) == "def f():\n    return calc_vat(x)\n"
    assert engine.query("compute_tax") == set()
    assert engine.query("calc_vat") == {0}
    assert engine.query("return") == {0}
    assert engine.stats.line_edits == 1


def test_update_lines_insert_and_delete(engine: TrigramIndex) -> None:
    engine.bulk_load(["a\nb\nc\n"])
    engine.update_lines(0, 1, 1, ["inserted\n"])
    assert engine.file_text(0) == "a\ninserted\nb\nc\n"
    assert engine.query("a\ninserted\nb") == {0}
    engine.update_lines(0, 0, 2, [])
    assert engine.file_text(0) == "b\nc\n"
    assert engine.query("inserted") == set()
    assert engine.line_count(0) == 2


def test_duplicate_trigram_safety(engine: TrigramIndex) -> None:
    """TC-01 at the contract level: removing one of several occurrences keeps the file."""
    engine.bulk_load(["return a\nreturn b\nreturn c\n", "other\n"])
    engine.update_lines(0, 0, 1, [])
    assert engine.query("return") == {0}
    engine.update_lines(0, 0, 2, ["nothing\n"])
    assert engine.query("return") == set()


def test_cross_line_query_after_edit(engine: TrigramIndex) -> None:
    """TC-03 at the contract level."""
    engine.bulk_load(["x\nfoo:\n  ret\n"])
    engine.update_lines(0, 1, 2, ["bar:\n"])
    assert engine.query("bar:\n  ") == {0}
    assert engine.query("foo:\n  ") == set()


def test_missing_lf_splice(engine: TrigramIndex) -> None:
    """TC-05 at the contract level."""
    engine.bulk_load(["x\ndef\n"])
    engine.update_lines(0, 1, 1, ["abc"])
    assert engine.file_text(0) == "x\nabcdef\n"
    assert engine.line_count(0) == 2
    assert engine.query("cde") == {0}
    engine.audit()


def test_invalid_range_leaves_state_unchanged(engine: TrigramIndex) -> None:
    engine.bulk_load(["a\nb\n"])
    for start, end in [(-1, 0), (2, 1), (0, 3)]:
        with pytest.raises(InvalidRangeError):
            engine.update_lines(0, start, end, ["zzz\n"])
    assert engine.file_text(0) == "a\nb\n"
    assert engine.query("zzz") == set()
    engine.audit()


def test_update_file_full(engine: TrigramIndex) -> None:
    engine.bulk_load(["old_name = 1\nkeep = 2\n"])
    engine.update_file_full(0, "new_name = 1\r\nkeep = 2\r\n")
    assert engine.file_text(0) == "new_name = 1\nkeep = 2\n"
    assert engine.query("old_name") == set()
    assert engine.query("new_name") == {0}
    assert engine.query("keep") == {0}
    assert engine.stats.full_updates == 1
    engine.update_file_full(0, engine.file_text(0))  # unchanged text
    assert engine.query("new_name") == {0}


def test_empty_and_short_files(engine: TrigramIndex) -> None:
    """TC-09 at the contract level."""
    engine.bulk_load(["", "x", "ab"])
    engine.update_file_full(2, "abcd")
    assert engine.query("abcd") == {2}
    engine.update_file_full(2, "")
    assert engine.query("abcd") == set()
    assert engine.query("") == {0, 1, 2}
    engine.audit()


# --------------------------------------------------------------------------- compaction


def test_compact_preserves_results(engine: TrigramIndex, sample_corpus: list[str]) -> None:
    engine.bulk_load(sample_corpus)
    engine.update_lines(0, 0, 1, ["def compute_vat(x):\n"])
    engine.add_file("brand new file\n")
    engine.delete_file(3)
    before = {p: engine.query(p) for p in ["compute", "new", "Foo", "return", "\n\n"]}
    engine.compact()
    assert engine.buffer_entries == 0
    after = {p: engine.query(p) for p in before}
    assert before == after
    engine.compact()  # compacting an empty buffer is a harmless no-op
    engine.audit()


def test_before_compact_hook_called_once_per_compaction(make_engine: EngineMaker) -> None:
    eng = make_engine()
    calls: list[int] = []
    eng.before_compact = lambda e: calls.append(e.buffer_entries)
    eng.bulk_load(["alpha beta gamma\n" * 3])
    for i in range(20):
        eng.update_lines(0, 0, 1, [f"line {i} delta epsilon\n"])
    eng.compact()
    assert len(calls) == eng.stats.compactions
    assert all(n > 0 for n in calls)  # the hook sees a non-empty buffer


def test_auto_compact_disabled(make_engine: EngineMaker) -> None:
    eng = make_engine(auto_compact=False)
    eng.bulk_load(["seed text\n"])
    for i in range(30):
        eng.add_file(f"file number {i} with words\n")
    assert eng.stats.compactions == 0
    assert eng.query("number 7 ") == {8}


# --------------------------------------------------------------------------- randomized model check


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_random_operations_match_model(make_engine: EngineMaker, seed: int) -> None:
    """A short randomized run against a plain-string model (the full fuzzer is S7)."""
    rng = random.Random(seed)
    eng = make_engine()
    tokens = ["ab", "ret", "urn", " ", ":", "\n", "\n", "x", "\r\n"]

    def rand_text(n: int) -> str:
        return "".join(rng.choice(tokens) for _ in range(rng.randint(0, n)))

    model: dict[int, str] = {}
    for fid, text in enumerate(rand_text(15) for _ in range(5)):
        model[fid] = normalize(text)
    eng.bulk_load([model[i] for i in range(5)])
    next_fid = 5

    for step in range(300):
        op = rng.random()
        if op < 0.65 and model:
            fid = rng.choice(sorted(model))
            lines = split_lines_lf(model[fid])
            s = rng.randint(0, len(lines))
            e = rng.randint(s, len(lines))
            new = [rand_text(4) for _ in range(rng.randint(0, 2))]
            eng.update_lines(fid, s, e, new)
            model[fid] = "".join(lines[:s]) + normalize("".join(new)) + "".join(lines[e:])
        elif op < 0.75 and model:
            fid = rng.choice(sorted(model))
            text = rand_text(15)
            eng.update_file_full(fid, text)
            model[fid] = normalize(text)
        elif op < 0.85:
            text = rand_text(15)
            assert eng.add_file(text) == next_fid
            model[next_fid] = normalize(text)
            next_fid += 1
        elif op < 0.93 and model:
            fid = rng.choice(sorted(model))
            eng.delete_file(fid)
            del model[fid]
        else:
            eng.compact()

        if step % 10 == 0:
            assert eng.file_ids() == sorted(model)
            for fid, text in model.items():
                assert eng.file_text(fid) == text
            patterns = ["ret", "urn", "\n\n", "x\nab", "abab", "", "r", ": x"]
            for text in list(model.values())[:3]:
                if len(text) >= 4:
                    i = rng.randrange(len(text) - 3)
                    patterns.append(text[i : i + rng.randint(3, 6)])
            for p in patterns:
                assert eng.query(p) == _expected(model, p), f"step={step} pattern={p!r}"
            eng.audit()
