"""Unit tests for M10 ``bench/workload.py`` (DESIGN.md §6 M10)."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from trigram_delta.bench.workload import (
    IDENTIFIER_RE,
    SampledQuery,
    load_queries,
    sample_queries,
    save_queries,
)


def test_identifier_regex_rules() -> None:
    text = "a ab abc abcd _123 9abc foo_bar1 x123"
    assert IDENTIFIER_RE.findall(text) == ["abcd", "_123", "foo_bar1", "x123"]


def test_df_bucketing_and_multiline_sampling() -> None:
    # Build 20 docs:
    # - 18 distinct rare identifiers (df=1..2)
    # - medium identifiers (df=5..6)
    # - top 10% common identifiers (df=18..20)
    texts: list[str] = []
    for i in range(20):
        lines = ["common_alpha = 1", "common_beta = 2"]
        if i < 6:
            lines.append("medium_gamma = 3")
        if i < 5:
            lines.append("medium_delta = 4")
            lines.append("medium_eps = 5")
        lines.append(f"rare_unique_{i:02d} = {i}")
        if i % 2 == 0:
            lines.append(f"rare_pair_{i // 2:02d} = {i}")
        texts.append("\n".join(lines) + "\n")

    queries = sample_queries(texts, random.Random(42), n_per_class=5, n_multiline=4)
    by_class: dict[str, list[SampledQuery]] = {}
    for q in queries:
        by_class.setdefault(q.query_class, []).append(q)

    assert len(by_class["rare"]) == 5
    assert all(q.doc_freq <= 3 for q in by_class["rare"])

    assert len(by_class["common"]) >= 1
    assert any(q.pattern in {"common_alpha", "common_beta"} for q in by_class["common"])
    assert all(q.doc_freq > 3 for q in by_class["common"])

    assert len(by_class["medium"]) >= 1
    assert all(q.doc_freq > 3 for q in by_class["medium"])

    # Disjointness across identifier classes
    rare_pats = {q.pattern for q in by_class["rare"]}
    med_pats = {q.pattern for q in by_class["medium"]}
    com_pats = {q.pattern for q in by_class["common"]}
    assert rare_pats.isdisjoint(med_pats)
    assert rare_pats.isdisjoint(com_pats)
    assert med_pats.isdisjoint(com_pats)

    # Multiline format and sequential query_id
    assert len(by_class["multiline"]) == 4
    for q in by_class["multiline"]:
        parts = q.pattern.split("\n")
        assert len(parts) == 2
        assert 1 <= len(parts[0]) <= 8
        assert 1 <= len(parts[1]) <= 8
        assert q.doc_freq >= 1

    assert [q.query_id for q in queries] == list(range(len(queries)))


def test_determinism_across_seeds() -> None:
    texts = [
        f"alpha_tok beta_tok_{i % 5} unique_{i}\nnext_line_{i}\n" for i in range(15)
    ]
    q1 = sample_queries(texts, random.Random(42), n_per_class=10, n_multiline=5)
    q2 = sample_queries(texts, random.Random(42), n_per_class=10, n_multiline=5)
    q3 = sample_queries(texts, random.Random(99), n_per_class=10, n_multiline=5)
    assert q1 == q2
    assert q1 != q3


def test_small_and_empty_corpora_and_non_lf_separators() -> None:
    assert sample_queries([], random.Random(42)) == []
    assert sample_queries(["\n\n\n", "ab\n\n"], random.Random(42)) == []

    # Tiny corpus where all identifiers have df <= 3 and CRLF + \x0b appear
    tiny = ["only_once\r\nsecond\x0bline\r\n", "only_once\n\n"]
    qs = sample_queries(tiny, random.Random(7), n_per_class=50, n_multiline=10)
    assert [q.query_class for q in qs] == ["rare", "rare", "rare", "multiline"]
    by_pat = {q.pattern: q for q in qs}
    assert by_pat["only_once"].doc_freq == 2
    assert by_pat["second"].doc_freq == 1
    assert by_pat["line"].doc_freq == 1
    assert qs[-1].pattern == "nly_once\nsecond\x0bl"


def test_invalid_counts_rejected() -> None:
    with pytest.raises(ValueError):
        sample_queries(["abcd"], random.Random(1), n_per_class=-1)
    with pytest.raises(ValueError):
        sample_queries(["abcd"], random.Random(1), n_multiline=-1)


def test_save_and_load_queries_roundtrip(tmp_path: Path) -> None:
    texts = [f"common_name rare_{i}\nline_two_{i}\n" for i in range(8)]
    queries = sample_queries(texts, random.Random(42), n_per_class=5, n_multiline=3)
    out_file = tmp_path / "nested" / "queries.json"
    save_queries(queries, out_file)
    loaded = load_queries(out_file)
    assert loaded == queries
