"""Stage 2 & 3: Core, diffing, and engine breakdown / crash-point / 5,000-op fuzz stress."""

from __future__ import annotations

import math
import random

import pytest

from trigram_delta.core.config import IndexConfig
from trigram_delta.core.errors import IndexStateError, InvalidRangeError, UnknownFileError
from trigram_delta.core.line_store import LineStore
from trigram_delta.core.text import normalize, split_lines_lf
from trigram_delta.diffing import trim_common
from trigram_delta.engines import ENGINE_REGISTRY, create_engine


def _all_engines(cfg: IndexConfig | None = None) -> list[tuple[str, object]]:
    return [(name, create_engine(name, cfg)) for name in sorted(ENGINE_REGISTRY)]


def test_unicode_astral_non_lf_and_nul_torture() -> None:
    """Astral emojis, CJK, RTL, combining marks, NUL, and all non-LF separators agree."""
    seps = ["\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"]
    corpus = [
        "🚀🔥🧪\r\n日本語テスト\r\u0645\u0631\u062d\u0628\u0627\u200d\u05e9\u05dc\u05d5\u05dd\n",
        "e\u0301\x00embedded_nul" + "".join(f"seg{i}{s}" for i, s in enumerate(seps)) + "\n",
        "a" * 500 + "\r\r\n" + "b" * 10 + "\r",
        "",
    ]

    cfg = IndexConfig(tau=0.05, min_compact_entries=4)
    oracle = create_engine("oracle", cfg)
    baseline = create_engine("baseline", cfg)
    delta = create_engine("delta", cfg)
    for eng in (oracle, baseline, delta):
        eng.bulk_load(corpus)

    queries = [
        "🚀🔥",
        "\n日本語",
        "مرحبا\u200d",
        "\x00emb",
        "seg2\x1cseg3",
        "\u2028seg",
        "a" * 50,
        "b\r",
        "b\n",
        "\r\n",
        "x" * 1000,  # longer than any file
        "",
    ]
    for q in queries:
        assert delta.query(q) == baseline.query(q) == oracle.query(q), f"mismatch on {q!r}"

    # Apply multi-separator edit
    for eng in (oracle, baseline, delta):
        eng.update_lines(1, 0, 1, ["updated🚀\u2029tail\r\n"])
        eng.audit()
    for q in ("updated🚀", "🚀\u2029t", "tail\n", "\x00emb"):
        assert delta.query(q) == baseline.query(q) == oracle.query(q)


def test_degenerate_giant_single_line_and_50k_blank_lines() -> None:
    """250KB single-line file and 50,000 blank-line file handle edits & queries cleanly."""
    giant_line = ("xyz_" * 62_500)[:250_000]  # 0 newlines
    blanks = "\n" * 50_000

    cfg = IndexConfig(tau=0.10, min_compact_entries=8)
    oracle = create_engine("oracle", cfg)
    baseline = create_engine("baseline", cfg)
    delta = create_engine("delta", cfg)
    for eng in (oracle, baseline, delta):
        eng.bulk_load([giant_line, blanks])

    assert delta.line_count(0) == 1
    assert delta.line_count(1) == 50_000

    # Edit giant single-line file and giant blank-line file at start, middle, end
    for eng in (oracle, baseline, delta):
        eng.update_lines(1, 0, 1, ["head_marker\n"])
        eng.update_lines(1, 25_000, 25_001, ["mid_marker\n"])
        eng.update_lines(1, 49_999, 50_000, ["tail_marker"])
        eng.update_file_full(0, giant_line[:1000] + "PATCHED" + giant_line[1007:])
        eng.audit()

    for q in ("\n\nmid_marker\n\n", "head_marker", "tail_marker", "PATCHED", "xyz_xyz"):
        assert delta.query(q) == baseline.query(q) == oracle.query(q)


def test_empty_oscillation_and_extreme_fid_sparsity() -> None:
    """Oscillating empty/short files and D >> live_files (2,000 deleted fids)."""
    cfg = IndexConfig(tau=0.05, min_compact_entries=4)
    oracle = create_engine("oracle", cfg)
    baseline = create_engine("baseline", cfg)
    delta = create_engine("delta", cfg)

    # Add and immediately delete 2,000 files
    for i in range(2_000):
        txt = f"ephemeral_{i}\n"
        f_o = oracle.add_file(txt)
        f_b = baseline.add_file(txt)
        f_d = delta.add_file(txt)
        assert f_o == f_b == f_d
        if i < 1997:
            oracle.delete_file(f_o)
            baseline.delete_file(f_b)
            delta.delete_file(f_d)

    assert len(delta.file_ids()) == 3
    for eng in (oracle, baseline, delta):
        eng.compact()
        eng.audit()
        assert eng.buffer_entries == 0

    # Oscillate fid 1997 between empty, 1-char, 2-char, 3-char, newline, multiline
    states = ["", "a", "ab", "abc", "\n", "\n\n", "alpha\nbeta", ""]
    for idx in range(100):
        s = states[idx % len(states)]
        for eng in (oracle, baseline, delta):
            if idx % 2 == 0:
                eng.update_file_full(1997, s)
            else:
                eng.update_lines(1997, 0, eng.line_count(1997), split_lines_lf(normalize(s)))
        for q in ("", "a", "ab", "abc", "\n", "alpha\nb"):
            assert delta.query(q) == baseline.query(q) == oracle.query(q)
    for eng in (oracle, baseline, delta):
        eng.audit()


@pytest.mark.parametrize("tau", [0.001, 0.999])
def test_compaction_storm_extreme_taus(tau: float) -> None:
    """500 rapid mutations at extreme compaction ratios maintain exact invariants."""
    cfg = IndexConfig(tau=tau, min_compact_entries=1)
    oracle = create_engine("oracle", cfg)
    baseline = create_engine("baseline", cfg)
    delta = create_engine("delta", cfg)

    base = [f"def fn_{i}():\n    return {i}\n" for i in range(10)]
    for eng in (oracle, baseline, delta):
        eng.bulk_load(base)

    rng = random.Random(123)
    for step in range(500):
        fid = rng.randrange(10)
        new_line = f"    return {step % 7} + {rng.randrange(20)}\n"
        for eng in (oracle, baseline, delta):
            eng.update_lines(fid, 1, 2, [new_line])
        if step % 50 == 0:
            for eng in (oracle, baseline, delta):
                eng.audit()
            assert delta.query("return 3") == baseline.query("return 3") == oracle.query("return 3")

    for eng in (oracle, baseline, delta):
        eng.compact()
        eng.audit()


def test_index_config_rejects_nan_inf_bool_and_bounds() -> None:
    """IndexConfig validates NaN, inf, -inf, booleans, and exact rational thresholds."""
    for bad_tau in (float("nan"), float("inf"), float("-inf"), 0.0, 1.0, -0.1, 1.1):
        with pytest.raises(ValueError):
            IndexConfig(tau=bad_tau)
    for bad_bool in (True, False):
        with pytest.raises(TypeError):
            IndexConfig(tau=bad_bool)
        with pytest.raises(TypeError):
            IndexConfig(min_compact_entries=bad_bool)
    with pytest.raises(ValueError):
        IndexConfig(min_compact_entries=0)

    # Exact rational arithmetic: 0.1 * 30 == 3 (never ceil(3.0000000000000004) == 4)
    c = IndexConfig(tau=0.1, min_compact_entries=1)
    assert c.compaction_threshold(30) == 3
    assert math.isfinite(IndexConfig(tau=1e-6, min_compact_entries=1).tau)


def test_atomicity_and_exception_recovery() -> None:
    """Rejected calls and failing before_compact hooks leave engines 100% consistent."""
    cfg = IndexConfig(tau=0.1, min_compact_entries=2)
    for name in sorted(ENGINE_REGISTRY):
        eng = create_engine(name, cfg)
        eng.bulk_load(["line0\nline1\n", "other\n"])
        eng.update_lines(0, 0, 1, ["edited\n"])

        with pytest.raises(IndexStateError):
            eng.bulk_load(["again"])
        with pytest.raises(UnknownFileError):
            eng.delete_file(999)
        with pytest.raises(InvalidRangeError):
            eng.update_lines(0, 2, 1, ["bad\n"])
        with pytest.raises(InvalidRangeError):
            eng.update_lines(0, 0, 99, ["bad\n"])

        eng.audit()
        assert eng.query("edited") == {0}

        # Failing before_compact hook must not corrupt state
        def _boom(_eng: object) -> None:
            raise RuntimeError("hook failed")

        eng.before_compact = _boom
        if eng.buffer_entries > 0:
            with pytest.raises(RuntimeError, match="hook failed"):
                eng.compact()
            eng.audit()


def test_cache_text_false_matches_cache_text_true() -> None:
    """cache_text=False produces identical results and counters to cache_text=True."""
    rng = random.Random(77)
    for name in sorted(ENGINE_REGISTRY):
        e_on = create_engine(name, IndexConfig(tau=0.05, min_compact_entries=4, cache_text=True))
        e_off = create_engine(name, IndexConfig(tau=0.05, min_compact_entries=4, cache_text=False))
        corpus = ["alpha\nbeta\ngamma\n", "delta\nepsilon", ""]
        e_on.bulk_load(corpus)
        e_off.bulk_load(corpus)

        for _ in range(300):
            fids = e_on.file_ids()
            op = rng.randrange(4)
            if op == 0 and fids:
                fid = rng.choice(fids)
                lc = e_on.line_count(fid)
                s = rng.randint(0, lc)
                e = rng.randint(s, lc)
                lines = [f"tok_{rng.randrange(10)}\n" for _ in range(rng.randint(0, 2))]
                e_on.update_lines(fid, s, e, lines)
                e_off.update_lines(fid, s, e, lines)
            elif op == 1 and fids:
                fid = rng.choice(fids)
                txt = f"full_{rng.randrange(15)}\nend"
                e_on.update_file_full(fid, txt)
                e_off.update_file_full(fid, txt)
            elif op == 2:
                txt = f"added_{rng.randrange(10)}\n"
                e_on.add_file(txt)
                e_off.add_file(txt)
            elif op == 3 and len(fids) > 1:
                fid = rng.choice(fids)
                e_on.delete_file(fid)
                e_off.delete_file(fid)

        for q in ("tok_", "full_", "added_", "\n", ""):
            assert e_on.query(q) == e_off.query(q)
        assert e_on.main_entries == e_off.main_entries
        assert e_on.buffer_entries == e_off.buffer_entries
        assert e_on.stats.chars_tokenized == e_off.stats.chars_tokenized
        e_on.audit()
        e_off.audit()


def test_empirical_complexity_and_rarest_first_pruning() -> None:
    """Prove O(k) << O(L), full revert cancellation, and rarest-first pruning (NFR-03)."""
    big_file = "".join(f"def function_line_{i:04d}(arg_{i}):\n" for i in range(2_000))
    cfg = IndexConfig(tau=0.10, min_compact_entries=64)
    baseline = create_engine("baseline", cfg)
    delta = create_engine("delta", cfg)
    baseline.bulk_load([big_file])
    delta.bulk_load([big_file])

    b_tok0 = baseline.stats.chars_tokenized
    d_tok0 = delta.stats.chars_tokenized
    for i in range(100):
        line = [f"def function_line_0500(edited_{i}):\n"]
        baseline.update_lines(0, 500, 501, line)
        delta.update_lines(0, 500, 501, line)

    b_work = baseline.stats.chars_tokenized - b_tok0
    d_work = delta.stats.chars_tokenized - d_tok0
    assert d_work < b_work * 0.02

    # 200 edit+undo pairs with auto_compact=False leave delta_buf empty
    no_cmp = create_engine("delta", IndexConfig(tau=0.10, auto_compact=False))
    no_cmp.bulk_load([big_file])
    for i in range(200):
        no_cmp.update_lines(0, 100, 101, [f"def temp_edit_{i}():\n"])
        no_cmp.update_lines(0, 100, 101, ["def function_line_0100(arg_100):\n"])
    assert no_cmp.buffer_entries == 0
    assert no_cmp.stats.cancelled_revert > 0

    # Rarest-first pruning (NFR-03): 200 docs share 'common_prefix_', only 1 has 'rare_xyz'
    docs = [f"common_prefix_item_{i}\n" for i in range(199)] + ["common_prefix_rare_xyz\n"]
    for name in ("baseline", "delta"):
        eng = create_engine(name, cfg)
        eng.bulk_load(docs)
        v0 = eng.stats.candidates_verified
        hits = eng.query("common_prefix_rare_xyz")
        assert hits == {199}
        assert eng.stats.candidates_verified - v0 == 1


def test_extra_5000_op_cancellation_fuzz_without_text_cache() -> None:
    """5,000-op high-cancellation fuzz run with cache_text=False and frequent compactions."""
    from dataclasses import replace

    from tests.fuzz.fuzzer import run_fuzz

    run_fuzz(
        seed=999,
        steps=5_000,
        tau=0.02,
        min_compact_entries=2,
        factories={
            "delta": lambda cfg: create_engine("delta", replace(cfg, cache_text=False)),
            "baseline": lambda cfg: create_engine("baseline", replace(cfg, cache_text=False)),
        },
    )


def test_trim_common_and_line_store_boundary_invariants() -> None:
    """Verify trim_common + LineStore on identical, empty, and non-LF inputs."""
    assert trim_common([], []) == (0, 0, [])
    assert trim_common(["a\n"], ["a\n"]) == (1, 1, [])
    store = LineStore(cache_text=False)
    store.add(0, "a\nb")
    res = store.replace_lines(0, 2, 2, ["c\n"])
    assert (res.start, res.end) == (1, 2)
    assert store.text(0) == "a\nbc\n"
