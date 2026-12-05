"""Differential fuzz tests: every engine against the oracle (DESIGN.md §10.3, build step S7).

The default suite runs seed 42 for 3,000 operations. Seeds 1-20 with 10,000 operations each are
marked ``slow`` (``make fuzz``). The last tests check that the fuzzer itself has teeth: it must
catch deliberately broken engines and report how to reproduce the failure.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from fuzzer import FuzzFailure, main, run_fuzz

from trigram_delta.core.config import IndexConfig
from trigram_delta.core.text import boundary_context
from trigram_delta.engines import LineDeltaIndex

STEPS = 3000
CHECKPOINT_EVERY = 30
QUERIES = 12


def test_fuzz_seed_42() -> None:
    """S7 DoD: 3,000 operations at seed 42, zero mismatches against the oracle."""
    report = run_fuzz(42, STEPS, checkpoint_every=CHECKPOINT_EVERY)
    assert report.steps == STEPS
    assert sum(report.ops.values()) == STEPS
    assert set(report.ops) == {
        "update_lines",
        "update_file_full",
        "add_file",
        "delete_file",
        "compact",
    }
    # 1 initial + 1 per checkpoint + 1 final round of queries.
    assert report.queries_checked == QUERIES * (STEPS // CHECKPOINT_EVERY + 2)
    # Compactions must actually happen often, or the run would not exercise them.
    assert report.compactions["delta"] >= 100
    assert report.compactions["baseline"] >= 100


@pytest.mark.slow
@pytest.mark.parametrize("seed", range(1, 21))
def test_fuzz_slow_seeds(seed: int) -> None:
    report = run_fuzz(seed, 10_000)
    assert report.steps == 10_000


def test_fuzz_is_deterministic() -> None:
    a = run_fuzz(7, 400)
    b = run_fuzz(7, 400)
    assert (a.ops, a.queries_checked, a.audits, a.compactions) == (
        b.ops,
        b.queries_checked,
        b.audits,
        b.compactions,
    )


def test_fuzz_with_auto_compaction_effectively_off() -> None:
    """A large trigger: the buffer grows for the whole run and is merged once at the end."""
    report = run_fuzz(3, 600, min_compact_entries=1_000_000)
    assert report.compactions["delta"] <= report.ops["compact"] + 1


def test_cli_entry_point(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--seed", "5", "--steps", "60"]) == 0
    assert "0 mismatches" in capsys.readouterr().out


# --------------------------------------------------------------------------- fuzzer has teeth


class _DropsAResult(LineDeltaIndex):
    """Broken: silently loses the smallest fid whenever a query has several results."""

    def query(self, pattern: str) -> set[int]:
        result = super().query(pattern)
        if len(result) > 1:
            result.discard(min(result))
        return result


class _NoBoundaryContext(LineDeltaIndex):
    """Broken: tokenizes only the replaced lines, forgetting the 2-char contexts (risk R-01)."""

    def update_lines(self, fid: int, start: int, end: int, new_lines: Sequence[str]) -> None:
        sp = self._store.replace_lines(fid, start, end, new_lines)
        chunks = self._store.chunks(fid)
        left, right = boundary_context(chunks, sp.start, sp.start + sp.new_line_count)
        old_slice = sp.old_window[len(left) : len(sp.old_window) - len(right)]
        new_slice = sp.new_window[len(left) : len(sp.new_window) - len(right)]
        self._apply_window_delta(fid, old_slice, new_slice)
        self.stats.line_edits += 1
        self._maybe_compact()


class _ForgetsDeletes(LineDeltaIndex):
    """Broken: removes the text but leaves the file's postings live."""

    def delete_file(self, fid: int) -> None:
        self._store.remove(fid)
        self.stats.deletes += 1


@pytest.mark.parametrize("broken", [_DropsAResult, _NoBoundaryContext, _ForgetsDeletes])
def test_fuzzer_catches_broken_engine(broken: type[LineDeltaIndex]) -> None:
    def factory(config: IndexConfig) -> LineDeltaIndex:
        return broken(config)

    with pytest.raises(FuzzFailure) as info:
        run_fuzz(42, STEPS, factories={"broken": factory})
    message = str(info.value)
    assert "seed=42 step=" in message
    assert "operations (oldest first)" in message
    assert "reproduce: python tests/fuzz/fuzzer.py --seed 42 --steps" in message
