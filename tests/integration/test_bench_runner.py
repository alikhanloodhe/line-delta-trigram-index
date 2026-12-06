"""End-to-end integration tests for M10 ``bench/runner.py`` and ``bench/cli.py``."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from trigram_delta.bench import cli
from trigram_delta.bench.runner import (
    BenchmarkConsistencyError,
    RepoSpec,
    load_benchmark_config,
    resolve_results_dir,
    run_repo_benchmark,
)
from trigram_delta.core.config import IndexConfig
from trigram_delta.core.protocol import TrigramIndex
from trigram_delta.engines import create_engine


def _git(repo: Path, *args: str) -> bytes:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        check=True,
    )
    return proc.stdout


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD").decode("ascii").strip()


def _build_bench_repo(tmp_path: Path) -> Path:
    """Create a real Git repo with 13 commits (base + 12 replay commits) and sizable files."""
    repo = tmp_path / "mini_bench_repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.name", "Bench Test")
    _git(repo, "config", "user.email", "bench@example.com")
    _git(repo, "config", "core.autocrlf", "false")

    def _big_module(prefix: str, version: int) -> str:
        lines = [f"def {prefix}_header_{version}():\n", f"    return '{prefix}_{version}'\n"]
        for i in range(80):
            lines.append(
                f"def {prefix}_helper_{i:02d}(value_{i}):\n"
                f"    return value_{i} + {i}\n"
            )
        return "".join(lines)

    (repo / "mod_a.py").write_bytes(_big_module("alpha", 0).encode("utf-8"))
    (repo / "mod_b.py").write_bytes(_big_module("beta", 0).encode("utf-8"))
    (repo / "mod_c.py").write_bytes(_big_module("gamma", 0).encode("utf-8"))
    (repo / "README.md").write_bytes(b"# ignored\n")
    _commit(repo, "base")

    # 8 single-line / small edits to mod_a and mod_b
    for step in range(1, 9):
        target = repo / ("mod_a.py" if step % 2 == 1 else "mod_b.py")
        prefix = "alpha" if step % 2 == 1 else "beta"
        target.write_bytes(_big_module(prefix, step).encode("utf-8"))
        _commit(repo, f"edit step {step}")

    # Commit 9: add a new file
    (repo / "extra.py").write_bytes(_big_module("extra", 1).encode("utf-8"))
    _commit(repo, "add extra.py")

    # Branch + merge (commits 10 & 11)
    main_branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD").decode("ascii").strip()
    _git(repo, "checkout", "-b", "topic")
    (repo / "topic_mod.py").write_bytes(_big_module("topic", 1).encode("utf-8"))
    _commit(repo, "topic branch add")
    _git(repo, "checkout", main_branch)
    (repo / "mod_c.py").write_bytes(_big_module("gamma", 99).encode("utf-8"))
    _commit(repo, "main branch edit")
    _git(repo, "merge", "--no-ff", "topic", "-m", "merge topic")

    # Commit 12: delete extra.py
    (repo / "extra.py").unlink()
    _commit(repo, "delete extra.py")

    return repo


def test_repos_json_config_loads() -> None:
    cfg = load_benchmark_config(Path("benchmarks/repos.json"))
    assert cfg.commits == 1000
    assert cfg.seed == 42
    assert cfg.taus == (0.02, 0.05, 0.10, 0.20)
    assert [r.name for r in cfg.repos] == ["flask", "requests", "redis"]


@pytest.mark.git
def test_bench_cli_run_determinism_and_summarize(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    if shutil.which("git") is None:
        pytest.skip("git executable not found")

    repo_dir = _build_bench_repo(tmp_path)
    cache_dir = tmp_path / "cache"
    out_root = tmp_path / "results"

    rc1 = cli.main(
        [
            "run",
            "--repo-path",
            str(repo_dir),
            "--repo",
            "mini",
            "--extensions",
            ".py",
            "--commits",
            "12",
            "--taus",
            "0.05,0.10",
            "--seed",
            "42",
            "--verify",
            "--cache-dir",
            str(cache_dir),
            "--out",
            str(out_root),
        ]
    )
    assert rc1 == 0
    capsys.readouterr()

    run1_dir = resolve_results_dir(out_root / "latest")
    assert run1_dir.is_dir()
    assert (run1_dir / "plots").is_dir()

    expected_files = (
        "meta.json",
        "queries.json",
        "events.csv",
        "queries.csv",
        "memory.csv",
        "summary.csv",
    )
    for fname in expected_files:
        fpath = run1_dir / fname
        assert fpath.is_file()
        assert fpath.stat().st_size > 0

    meta = json.loads((run1_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["repo"] == "mini"
    assert meta["commits_replayed"] == 12
    assert meta["seed"] == 42
    assert meta["taus"] == [0.05, 0.1]
    assert meta["consistency_verified"] is True

    with (run1_dir / "summary.csv").open("r", encoding="utf-8", newline="") as fh:
        summary_rows1 = list(csv.DictReader(fh))
    assert len(summary_rows1) == 6  # 3 configs * 2 taus

    with (run1_dir / "memory.csv").open("r", encoding="utf-8", newline="") as fh:
        mem_rows1 = list(csv.DictReader(fh))
    assert len(mem_rows1) == 6
    for mrow in mem_rows1:
        assert int(mrow["tracemalloc_peak_bytes"]) > 0
        assert int(mrow["end_main_bytes"]) > 0
        assert int(mrow["end_store_bytes"]) > 0

    with (run1_dir / "queries.csv").open("r", encoding="utf-8", newline="") as fh:
        q_rows1 = list(csv.DictReader(fh))
    assert any(r["config_id"] == "oracle" for r in q_rows1)
    assert any(r["config_id"] == "baseline-file" for r in q_rows1)
    assert any(r["config_id"] == "delta-hunk" for r in q_rows1)

    with (run1_dir / "events.csv").open("r", encoding="utf-8", newline="") as fh:
        ev_rows1 = list(csv.DictReader(fh))
    assert len(ev_rows1) > 0

    # Verify delta-hunk tokenizes starkly fewer chars than baseline-file.
    by_cfg = {(r["config_id"], float(r["tau"])): r for r in summary_rows1}
    delta_tok = int(by_cfg[("delta-hunk", 0.05)]["chars_tokenized_total"])
    base_tok = int(by_cfg[("baseline-file", 0.05)]["chars_tokenized_total"])
    assert delta_tok < base_tok // 3

    # Run a second time with the same seed and verify determinism (NFR-04).
    rc2 = cli.main(
        [
            "run",
            "--repo-path",
            str(repo_dir),
            "--repo",
            "mini",
            "--extensions",
            ".py",
            "--commits",
            "12",
            "--taus",
            "0.05,0.10",
            "--seed",
            "42",
            "--cache-dir",
            str(cache_dir),
            "--out",
            str(out_root),
        ]
    )
    assert rc2 == 0
    capsys.readouterr()

    run2_dir = resolve_results_dir(out_root / "latest")
    assert run2_dir != run1_dir
    assert (run2_dir / "queries.json").read_text(encoding="utf-8") == (
        run1_dir / "queries.json"
    ).read_text(encoding="utf-8")

    with (run2_dir / "queries.csv").open("r", encoding="utf-8", newline="") as fh:
        q_rows2 = list(csv.DictReader(fh))
    hashes1 = [
        (r["config_id"], r["tau"], r["checkpoint_event_idx"], r["query_id"], r["result_hash"])
        for r in q_rows1
    ]
    hashes2 = [
        (r["config_id"], r["tau"], r["checkpoint_event_idx"], r["query_id"], r["result_hash"])
        for r in q_rows2
    ]
    assert hashes1 == hashes2

    with (run2_dir / "summary.csv").open("r", encoding="utf-8", newline="") as fh:
        summary_rows2 = list(csv.DictReader(fh))
    det_fields = (
        "config_id",
        "tau",
        "events_total",
        "chars_tokenized_total",
        "compactions",
        "buffer_writes_total",
        "peak_buffer_entries",
        "cancelled_local",
        "cancelled_revert",
    )
    for r1, r2 in zip(summary_rows1, summary_rows2, strict=True):
        for field in det_fields:
            assert r1[field] == r2[field]

    # Summarize CLI works via latest pointer
    rc_sum = cli.main(["summarize", "--results", str(out_root / "latest")])
    assert rc_sum == 0
    sum_out = capsys.readouterr().out
    assert "Benchmark Summary" in sum_out
    assert "delta-hunk" in sum_out
    assert "baseline-file" in sum_out

    # Plots subcommand generates all 4 PNGs when matplotlib is available, or exits 2 cleanly
    try:
        import matplotlib  # noqa: F401

        has_mpl = True
    except ImportError:
        has_mpl = False

    rc_plot = cli.main(["plots", "--results", str(out_root / "latest")])
    if has_mpl:
        assert rc_plot == 0
        plot_out = capsys.readouterr().out
        for fname in (
            "plot1_edit_latency_vs_length.png",
            "plot2_compaction_vs_commit.png",
            "plot3_memory_breakdown.png",
            "plot4_query_latency.png",
        ):
            assert fname in plot_out
            assert (run2_dir / "plots" / fname).is_file()
    else:
        assert rc_plot == 2


@pytest.mark.git
def test_consistency_mismatch_raises_error(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git executable not found")

    repo_dir = _build_bench_repo(tmp_path)

    class _BrokenDeltaWrapper:
        """Wraps a real delta engine but drops one result on query to verify detection."""

        def __init__(self, inner: TrigramIndex) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

        def query(self, pattern: str) -> set[int]:
            res = set(self._inner.query(pattern))
            if res:
                res.pop()
                return res
            return {999_999}

    def _broken_factory(name: str, cfg: IndexConfig | None = None) -> TrigramIndex:
        eng = create_engine(name, cfg)
        if name == "delta":
            return _BrokenDeltaWrapper(eng)  # type: ignore[return-value]
        return eng

    spec = RepoSpec(name="mini", url=str(repo_dir), extensions=(".py",))
    with pytest.raises(BenchmarkConsistencyError, match="query result mismatch"):
        run_repo_benchmark(
            spec,
            repo_dir,
            tmp_path / "cache",
            tmp_path / "results",
            commits=12,
            taus=(0.10,),
            seed=42,
            engine_factory=_broken_factory,
        )
