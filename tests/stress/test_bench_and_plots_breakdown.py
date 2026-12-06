"""Stage 5: Benchmark harness, deep_sizeof memory, metrics, CLI, and plots breakdown tests."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import tracemalloc
from pathlib import Path

import pytest

from trigram_delta.bench import cli
from trigram_delta.bench.memory import deep_sizeof, trace_peak_memory
from trigram_delta.bench.metrics import percentile
from trigram_delta.bench.plots import PLOT_DPI, generate_all_plots
from trigram_delta.bench.runner import (
    ABLATION_ENGINE_CONFIG,
    DEFAULT_ENGINE_CONFIGS,
    BenchmarkConsistencyError,
    BenchmarkError,
    RepoSpec,
    load_benchmark_config,
    run_repo_benchmark,
)
from trigram_delta.core.config import IndexConfig
from trigram_delta.core.protocol import TrigramIndex
from trigram_delta.engines import create_engine


def _git(repo: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        check=True,
    ).stdout


def _commit(repo: Path, msg: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", msg)
    return _git(repo, "rev-parse", "HEAD").decode("ascii").strip()


@pytest.mark.git
def test_degenerate_zero_matching_files_and_zero_modify_benchmarks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """0-matching-extension repo and 0-modify/0-compaction repo run & plot without crashes."""
    if shutil.which("git") is None:
        pytest.skip("git executable not found")

    # 1. Repo with ONLY .md files when filtering .py -> 0 base files, 0 events, 0 queries
    md_repo = tmp_path / "md_only"
    md_repo.mkdir()
    _git(md_repo, "init")
    _git(md_repo, "config", "user.name", "QA")
    _git(md_repo, "config", "user.email", "qa@example.com")
    (md_repo / "README.md").write_bytes(b"# hello\n")
    _commit(md_repo, "base")
    (md_repo / "README.md").write_bytes(b"# hello world\n")
    _commit(md_repo, "edit md")

    out_md = run_repo_benchmark(
        RepoSpec("md_only", str(md_repo), (".py",)),
        md_repo,
        tmp_path / "cache_md",
        tmp_path / "res_md",
        commits=5,
        taus=(0.07,),
        verify=True,
    )
    assert cli.main(["summarize", "--results", str(out_md)]) == 0
    capsys.readouterr()

    # 2. Repo with ONLY add + delete commits (0 modify, 0 compactions) and single tau=0.07
    add_del_repo = tmp_path / "add_del"
    add_del_repo.mkdir()
    _git(add_del_repo, "init")
    _git(add_del_repo, "config", "user.name", "QA")
    _git(add_del_repo, "config", "user.email", "qa@example.com")
    (add_del_repo / "base.py").write_bytes(b"def base_token():\n    return 1\n")
    _commit(add_del_repo, "base")
    for i in range(6):
        p = add_del_repo / f"f_{i}.py"
        p.write_bytes(f"def added_{i}():\n    return {i}\n".encode())
        _commit(add_del_repo, f"add {i}")
    (add_del_repo / "f_0.py").unlink()
    _commit(add_del_repo, "delete 0")

    out_ad = run_repo_benchmark(
        RepoSpec("add_del", str(add_del_repo), (".py",)),
        add_del_repo,
        tmp_path / "cache_ad",
        tmp_path / "res_ad",
        commits=10,
        taus=(0.07,),
        configs=(*DEFAULT_ENGINE_CONFIGS, ABLATION_ENGINE_CONFIG),
        verify=True,
    )
    with (out_ad / "summary.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4  # 3 defaults + ablation

    mpl = pytest.importorskip("matplotlib")
    del mpl
    import matplotlib.pyplot as plt

    for rdir in (out_md, out_ad):
        pngs = generate_all_plots(rdir)
        assert len(pngs) == 4
        for p in pngs:
            assert p.is_file()
            assert p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
            assert p.stat().st_size > 5_000
    assert len(plt.get_fignums()) == 0
    assert PLOT_DPI == 300


def test_deep_sizeof_cycles_slotted_chains_and_tracemalloc_cleanup() -> None:
    """Mutual cycles, 10k slotted depth, 100x shared refs, and tracemalloc exception cleanup."""
    d1: dict[str, object] = {}
    d2: dict[str, object] = {"back": d1}
    d1["fwd"] = d2
    assert deep_sizeof(d1) == (
        sys.getsizeof(d1) + sys.getsizeof(d2) + sys.getsizeof("fwd") + sys.getsizeof("back")
    )

    class _Chain:
        __slots__ = ("nxt", "val")

        def __init__(self, val: int, nxt: _Chain | None = None) -> None:
            self.val = val
            self.nxt = nxt

    head = _Chain(0)
    cur = head
    for i in range(1, 10_000):
        nxt = _Chain(i)
        cur.nxt = nxt
        cur = nxt
    assert deep_sizeof(head) > 10_000 * sys.getsizeof(head)

    huge = "z" * 1_000_000
    shared_100 = [huge] * 100
    shared_1 = [huge]
    assert deep_sizeof(shared_100) - deep_sizeof(shared_1) < 2_000

    assert not tracemalloc.is_tracing()
    with pytest.raises(RuntimeError, match="boom"):
        trace_peak_memory(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert not tracemalloc.is_tracing()


def test_cli_error_paths_and_help_subprocesses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Malformed configs, bad flags, missing results, and blocked matplotlib exit cleanly."""
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(BenchmarkError):
        load_benchmark_config(bad_json)

    assert cli.main(["run", "--config", str(bad_json)]) == 1
    assert cli.main(["run", "--config", "benchmarks/repos.json", "--repo", "no_such_repo"]) == 1
    assert cli.main(["run", "--repo-path", str(tmp_path), "--taus", "0,1.5"]) == 1
    assert cli.main(["summarize", "--results", str(tmp_path / "missing_dir")]) == 1
    capsys.readouterr()

    # Subprocess --help verification
    for args in (
        ["-m", "trigram_delta.bench", "--help"],
        ["-m", "trigram_delta.bench", "run", "--help"],
        ["-m", "trigram_delta.bench", "summarize", "--help"],
        ["-m", "trigram_delta.bench", "plots", "--help"],
    ):
        proc = subprocess.run([sys.executable, *args], capture_output=True, check=False)
        assert proc.returncode == 0

    # CLI plots with matplotlib blocked exits cleanly with code 2
    res_dir = tmp_path / "fake_res"
    res_dir.mkdir()
    (res_dir / "meta.json").write_text(json.dumps({"repo": "x"}) + "\n", encoding="utf-8")
    events_hdr = (
        "config_id,engine,tau,mode,commit_index,commit_sha,event_kind,path,fid,file_lines,"
        "file_chars,hunks,changed_chars,latency_ns,compactions_triggered,compaction_ns,"
        "buffer_entries,main_entries,chars_tokenized_delta\n"
    )
    queries_hdr = (
        "config_id,engine,tau,mode,checkpoint_event_idx,commit_index,query_id,query_class,"
        "latency_ns,result_count,result_hash\n"
    )
    memory_hdr = (
        "config_id,engine,tau,mode,base_main_bytes,base_store_bytes,base_store_cache_bytes,"
        "end_main_bytes,end_buffer_bytes,end_store_bytes,end_store_cache_bytes,"
        "peak_buffer_bytes,peak_buffer_entries,tracemalloc_current_bytes,"
        "tracemalloc_peak_bytes\n"
    )
    for name, hdr in (
        ("events.csv", events_hdr),
        ("queries.csv", queries_hdr),
        ("memory.csv", memory_hdr),
    ):
        (res_dir / name).write_text(hdr, encoding="utf-8")

    proc_mpl = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules['matplotlib'] = None; "
                "from trigram_delta.bench import cli; "
                f"raise SystemExit(cli.main(['plots', '--results', {str(res_dir)!r}]))"
            ),
        ],
        capture_output=True,
        check=False,
    )
    assert proc_mpl.returncode == 2
    assert b"matplotlib is required" in proc_mpl.stderr


@pytest.mark.git
def test_oracle_consistency_mismatch_raises(tmp_path: Path) -> None:
    """Tampering specifically with Oracle query output raises BenchmarkConsistencyError."""
    if shutil.which("git") is None:
        pytest.skip("git executable not found")

    repo = tmp_path / "tamper_repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.name", "QA")
    _git(repo, "config", "user.email", "qa@example.com")
    (repo / "a.py").write_bytes(b"def alpha():\n    return 1\n")
    _commit(repo, "c0")
    for i in range(2, 8):
        (repo / "a.py").write_bytes(f"def alpha():\n    return {i}\n".encode())
        _commit(repo, f"c{i}")

    class _TamperedOracle:
        def __init__(self, inner: TrigramIndex) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

        def query(self, pattern: str) -> set[int]:
            res = set(self._inner.query(pattern))
            return res | {42_424}

    def _factory(name: str, cfg: IndexConfig | None = None) -> TrigramIndex:
        eng = create_engine(name, cfg)
        if name == "oracle":
            return _TamperedOracle(eng)  # type: ignore[return-value]
        return eng

    with pytest.raises(BenchmarkConsistencyError):
        run_repo_benchmark(
            RepoSpec("tamper", str(repo), (".py",)),
            repo,
            tmp_path / "c",
            tmp_path / "r",
            commits=6,
            taus=(0.10,),
            engine_factory=_factory,
        )


def test_percentile_boundary_values() -> None:
    assert percentile([5, 1, 9], 0.0) == 1.0
    assert percentile([5, 1, 9], 100.0) == 9.0
    with pytest.raises(ValueError):
        percentile([1], -1.0)
