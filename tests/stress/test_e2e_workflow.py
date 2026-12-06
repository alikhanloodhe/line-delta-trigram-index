"""Stage 7: Complete end-to-end pipeline test (Git -> Bench CLI -> Plots -> Demo)."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from demo.logic import (
    apply_edit,
    build_demo_session,
    get_memory_snapshot,
    run_replay_commits,
    run_search,
    undo_last_edit,
)

from trigram_delta.bench import cli
from trigram_delta.bench.runner import resolve_results_dir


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
def test_complete_end_to_end_software_lifecycle(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Drive one real Git repository through CLI bench, summarize, plots, and demo logic."""
    if shutil.which("git") is None:
        pytest.skip("git executable not found")

    repo = tmp_path / "e2e_repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.name", "E2E")
    _git(repo, "config", "user.email", "e2e@example.com")
    _git(repo, "config", "core.autocrlf", "false")

    large_body = "".join(f"def e2e_func_{i:04d}(x):\n    return x + {i}\n" for i in range(500))
    (repo / "big.py").write_bytes(large_body.encode("utf-8"))
    (repo / "crlf.py").write_bytes(b"class CrlfE2E:\r\n    val = 1\r\n")
    (repo / "sep.py").write_bytes(b"sep = 'a\x0bb'\nuni = 'c" + "\u2028".encode("utf-8") + b"d'\n")
    (repo / "cr_acquire.py").write_bytes(b"ok = True\n")
    (repo / "bin_file.py").write_bytes(b"bin = b'\x00\x01'\n")
    _commit(repo, "base")

    main_branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD").decode("ascii").strip()

    # Branch & merge
    _git(repo, "checkout", "-b", "feat")
    (repo / "feat.py").write_bytes(b"def feature_token():\n    return 'feat_v1'\n")
    _commit(repo, "feat add")
    _git(repo, "checkout", main_branch)
    (repo / "crlf.py").write_bytes(b"class CrlfE2E:\r\n    val = 2\r\n")
    _commit(repo, "main edit crlf")
    _git(repo, "merge", "--no-ff", "feat", "-m", "merge feat")

    # Rename via git mv + lone-CR eviction + 1-line edit to 1,000-line big.py
    _git(repo, "mv", "feat.py", "feature_renamed.py")
    (repo / "cr_acquire.py").write_bytes(b"bad = 'x\ry'\n")
    lines = large_body.splitlines(keepends=False)
    lines[400] = "    return x + 99999"
    (repo / "big.py").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    _commit(repo, "rename, lone-cr eviction, and big.py 1-line edit")

    # Extra edits so query checkpoints fire repeatedly
    for step in range(4):
        lines[100 + step] = f"    return x + {5000 + step}"
        (repo / "big.py").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
        _commit(repo, f"edit big step {step}")

    cache_dir = tmp_path / "cache"
    out_root = tmp_path / "results"
    assert (
        cli.main(
            [
                "run",
                "--repo-path",
                str(repo),
                "--repo",
                "e2e",
                "--extensions",
                ".py",
                "--commits",
                "10",
                "--taus",
                "0.05,0.10",
                "--seed",
                "42",
                "--verify",
                "--include-ablation",
                "--cache-dir",
                str(cache_dir),
                "--out",
                str(out_root),
            ]
        )
        == 0
    )
    capsys.readouterr()

    run_dir = resolve_results_dir(out_root / "latest")
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["consistency_verified"] is True
    assert meta["filter_stats"]["lone_cr_evictions"] == 1
    assert meta["filter_stats"]["binary"] >= 1

    with (run_dir / "summary.csv").open("r", encoding="utf-8", newline="") as fh:
        summary = list(csv.DictReader(fh))
    assert len(summary) == 8  # 4 configs (including ablation) * 2 taus

    assert cli.main(["summarize", "--results", str(out_root / "latest")]) == 0
    assert "e2e" in capsys.readouterr().out

    try:
        import matplotlib  # noqa: F401

        has_mpl = True
    except ImportError:
        has_mpl = False
    rc_plot = cli.main(["plots", "--results", str(out_root / "latest")])
    if has_mpl:
        assert rc_plot == 0
        assert len(list((run_dir / "plots").glob("*.png"))) == 4
    else:
        assert rc_plot == 2

    # Demo lifecycle on the exact same repository
    session = build_demo_session(use_sandbox=False, repo_path=repo, base_offset=10, tau=0.10)
    assert run_search(session, "e2e_func_0400").parity is True
    assert run_search(session, "a\x0bb").parity is True
    edit_res = apply_edit(session, "big.py", 10, 11, "    return x + 777\n")
    assert edit_res.parity is True
    assert edit_res.delta.chars_tokenized < edit_res.baseline.chars_tokenized
    undo_res = undo_last_edit(session)
    assert undo_res is not None and undo_res.parity is True
    replay_pts = run_replay_commits(session, 10)
    assert len(replay_pts) > 0
    assert replay_pts[-1].delta_cum_tok < replay_pts[-1].baseline_cum_tok
    mem = get_memory_snapshot(session)
    assert mem.delta_main_bytes > mem.baseline_main_bytes > 0
    for eng in (session.oracle, session.baseline, session.delta):
        eng.audit()
