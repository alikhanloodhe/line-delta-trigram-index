"""Stage 4: Hostile diff parser fuzzing and Git replay chaos tests (DESIGN.md §6 M9)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from trigram_delta.core.config import IndexConfig
from trigram_delta.core.text import normalize
from trigram_delta.engines import create_engine
from trigram_delta.replay import (
    CommitStart,
    DiffParseError,
    EventBuilder,
    FileAdded,
    FileDeleted,
    GitError,
    GitRepo,
    ReplayDivergenceError,
    Replayer,
    ReplayFilter,
    parse_diff,
)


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


def test_parse_diff_hostile_and_boundary_payloads() -> None:
    """50+ hostile payloads fail loudly with DiffParseError; literal diff-in-hunk parses."""
    # Literal "+diff --git a/x b/x" inside a hunk body must NOT split the file block
    literal_diff_in_hunk = (
        b"diff --git a/test_doc.py b/test_doc.py\n"
        b"index 1111111..2222222 100644\n"
        b"--- a/test_doc.py\n"
        b"+++ b/test_doc.py\n"
        b"@@ -1 +1,2 @@\n"
        b"-old_line\n"
        b"+diff --git a/fake b/fake\n"
        b"+second_line\n"
    )
    patches = parse_diff(literal_diff_in_hunk)
    assert len(patches) == 1
    assert patches[0].path == "test_doc.py"
    assert patches[0].hunks[0].new_lines == ("diff --git a/fake b/fake\n", "second_line\n")

    # Filename containing " b/"
    weird_name = (
        b"diff --git a/dir b/file.py b/dir b/file.py\n"
        b"--- a/dir b/file.py\t\n"
        b"+++ b/dir b/file.py\t\n"
        b"@@ -1 +1 @@\n"
        b"-a\n"
        b"+b\n"
    )
    assert parse_diff(weird_name)[0].path == "dir b/file.py"

    # 10,000-line single-hunk diff
    big_hunk = (
        b"diff --git a/big.py b/big.py\n"
        b"new file mode 100644\n"
        b"--- /dev/null\n"
        b"+++ b/big.py\n"
        b"@@ -0,0 +1,10000 @@\n"
        + b"+x = 1\n" * 10_000
    )
    big_patches = parse_diff(big_hunk)
    assert len(big_patches[0].hunks[0].new_lines) == 10_000

    # Hostile malformed payloads must raise DiffParseError (never raw IndexError/ValueError)
    hostile_payloads = [
        bytes(range(256)),
        b"garbage line\n",
        b"diff --git\n",
        b"diff --git single_token\n",
        b"diff --git a/x b/x\nunknown_header_line\n",
        b"diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,5 +1,5 @@\n",
        b"diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,2 +1,1 @@\n-a\n",
        b"diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,1 +1,2 @@\n-a\n+b\n",
        b"diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ --1,1 +1,1 @@\n-a\n+b\n",
        (
            b"diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
            b"\\ No newline at end of file\n\\ No newline at end of file\n"
        ),
        b"diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n\\ No newline at end of file\n",
        b"diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n unexpected\n",
    ]
    for idx in range(40):
        hostile_payloads.append(
            f"diff --git a/f{idx} b/f{idx}\n--- a/f{idx}\n+++ b/f{idx}\n"
            f"@@ -1,{idx + 2} +1,1 @@\n-only_one\n+x\n".encode()
        )
    for payload in hostile_payloads:
        with pytest.raises(DiffParseError):
            parse_diff(payload)


@pytest.mark.git
def test_git_single_commit_empty_commits_octopus_merge_and_readd(tmp_path: Path) -> None:
    """Test single-commit repo, --allow-empty, 3-parent octopus merge, and delete->re-add."""
    if shutil.which("git") is None:
        pytest.skip("git executable not found")

    # 1. Single-commit repo (0 commits after base)
    single = tmp_path / "single"
    single.mkdir()
    _git(single, "init")
    _git(single, "config", "user.name", "QA")
    _git(single, "config", "user.email", "qa@example.com")
    (single / "a.py").write_bytes(b"x = 1\n")
    c0 = _commit(single, "only commit")

    s_repo = GitRepo(single)
    base, commits = s_repo.resolve_base_and_commits(10)
    assert base == c0
    assert commits == []
    assert s_repo.first_parent_commits(c0, 0) == []

    # 2. Rich repo with empty commit, octopus merge, delete->re-add, and sticky lone-CR
    repo_dir = tmp_path / "chaos_repo"
    repo_dir.mkdir()
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.name", "QA")
    _git(repo_dir, "config", "user.email", "qa@example.com")
    _git(repo_dir, "config", "core.autocrlf", "false")

    (repo_dir / "main.py").write_bytes(b"main_v = 1\n")
    (repo_dir / "readd.py").write_bytes(b"first_life = 1\n")
    (repo_dir / "sticky_cr.py").write_bytes(b"clean_init = 1\n")
    (repo_dir / "oversize.py").write_bytes(b"small_init = 1\n")
    base_sha = _commit(repo_dir, "base")

    main_branch = _git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD").decode("ascii").strip()

    # Empty commit
    _git(repo_dir, "commit", "--allow-empty", "-m", "empty commit")

    # Delete readd.py, make sticky_cr.py acquire lone CR, make oversize.py exceed 64 bytes
    (repo_dir / "readd.py").unlink()
    (repo_dir / "sticky_cr.py").write_bytes(b"bad = 'x\ry'\n")
    (repo_dir / "oversize.py").write_bytes(b"big = 1234567890\n" * 10)
    _commit(repo_dir, "delete and evict")

    # Delete sticky_cr.py and oversize.py, re-add readd.py cleanly
    (repo_dir / "sticky_cr.py").unlink()
    (repo_dir / "oversize.py").unlink()
    (repo_dir / "readd.py").write_bytes(b"second_life = 2\n")
    _commit(repo_dir, "delete evicted and readd normal")

    # Re-add sticky_cr.py cleanly (must remain excluded) and oversize.py cleanly (allowed!)
    (repo_dir / "sticky_cr.py").write_bytes(b"cleaned = True\n")
    (repo_dir / "oversize.py").write_bytes(b"small_again = 1\n")
    _commit(repo_dir, "readd sticky_cr and small oversize")

    # Two side branches + 3-parent octopus merge
    _git(repo_dir, "checkout", "-b", "b1")
    (repo_dir / "b1.py").write_bytes(b"b1 = 1\n")
    _commit(repo_dir, "branch 1")

    _git(repo_dir, "checkout", main_branch)
    _git(repo_dir, "checkout", "-b", "b2")
    (repo_dir / "b2.py").write_bytes(b"b2 = 2\n")
    _commit(repo_dir, "branch 2")

    _git(repo_dir, "checkout", main_branch)
    (repo_dir / "main.py").write_bytes(b"main_v = 2\n")
    _commit(repo_dir, "main edit before octopus")
    _git(repo_dir, "merge", "--no-ff", "b1", "b2", "-m", "octopus merge")

    (repo_dir / "b1.py").write_bytes(b"b1 = 99\n")
    (repo_dir / "b2.py").write_bytes(b"b2 = 99\n")
    _commit(repo_dir, "post-octopus edit")

    git_repo = GitRepo(repo_dir)
    base_res, commit_list = git_repo.resolve_base_and_commits(50)
    assert base_res == base_sha

    flt = ReplayFilter(extensions=[".py"], max_file_bytes=64)
    for eng_name in ("oracle", "baseline", "delta"):
        builder = EventBuilder(git_repo, base_res, commit_list, flt)
        eng = create_engine(eng_name, IndexConfig(tau=0.05, min_compact_entries=4))
        rep = Replayer(eng, "hunk" if eng_name == "delta" else "file")
        rep.replay_all(builder, verify_every=1, audit_at_end=True)

        assert "readd.py" in rep.path_to_fid
        assert "b1.py" in rep.path_to_fid
        assert "b2.py" in rep.path_to_fid
        assert "oversize.py" in rep.path_to_fid
        assert "sticky_cr.py" not in rep.path_to_fid
        for path, fid in rep.path_to_fid.items():
            expected = normalize(_git(repo_dir, "show", f"HEAD:{path}").decode("utf-8"))
            assert eng.file_text(fid) == expected


@pytest.mark.git
def test_cat_file_batch_300_files_no_deadlock(tmp_path: Path) -> None:
    """Streaming 300 blobs in one git cat-file --batch call never deadlocks."""
    if shutil.which("git") is None:
        pytest.skip("git executable not found")

    repo_dir = tmp_path / "many_blobs"
    repo_dir.mkdir()
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.name", "QA")
    _git(repo_dir, "config", "user.email", "qa@example.com")

    for i in range(300):
        (repo_dir / f"file_{i:03d}.py").write_bytes(
            f"# file {i}\nval_{i} = '{'x' * 500}'\n".encode()
        )
    c0 = _commit(repo_dir, "300 files")

    repo = GitRepo(repo_dir)
    paths = repo.list_files(c0)
    assert len(paths) == 300
    blobs = list(repo.read_blobs(c0, paths))
    assert len(blobs) == 300
    assert blobs[0][0] == "file_000.py"
    assert blobs[-1][0] == "file_299.py"


@pytest.mark.git
def test_replay_error_contracts_and_flask_cache_verify(tmp_path: Path) -> None:
    """Verify GitError, RuntimeError, ValueError, and ReplayDivergenceError contracts."""
    if shutil.which("git") is None:
        pytest.skip("git executable not found")

    repo_dir = tmp_path / "err_repo"
    repo_dir.mkdir()
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.name", "QA")
    _git(repo_dir, "config", "user.email", "qa@example.com")
    (repo_dir / "a.py").write_bytes(b"line0\n")
    c0 = _commit(repo_dir, "c0")
    (repo_dir / "a.py").write_bytes(b"line0\nline1\n")
    c1 = _commit(repo_dir, "c1")

    repo = GitRepo(repo_dir)
    with pytest.raises(GitError):
        repo.resolve_rev("deadbeef" * 5)
    with pytest.raises(GitError):
        list(repo.read_blobs(c0, ["nonexistent.py"]))
    with pytest.raises(ValueError):
        repo.first_parent_commits(c0, -1)
    with pytest.raises(ValueError):
        repo.resolve_base_and_commits(-1)

    b = EventBuilder(repo, c0, [c1])
    with pytest.raises(RuntimeError):
        list(b.iter_events())
    b.load_base()
    with pytest.raises(RuntimeError):
        b.load_base()
    with pytest.raises(ReplayDivergenceError):
        b.shadow_text("not_tracked.py")

    eng = create_engine("delta")
    rep = Replayer(eng, "hunk")
    with pytest.raises(ValueError):
        rep.verify_against(lambda _p: "", sample_size=-1)
    with pytest.raises(ValueError):
        rep.replay_all(b, verify_every=-1)

    # Corrupt duplicate FileAdded raises ReplayDivergenceError
    rep.load_base([("a.py", "line0\n")])
    rep.apply(CommitStart(0, c1))
    with pytest.raises(ReplayDivergenceError):
        rep.apply(FileAdded("a.py", "dup\n"))
    with pytest.raises(ReplayDivergenceError):
        rep.apply(FileDeleted("missing.py"))

    # Verify real local flask clone + cache replays cleanly if present
    flask_repo = Path("benchmarks/repos/flask")
    flask_cache = Path("benchmarks/cache/flask")
    if flask_repo.is_dir() and flask_cache.is_dir():
        fr = GitRepo(flask_repo, cache_dir=flask_cache)
        fb, fcommits = fr.resolve_base_and_commits(25)
        fb_builder = EventBuilder(fr, fb, fcommits, ReplayFilter(extensions=[".py"]))
        feng = create_engine("delta", IndexConfig(tau=0.10))
        Replayer(feng, "hunk").replay_all(fb_builder, verify_every=5, audit_at_end=True)
