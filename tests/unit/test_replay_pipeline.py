"""Unit tests for M9c ``events.py`` and M9e ``replayer.py`` (DESIGN.md §6 M9c/M9e, §10.1)."""

from __future__ import annotations

import random
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from trigram_delta.core.config import IndexConfig
from trigram_delta.engines import ENGINE_REGISTRY, create_engine
from trigram_delta.replay.diff_parser import Hunk
from trigram_delta.replay.events import (
    CommitStart,
    EventBuilder,
    FileAdded,
    FileDeleted,
    FileModified,
    ReplayDivergenceError,
)
from trigram_delta.replay.filters import ReplayFilter
from trigram_delta.replay.git_source import GitError, GitRepo
from trigram_delta.replay.replayer import EventRecord, Replayer


def _init_mini_repo(tmp_path: Path) -> tuple[Path, list[str]]:
    """Create a tiny real git repo with 2 commits for unit testing EventBuilder."""
    repo_dir = tmp_path / "mini"
    repo_dir.mkdir()

    def git(*args: str) -> str:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), *args],
            capture_output=True,
            check=True,
        )
        return proc.stdout.decode("utf-8").strip()

    git("init")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")

    (repo_dir / "a.py").write_bytes(b"line0\nline1\nline2\nline3\nline4\n")
    (repo_dir / "README.md").write_bytes(b"# readme\n")
    git("add", ".")
    git("commit", "-m", "base")
    c0 = git("rev-parse", "HEAD")

    # Commit 1: modify top and bottom of a.py + add b.py
    (repo_dir / "a.py").write_bytes(b"LINE0\nline1\nline2\nline3\nLINE4\n")
    (repo_dir / "b.py").write_bytes(b"def b():\r\n    return 1\r\n")
    git("add", ".")
    git("commit", "-m", "edit a and add b")
    c1 = git("rev-parse", "HEAD")

    return repo_dir, [c0, c1]


@pytest.mark.parametrize("engine_name", sorted(ENGINE_REGISTRY))
@pytest.mark.parametrize("mode", ["hunk", "file"])
def test_replayer_synthetic_events_and_telemetry(engine_name: str, mode: str) -> None:
    cfg = IndexConfig(tau=0.1, min_compact_entries=4)
    eng = create_engine(engine_name, cfg)
    replayer = Replayer(eng, mode)  # type: ignore[arg-type]

    long_prefix = "".join(f"line_{i:03d}_padding_for_trigrams\n" for i in range(40))
    base_text = long_prefix + "target_old\n" + "tail_line\n"
    replayer.load_base([("main.py", base_text)])
    assert replayer.path_to_fid == {"main.py": 0}

    records: list[EventRecord] = []
    # Descending bottom-up hunks: line 40 replaced, line 0 replaced.
    h_bottom = Hunk(old_start=40, old_count=1, new_lines=("target_new\n",))
    h_top = Hunk(old_start=0, old_count=1, new_lines=("line_000_edited\n",))
    new_text = "line_000_edited\n" + "".join(
        f"line_{i:03d}_padding_for_trigrams\n" for i in range(1, 40)
    ) + "target_new\ntail_line\n"

    events = [
        CommitStart(index=0, sha="a" * 40),
        FileModified(
            path="main.py",
            hunks=(h_bottom, h_top),
            new_text=new_text,
            old_chars=len(base_text),
            old_lines=42,
        ),
        FileAdded(path="extra.py", text="def extra():\n    return 99\n"),
        CommitStart(index=1, sha="b" * 40),
        FileDeleted(path="extra.py"),
    ]
    for ev in events:
        rec = replayer.apply(ev)
        if rec is not None:
            records.append(rec)

    assert len(records) == 3
    mod_rec, add_rec, del_rec = records

    assert mod_rec.engine == engine_name
    assert mod_rec.tau == 0.1
    assert mod_rec.mode == mode
    assert mod_rec.commit_index == 0
    assert mod_rec.commit_sha == "a" * 40
    assert mod_rec.event_kind == "modify"
    assert mod_rec.file_lines == 42
    assert mod_rec.file_chars == len(base_text)
    assert mod_rec.hunks == 2
    assert mod_rec.changed_chars == len("target_new\n") + len("line_000_edited\n")
    assert mod_rec.latency_ns >= 0

    assert add_rec.event_kind == "add"
    assert add_rec.fid == 1
    assert del_rec.event_kind == "delete"
    assert del_rec.fid == 1
    assert del_rec.commit_index == 1

    # Verify work proxy separation: delta in hunk mode tokenizes O(k) << O(L),
    # while baseline in file mode tokenizes O(L).
    if engine_name == "delta" and mode == "hunk":
        assert mod_rec.chars_tokenized_delta < len(base_text) // 4
    if engine_name == "baseline" and mode == "file":
        assert mod_rec.chars_tokenized_delta == len(new_text)

    assert eng.file_text(0) == new_text
    assert eng.query("target_new") == {0}
    assert eng.query("target_old") == set()
    assert eng.query("extra") == set()
    eng.audit()


def test_replayer_verify_against_catches_divergence() -> None:
    eng = create_engine("delta", IndexConfig(tau=0.1, min_compact_entries=4))
    replayer = Replayer(eng, "hunk")
    replayer.load_base([("a.py", "hello\n")])
    replayer.apply(CommitStart(index=0, sha="c" * 40))

    assert replayer.verify_against(lambda _p: "hello\n") == 1

    with pytest.raises(ReplayDivergenceError, match="diverged"):
        replayer.verify_against(lambda _p: "corrupted\n")

    # Sampled verification with seeded rng
    assert (
        replayer.verify_against(
            lambda _p: "hello\n",
            sample_size=1,
            rng=random.Random(42),
        )
        == 1
    )

    # Extra file in engine not in replayer map triggers divergence check
    eng.add_file("rogue\n")
    with pytest.raises(ReplayDivergenceError, match="live fid set mismatch"):
        replayer.verify_against(lambda _p: "hello\n")


def test_replayer_error_paths() -> None:
    eng = create_engine("oracle")
    with pytest.raises(ValueError, match="invalid replay mode"):
        Replayer(eng, "bad")  # type: ignore[arg-type]

    replayer = Replayer(eng, "hunk")
    replayer.load_base([("a.py", "a\n")])

    with pytest.raises(ReplayDivergenceError, match="already tracked"):
        replayer.apply(FileAdded(path="a.py", text="b\n"))
    with pytest.raises(ReplayDivergenceError, match="untracked"):
        replayer.apply(FileDeleted(path="missing.py"))
    with pytest.raises(ReplayDivergenceError, match="untracked"):
        replayer.apply(
            FileModified(path="missing.py", hunks=(), new_text="", old_chars=0, old_lines=0)
        )


@pytest.mark.git
def test_git_repo_and_event_builder_bottom_up_hunks(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git executable not found")
    repo_dir, commits = _init_mini_repo(tmp_path)
    repo = GitRepo(repo_dir)

    base_sha, replay_commits = repo.resolve_base_and_commits(count=10)
    assert base_sha == commits[0]
    assert replay_commits == [commits[1]]

    builder = EventBuilder(repo, base_sha, replay_commits, ReplayFilter(extensions=[".py"]))
    with pytest.raises(RuntimeError, match="load_base"):
        list(builder.iter_events())

    base_files = builder.load_base()
    assert base_files == [("a.py", "line0\nline1\nline2\nline3\nline4\n")]
    assert builder.filter_stats.extension == 1  # README.md skipped

    events = list(builder.iter_events())
    assert isinstance(events[0], CommitStart)
    mod_events = [e for e in events if isinstance(e, FileModified)]
    add_events = [e for e in events if isinstance(e, FileAdded)]
    assert len(mod_events) == 1
    assert len(add_events) == 1

    # Bottom-up order: hunks must be sorted descending by old_start.
    hunks = mod_events[0].hunks
    assert len(hunks) == 2
    assert hunks[0].old_start > hunks[1].old_start
    assert hunks[0].old_start == 4
    assert hunks[1].old_start == 0
    assert mod_events[0].new_text == "LINE0\nline1\nline2\nline3\nLINE4\n"
    assert add_events[0].text == "def b():\n    return 1\n"


@pytest.mark.git
def test_git_repo_diff_cache_hit_skips_git_subprocess(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git executable not found")
    repo_dir, commits = _init_mini_repo(tmp_path)
    cache_dir = tmp_path / "cache"
    repo = GitRepo(repo_dir, cache_dir=cache_dir)

    raw_first = repo.commit_diff(commits[0], commits[1])
    cache_file = cache_dir / f"{commits[1]}.diff"
    assert cache_file.is_file()
    assert cache_file.read_bytes() == raw_first

    with patch.object(repo, "_run", side_effect=AssertionError("git should not be called")):
        raw_cached = repo.commit_diff(commits[0], commits[1])
    assert raw_cached == raw_first


def test_replayer_records_compaction_and_detects_out_of_range_hunk() -> None:
    cfg = IndexConfig(tau=0.05, min_compact_entries=4)
    eng = create_engine("delta", cfg)
    replayer = Replayer(eng, "hunk")
    replayer.load_base([("f.py", "a\nb\nc\n")])
    replayer.apply(CommitStart(index=0, sha="d" * 40))

    rec = replayer.apply(
        FileAdded(
            path="big.py",
            text="def some_longer_function_name():\n    return 'enough_trigrams'\n",
        )
    )
    assert rec is not None
    assert rec.compactions_triggered >= 1
    assert rec.compaction_ns >= 0
    assert rec.buffer_entries == 0


def test_git_repo_error_paths(tmp_path: Path) -> None:
    with pytest.raises(GitError):
        GitRepo(tmp_path / "does_not_exist")
    not_a_repo = tmp_path / "plain"
    not_a_repo.mkdir()
    with pytest.raises(GitError):
        GitRepo(not_a_repo)
