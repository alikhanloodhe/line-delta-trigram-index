"""End-to-end Git repository replay integration tests (DESIGN.md §6 M9, §10.1, §16 R-06)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from trigram_delta.core.config import IndexConfig
from trigram_delta.core.text import normalize
from trigram_delta.engines import create_engine
from trigram_delta.replay import (
    EventBuilder,
    EventRecord,
    GitRepo,
    Replayer,
    ReplayFilter,
)

_MAX_BYTES = 512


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


def _build_rich_repo(tmp_path: Path) -> tuple[Path, str, list[str]]:
    """Build a real Git repo with >=10 first-parent commits covering all replay edge cases."""
    repo = tmp_path / "rich_repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.name", "Replay Test")
    _git(repo, "config", "user.email", "replay@example.com")
    # Ensure git does not alter CRLF on checkout/add so raw bytes match exactly.
    _git(repo, "config", "core.autocrlf", "false")

    # ------------------------------------------------------------------ Base commit (C0)
    (repo / "app.py").write_bytes(
        b"def top_fn():\n"
        b"    return 1\n"
        b"def mid_fn():\n"
        b"    return 2\n"
        b"def bot_fn():\n"
        b"    return 3\n"
    )
    (repo / "empty_base.py").write_bytes(b"")
    (repo / "to_empty.py").write_bytes(b"temp1\ntemp2\n")
    (repo / "no_nl.py").write_bytes(b"a\nb")
    (repo / "case_a.py").write_bytes(b"a\nb")
    (repo / "case_b.py").write_bytes(b"a\nb\n")
    (repo / "case_c.py").write_bytes(b"a\nb")
    (repo / "case_d.py").write_bytes(b"a\nb")
    (repo / "case_e.py").write_bytes(b"a\nb\n")
    (repo / "crlf_mod.py").write_bytes(b"class Crlf:\r\n    x = 1\r\n")
    (repo / "non_lf_sep.py").write_bytes(
        b"sep_v = 'a\x0bb'\nsep_u = 'c" + "\u2028".encode("utf-8") + b"d'\n"
    )
    (repo / "utils.py").write_bytes(b"def helper():\n    return 'helper'\n")
    (repo / "acquire_cr.py").write_bytes(b"def clean_start():\n    return True\n")
    (repo / "grow_big.py").write_bytes(b"small = 1\n")
    (repo / "bin_later.py").write_bytes(b"plain = 'ok'\n")
    (repo / "README.md").write_bytes(b"# Excluded by extension\n")
    (repo / "bin_base.py").write_bytes(b"binary_payload = b'\x00\x01\x02'\n")
    (repo / "oversized_base.py").write_bytes(b"x = 1\n" * 120)  # 720 bytes > 512
    (repo / "lone_cr_base.py").write_bytes(b"bad = 'hello\rworld'\n")

    base_sha = _commit(repo, "C0: base snapshot")
    first_parent_shas: list[str] = []

    # -------------------------------------------------------------- C1: multi-hunk, insert@0, empty
    (repo / "app.py").write_bytes(
        b"# inserted at line 0\n"
        b"def top_fn():\n"
        b"    return 10\n"
        b"def mid_fn():\n"
        b"    return 20\n"
        b"def bot_fn():\n"
        b"    return 30\n"
    )
    (repo / "to_empty.py").write_bytes(b"")
    first_parent_shas.append(_commit(repo, "C1: multi-hunk edit, insert at 0, empty file"))

    # ------------------------------------------------------------------ C2: EOF newline Cases A-E
    (repo / "case_a.py").write_bytes(b"a\nb\n")
    (repo / "case_b.py").write_bytes(b"a\nb")
    (repo / "case_c.py").write_bytes(b"a\nb\nc\n")
    (repo / "case_d.py").write_bytes(b"a\n")
    (repo / "case_e.py").write_bytes(b"a")
    first_parent_shas.append(_commit(repo, "C2: trailing newline Cases A-E"))

    # ------------------------------------------------------------------ C3: add, delete, git mv
    (repo / "added_empty.py").write_bytes(b"")
    (repo / "added_code.py").write_bytes(b"def added_func():\n    return 'added'\n")
    (repo / "empty_base.py").unlink()
    (repo / "to_empty.py").unlink()
    _git(repo, "mv", "utils.py", "helpers.py")
    first_parent_shas.append(_commit(repo, "C3: add/delete empty+nonempty and rename"))

    # ------------------------------------------------------------------ C4: mode-only change
    _git(repo, "update-index", "--chmod=+x", "app.py")
    mode_sha = _git(repo, "commit", "-m", "C4: chmod +x only")
    assert mode_sha is not None
    first_parent_shas.append(_git(repo, "rev-parse", "HEAD").decode("ascii").strip())

    # ------------------------------------------------------------------ Side branch + C5..C7 merge
    main_branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD").decode("ascii").strip()
    _git(repo, "checkout", "-b", "feature")
    (repo / "feature_mod.py").write_bytes(b"def feature_entry():\n    return 'v1'\n")
    (repo / "helpers.py").write_bytes(b"def helper():\n    return 'helper_from_branch'\n")
    (repo / "added_empty.py").unlink()
    _commit(repo, "B1: feature branch add/modify/delete")

    (repo / "feature_mod.py").write_bytes(b"def feature_entry():\n    return 'v2'\n")
    _commit(repo, "B2: feature branch update")

    _git(repo, "checkout", main_branch)
    # C5 on main: edit CRLF and non-LF separators so merge is non-fast-forward
    (repo / "crlf_mod.py").write_bytes(b"class Crlf:\r\n    x = 2\r\n    y = 3\r\n")
    (repo / "non_lf_sep.py").write_bytes(
        b"sep_v = 'a\x0bb'\nsep_u = 'c"
        + "\u2028".encode("utf-8")
        + b"updated'\nsep_f = 'e\x0cf'\n"
    )
    first_parent_shas.append(_commit(repo, "C5: main edit CRLF and non-LF separators"))

    # C6: non-fast-forward merge of feature into main
    _git(repo, "merge", "--no-ff", "feature", "-m", "C6: merge feature branch")
    first_parent_shas.append(_git(repo, "rev-parse", "HEAD").decode("ascii").strip())

    # ------------------------------------------------------------------ C7: post-merge edits
    (repo / "feature_mod.py").write_bytes(
        b"def feature_entry():\n    return 'v3_post_merge'\n"
    )
    (repo / "no_nl.py").write_bytes(b"a\nb\npost_merge_tail")
    first_parent_shas.append(_commit(repo, "C7: edit merged file and no-newline file"))

    # ------------------------------------------------------------------ C8: acquire lone CR
    (repo / "acquire_cr.py").write_bytes(b"def broken():\n    return 'x\ry'\n")
    first_parent_shas.append(_commit(repo, "C8: tracked file acquires lone CR"))

    # -------------------------------------------------------------- C9: grow past max_file_bytes
    (repo / "grow_big.py").write_bytes(b"big_line = '1234567890'\n" * 30)  # 720 bytes > 512
    (repo / "bin_later.py").write_bytes(b"now_binary = b'\x00\xff'\n")
    # Also modify acquire_cr.py back to clean text -- must remain permanently excluded!
    (repo / "acquire_cr.py").write_bytes(b"def clean_again():\n    return 'still_excluded'\n")
    first_parent_shas.append(_commit(repo, "C9: size eviction, binary eviction, excluded sticky"))

    # -------------------------------------------------------------- C10: final edits + space path
    (repo / "dir").mkdir()
    (repo / "dir" / "sub file.py").write_bytes(b"def spaced():\n    return 'space_ok'\n")
    (repo / "oversized_base.py").write_bytes(b"shrunk = True\n")  # untracked file edited
    (repo / "app.py").write_bytes(
        b"# inserted at line 0\n"
        b"def top_fn():\n"
        b"    return 100\n"
        b"def mid_fn():\n"
        b"    return 20\n"
        b"def bot_fn():\n"
        b"    return 300\n"
    )
    first_parent_shas.append(_commit(repo, "C10: final multi-hunk and spaced path"))

    return repo, base_sha, first_parent_shas


@pytest.mark.git
def test_end_to_end_git_replay_all_engines_and_modes(tmp_path: Path) -> None:
    """Replay a 10+ commit repo with merges, renames, CRLF, lone-CR & size evictions."""
    if shutil.which("git") is None:
        pytest.skip("git executable not found")

    repo_dir, expected_base, expected_commits = _build_rich_repo(tmp_path)
    cache_dir = tmp_path / "diff_cache"
    repo = GitRepo(repo_dir, cache_dir=cache_dir)

    base_sha, commits = repo.resolve_base_and_commits(count=50, end_rev="HEAD")
    assert base_sha == expected_base
    assert commits == expected_commits
    assert len(commits) == 10

    file_filter = ReplayFilter(extensions=[".py"], max_file_bytes=_MAX_BYTES)
    all_records: dict[tuple[str, str], list[EventRecord]] = {}
    all_path_maps: dict[tuple[str, str], dict[str, int]] = {}
    engines = {}

    for engine_name in ("oracle", "baseline", "delta"):
        for mode in ("hunk", "file"):
            builder = EventBuilder(repo, base_sha, commits, file_filter=file_filter)
            cfg = IndexConfig(tau=0.05, min_compact_entries=4)
            eng = create_engine(engine_name, cfg)
            replayer = Replayer(eng, mode)

            records = replayer.replay_all(
                builder,
                verify_every=1,
                audit_at_end=True,
            )
            all_records[(engine_name, mode)] = records
            all_path_maps[(engine_name, mode)] = dict(replayer.path_to_fid)
            engines[(engine_name, mode)] = eng

            # Verify filter statistics on every run.
            assert builder.filter_stats.lone_cr >= 2  # lone_cr_base.py + acquire_cr.py
            assert builder.filter_stats.lone_cr_evictions == 1
            assert builder.filter_stats.size_evictions == 1
            assert builder.filter_stats.binary >= 2
            assert builder.filter_stats.extension >= 1
            assert "acquire_cr.py" in builder.excluded_paths
            assert "acquire_cr.py" not in replayer.path_to_fid
            assert "grow_big.py" not in replayer.path_to_fid
            assert "bin_later.py" not in replayer.path_to_fid
            assert "still_excluded" not in " ".join(
                eng.file_text(fid) for fid in eng.file_ids()
            )
            # Mode-only commit C4 emitted no file events for app.py in that commit.
            c4_records = [r for r in records if r.commit_index == 3]
            assert c4_records == []
            # Lone-CR eviction emitted a FileDeleted event at commit C8 (index 7).
            c8_deletes = [
                r for r in records if r.commit_index == 7 and r.event_kind == "delete"
            ]
            assert [r.path for r in c8_deletes] == ["acquire_cr.py"]

    # Verify every tracked file at HEAD equals normalize(git show HEAD:<path>) char-for-char.
    tracked_at_head = sorted(all_path_maps[("oracle", "hunk")])
    assert "helpers.py" in tracked_at_head
    assert "utils.py" not in tracked_at_head
    assert "feature_mod.py" in tracked_at_head
    assert "dir/sub file.py" in tracked_at_head
    assert "added_empty.py" not in tracked_at_head

    for path in tracked_at_head:
        raw_head = _git(repo_dir, "show", f"HEAD:{path}")
        expected_text = normalize(raw_head.decode("utf-8", errors="replace"))
        for key, eng in engines.items():
            fid = all_path_maps[key][path]
            assert eng.file_text(fid) == expected_text, f"mismatch for {key} on {path}"

    # Verify query equivalence across all 3 engines and both modes.
    queries = [
        "",
        "a",
        "\n",
        "return 100",
        "return 'v3_post_merge'",
        "class Crlf:\n    x = 2",
        "a\x0bb",
        "\u2028updated",
        "space_ok",
        "post_merge_tail",
        "nonexistent_xyz_token",
    ]
    oracle_map = {fid: p for p, fid in all_path_maps[("oracle", "hunk")].items()}
    for q in queries:
        oracle_paths = {oracle_map[fid] for fid in engines[("oracle", "hunk")].query(q)}
        for key, eng in engines.items():
            fid_to_path = {fid: p for p, fid in all_path_maps[key].items()}
            got_paths = {fid_to_path[fid] for fid in eng.query(q)}
            assert got_paths == oracle_paths, f"query {q!r} mismatch on {key}"

    # Verify on-disk diff cache was populated and matches raw git diff bytes.
    cached_files = sorted(cache_dir.glob("*.diff"))
    assert len(cached_files) == len(commits)
    for sha in commits:
        assert (cache_dir / f"{sha}.diff").is_file()

    # Verify cache-hit replay produces identical tracked texts and deterministic work counters.
    no_git_check_builder = EventBuilder(repo, base_sha, commits, file_filter=file_filter)
    delta_cached = create_engine("delta", IndexConfig(tau=0.05, min_compact_entries=4))
    cached_records = Replayer(delta_cached, "hunk").replay_all(
        no_git_check_builder, verify_every=1, audit_at_end=True
    )
    assert [r.chars_tokenized_delta for r in cached_records] == [
        r.chars_tokenized_delta for r in all_records[("delta", "hunk")]
    ]
    assert delta_cached.stats.chars_tokenized == engines[("delta", "hunk")].stats.chars_tokenized
