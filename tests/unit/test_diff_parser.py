"""Unit tests for M9b ``replay/diff_parser.py`` (DESIGN.md §6 M9b, §10.1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from trigram_delta.core.line_store import LineStore
from trigram_delta.replay.diff_parser import DiffParseError, FilePatch, Hunk, parse_diff

_FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "diffs"


def _read_fixture(name: str) -> bytes:
    return (_FIXTURES_DIR / name).read_bytes()


def test_parse_empty_diff() -> None:
    assert parse_diff(b"") == []


def test_fixture_modify_multi_hunk() -> None:
    patches = parse_diff(_read_fixture("modify_multi_hunk.diff"))
    assert patches == [
        FilePatch(
            path="src/app.py",
            kind="modify",
            hunks=(
                Hunk(old_start=0, old_count=0, new_lines=("# header 1\n", "# header 2\n")),
                Hunk(old_start=2, old_count=1, new_lines=("    return new_value\n",)),
                Hunk(old_start=7, old_count=2, new_lines=()),
            ),
        )
    ]


def test_fixture_no_newline_eof() -> None:
    patches = parse_diff(_read_fixture("no_newline_eof.diff"))
    assert patches == [
        FilePatch(path="add_nl.py", kind="modify", hunks=(Hunk(1, 1, ("b\n",)),)),
        FilePatch(path="remove_nl.py", kind="modify", hunks=(Hunk(1, 1, ("b",)),)),
        FilePatch(path="both_no_nl.py", kind="modify", hunks=(Hunk(1, 1, ("new_last",)),)),
    ]


def test_fixture_add_delete_empty_and_chmod() -> None:
    patches = parse_diff(_read_fixture("add_delete_empty.diff"))
    assert patches == [
        FilePatch(
            path="added_nonempty.py",
            kind="add",
            hunks=(Hunk(0, 0, ("def hello():\n", "    return 1\n")),),
        ),
        FilePatch(path="added_empty.py", kind="add", hunks=()),
        FilePatch(
            path="deleted_nonempty.py",
            kind="delete",
            hunks=(Hunk(0, 2, ()),),
        ),
        FilePatch(path="deleted_empty.py", kind="delete", hunks=()),
    ]


def test_fixture_binary_and_quoted() -> None:
    patches = parse_diff(_read_fixture("binary_and_quoted.diff"))
    assert [p.kind for p in patches] == ["binary", "binary", "skip"]
    assert patches[0] == FilePatch(path="logo.png", kind="binary", hunks=())
    assert patches[1] == FilePatch(path="data.bin", kind="binary", hunks=())
    assert patches[2].hunks == ()


def test_fixture_crlf_and_unicode_sep() -> None:
    patches = parse_diff(_read_fixture("crlf_and_unicode_sep.diff"))
    assert len(patches) == 1
    patch = patches[0]
    assert patch.path == "mixed.py"
    assert patch.kind == "modify"
    assert patch.hunks == (
        Hunk(
            old_start=0,
            old_count=2,
            new_lines=("new_crlf\r\n", "new_sep\x0bline\x0c\u2028end\n"),
        ),
    )


def test_hunk_coordinate_insert_after_line_5() -> None:
    raw = (
        b"diff --git a/f.py b/f.py\n"
        b"--- a/f.py\n"
        b"+++ b/f.py\n"
        b"@@ -5,0 +6,2 @@\n"
        b"+x\n"
        b"+y\n"
    )
    patches = parse_diff(raw)
    assert patches[0].hunks == (Hunk(old_start=5, old_count=0, new_lines=("x\n", "y\n")),)


def test_hunk_single_line_shorthand_and_bottom_up_application() -> None:
    """Verify Cases A-E from DESIGN.md/spec against LineStore."""
    # Case C: "a\nb" -> "a\nb\nc\n"
    raw_c = (
        b"diff --git a/c.py b/c.py\n"
        b"--- a/c.py\n"
        b"+++ b/c.py\n"
        b"@@ -2 +2,2 @@\n"
        b"-b\n"
        b"\\ No newline at end of file\n"
        b"+b\n"
        b"+c\n"
    )
    # Case D: "a\nb" -> "a\n"
    raw_d = (
        b"diff --git a/d.py b/d.py\n"
        b"--- a/d.py\n"
        b"+++ b/d.py\n"
        b"@@ -2 +1,0 @@\n"
        b"-b\n"
        b"\\ No newline at end of file\n"
    )
    # Case E: "a\nb\n" -> "a"
    raw_e = (
        b"diff --git a/e.py b/e.py\n"
        b"--- a/e.py\n"
        b"+++ b/e.py\n"
        b"@@ -1,2 +1 @@\n"
        b"-a\n"
        b"-b\n"
        b"+a\n"
        b"\\ No newline at end of file\n"
    )

    store = LineStore()
    store.add(0, "a\nb")
    store.add(1, "a\nb")
    store.add(2, "a\nb\n")

    for fid, raw, expected in [(0, raw_c, "a\nb\nc\n"), (1, raw_d, "a\n"), (2, raw_e, "a")]:
        h = parse_diff(raw)[0].hunks[0]
        store.replace_lines(fid, h.old_start, h.old_start + h.old_count, h.new_lines)
        assert store.text(fid) == expected


def test_spaces_in_path_and_invalid_utf8_bytes() -> None:
    raw = (
        b"diff --git a/dir/my file.py b/dir/my file.py\n"
        b"--- a/dir/my file.py\t\n"
        b"+++ b/dir/my file.py\t\n"
        b"@@ -1 +1 @@\n"
        b"-old\n"
        b"+bad_\xff_utf8\n"
    )
    patches = parse_diff(raw)
    assert patches == [
        FilePatch(
            path="dir/my file.py",
            kind="modify",
            hunks=(Hunk(0, 1, ("bad_\ufffd_utf8\n",)),),
        )
    ]


def test_preserves_lone_cr_and_non_lf_separators_raw() -> None:
    """Ensure raw bytes with lone CR or \\x85/\\u2029 are not split as lines."""
    raw = (
        b"diff --git a/cr.py b/cr.py\n"
        b"--- a/cr.py\n"
        b"+++ b/cr.py\n"
        b"@@ -0,0 +1,2 @@\n"
        b"+line1\rinline\n"
        b"+line2\xc2\x85next\xe2\x80\xa9end\n"
    )
    patches = parse_diff(raw)
    assert patches[0].hunks == (
        Hunk(0, 0, ("line1\rinline\n", "line2\x85next\u2029end\n")),
    )


@pytest.mark.parametrize(
    "bad_diff",
    [
        b"not a diff header\n",
        b"diff --git onlyone\n",
        b"diff --git a/x b/x\n--- a/x\n+++ b/x\nnot a hunk\n",
        b"diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -0,1 +1,1 @@\n-a\n+b\n",
        b"diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,2 +1,1 @@\n-a\n+b\n",
        b"diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,1 +1,1 @@\n-a\n-extra\n+b\n",
        b"diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,1 +1,1 @@\n-a\n+b\n+extra\n",
        b"diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,1 +1,1 @@\n\\ No newline at end of file\n",
        b"diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,1 +1,1 @@\n context line\n",
    ],
)
def test_malformed_diffs_raise_diff_parse_error(bad_diff: bytes) -> None:
    with pytest.raises(DiffParseError):
        parse_diff(bad_diff)
