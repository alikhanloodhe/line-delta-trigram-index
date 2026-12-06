"""M9b: unified -U0 diff (bytes) -> FilePatch / Hunk objects.

Splits raw diff bytes on ``b"\\n"`` directly (never ``str.splitlines`` and never universal-newline
translation) so ``\\r`` bytes and non-LF separators are preserved verbatim for lone-CR detection
and exact Git line numbering (DESIGN.md §6 M9b, §14 D1/D5).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

__all__ = ["DiffParseError", "FilePatch", "Hunk", "parse_diff"]

PatchKind = Literal["add", "delete", "modify", "binary", "skip"]

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class DiffParseError(ValueError):
    """Raised when a unified ``-U0`` diff block or hunk is structurally malformed."""


@dataclass(frozen=True, slots=True)
class Hunk:
    """A single ``-U0`` diff hunk in pre-commit (old) 0-based line coordinates.

    Attributes:
        old_start: 0-based index of the first replaced line (or insertion point when
            ``old_count == 0``) in the pre-commit file.
        old_count: Number of lines removed from the pre-commit file (0 for pure insertion).
        new_lines: Replacement lines; each ends with ``"\\n"`` unless immediately followed by
            ``\\ No newline at end of file``.
    """

    old_start: int
    old_count: int
    new_lines: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FilePatch:
    """Parsed diff entry for a single file within a commit.

    Attributes:
        path: ``b/`` path for add/modify/binary, or ``a/`` path for delete.
        kind: Classification of the patch (``"add"``, ``"delete"``, ``"modify"``,
            ``"binary"``, or ``"skip"``).
        hunks: Parsed hunks in file order (empty for empty add/delete, binary, or skip).
    """

    path: str
    kind: PatchKind
    hunks: tuple[Hunk, ...]


def parse_diff(raw: bytes) -> list[FilePatch]:
    """Parse raw ``git diff -U0 --no-renames`` bytes into :class:`FilePatch` objects.

    Mode-only ``modify`` blocks with zero hunks are omitted. Quoted-path blocks emit
    ``kind="skip"``. Cost: O(len(raw)).

    Raises:
        DiffParseError: if a diff block header or hunk body violates unified ``-U0`` structure.
    """
    lines = _split_raw_lines(raw)
    n = len(lines)
    patches: list[FilePatch] = []
    i = 0

    while i < n:
        line = lines[i]
        if not line.startswith("diff --git "):
            raise DiffParseError(f"expected 'diff --git ' at line {i + 1}, got {line!r}")

        # Locate the end of this file block (next 'diff --git ' or EOF).
        block_start = i
        i += 1
        while i < n and not lines[i].startswith("diff --git "):
            i += 1

        patch = _parse_file_block(lines[block_start:i])
        if patch is not None:
            patches.append(patch)

    return patches


# --------------------------------------------------------------------------- internal helpers


def _split_raw_lines(raw: bytes) -> list[str]:
    """Split ``raw`` strictly on ``b"\\n"`` without dropping ``\\r`` or splitting on non-LF."""
    if not raw:
        return []
    parts = raw.split(b"\n")
    if parts[-1] == b"":
        parts.pop()
    return [part.decode("utf-8", errors="replace") for part in parts]


def _parse_diff_git_paths(header: str) -> tuple[str, str, bool]:
    """Extract ``(a_path, b_path, is_quoted)`` from a ``diff --git ...`` line."""
    rest = header[len("diff --git ") :]
    if rest.startswith('"') or '" "' in rest or rest.endswith('"'):
        return _extract_quoted_pair(rest), _extract_quoted_pair(rest), True

    # Under --src-prefix=a/ --dst-prefix=b/ --no-renames, the standard layout is "a/<p> b/<p>".
    if rest.startswith("a/"):
        mid = (len(rest) - 1) // 2
        if (
            len(rest) % 2 == 1
            and rest[mid] == " "
            and rest[mid + 1 : mid + 3] == "b/"
            and rest[2:mid] == rest[mid + 3 :]
        ):
            p = rest[2:mid]
            return p, p, False
        sep = rest.rfind(" b/")
        if sep != -1:
            return rest[2:sep], rest[sep + 3 :], False

    parts = rest.split(" ", 1)
    if len(parts) == 2:
        return _strip_prefix(parts[0], "a/"), _strip_prefix(parts[1], "b/"), False
    raise DiffParseError(f"malformed diff --git header: {header!r}")


def _extract_quoted_pair(rest: str) -> str:
    """Best-effort unquoted/stripped path identifier for a quoted ``diff --git`` header."""
    if rest.startswith('"'):
        end = rest.find('" "', 1)
        token = rest[1:end] if end != -1 else rest.strip('"')
    else:
        token = rest.split(" ", 1)[0]
    if token.startswith(("a/", "b/")):
        return token[2:]
    return token


def _strip_prefix(path: str, prefix: str) -> str:
    return path[len(prefix) :] if path.startswith(prefix) else path


def _parse_header_path(line: str, prefix_marker: str, strip_side: str) -> tuple[str, bool]:
    """Parse a ``--- ...`` or ``+++ ...`` header line into ``(path, is_quoted)``."""
    raw_path = line[len(prefix_marker) :]
    if raw_path == "/dev/null":
        return "/dev/null", False
    if raw_path.startswith('"') and raw_path.endswith('"'):
        inner = raw_path[1:-1]
        return _strip_prefix(inner, strip_side), True
    # Git appends a single trailing tab on unquoted paths containing spaces.
    if raw_path.endswith("\t"):
        raw_path = raw_path[:-1]
    return _strip_prefix(raw_path, strip_side), False


_KNOWN_HEADER_PREFIXES = (
    "old mode ",
    "new mode ",
    "index ",
    "similarity index ",
    "dissimilarity index ",
    "rename from ",
    "rename to ",
    "copy from ",
    "copy to ",
)


def _parse_file_block(block: list[str]) -> FilePatch | None:
    """Parse one ``diff --git`` block into a :class:`FilePatch` (or ``None`` if mode-only)."""
    a_git, b_git, git_quoted = _parse_diff_git_paths(block[0])
    old_path: str | None = None
    new_path: str | None = None
    is_new_file = False
    is_deleted_file = False
    is_binary = False
    is_quoted = git_quoted

    idx = 1
    m = len(block)
    while idx < m:
        line = block[idx]
        if line.startswith("@@ "):
            break
        if line.startswith("new file mode "):
            is_new_file = True
        elif line.startswith("deleted file mode "):
            is_deleted_file = True
        elif line.startswith("Binary files ") and line.endswith(" differ"):
            is_binary = True
        elif line == "GIT binary patch":
            is_binary = True
            idx += 1
            break
        elif line.startswith("--- "):
            old_path, old_q = _parse_header_path(line, "--- ", "a/")
            is_quoted = is_quoted or old_q
        elif line.startswith("+++ "):
            new_path, new_q = _parse_header_path(line, "+++ ", "b/")
            is_quoted = is_quoted or new_q
        elif not line.startswith(_KNOWN_HEADER_PREFIXES):
            raise DiffParseError(f"unexpected diff header line: {line!r}")
        idx += 1

    if is_quoted:
        skip_path = new_path if new_path and new_path != "/dev/null" else old_path or b_git
        return FilePatch(path=skip_path, kind="skip", hunks=())

    if is_binary:
        bin_path = b_git if not is_deleted_file else a_git
        return FilePatch(path=bin_path, kind="binary", hunks=())

    if is_new_file or old_path == "/dev/null":
        kind: PatchKind = "add"
        path = new_path if new_path and new_path != "/dev/null" else b_git
    elif is_deleted_file or new_path == "/dev/null":
        kind = "delete"
        path = old_path if old_path and old_path != "/dev/null" else a_git
    else:
        kind = "modify"
        path = new_path if new_path is not None else b_git

    hunks = _parse_hunks(block, idx)
    if kind == "modify" and not hunks:
        return None
    return FilePatch(path=path, kind=kind, hunks=hunks)


def _parse_hunks(block: list[str], start_idx: int) -> tuple[Hunk, ...]:
    """Parse all ``@@ ... @@`` hunks in a file block starting at ``start_idx``."""
    hunks: list[Hunk] = []
    idx = start_idx
    m = len(block)

    while idx < m:
        header = block[idx]
        match = _HUNK_RE.match(header)
        if match is None:
            raise DiffParseError(f"expected hunk header '@@ ... @@', got {header!r}")

        a = int(match.group(1))
        old_count = int(match.group(2)) if match.group(2) is not None else 1
        new_count = int(match.group(4)) if match.group(4) is not None else 1

        if old_count == 0:
            old_start = a
        else:
            if a < 1:
                raise DiffParseError(
                    f"invalid 1-based hunk start {a} with old_count={old_count}: {header!r}"
                )
            old_start = a - 1

        idx += 1
        rem_seen = 0
        add_seen = 0
        new_lines: list[str] = []
        last_tag: Literal["+", "-", None] = None

        while idx < m:
            line = block[idx]
            if line.startswith("\\ "):
                if last_tag is None:
                    raise DiffParseError(
                        f"unexpected no-newline marker without preceding +/-: {line!r}"
                    )
                if last_tag == "+":
                    if not new_lines or not new_lines[-1].endswith("\n"):
                        raise DiffParseError("no-newline marker cannot follow non-LF line")
                    new_lines[-1] = new_lines[-1][:-1]
                last_tag = None
                idx += 1
                continue

            if rem_seen == old_count and add_seen == new_count:
                break

            if line.startswith("-"):
                if rem_seen >= old_count:
                    raise DiffParseError(
                        f"too many '-' lines in hunk {header!r}: expected {old_count}"
                    )
                rem_seen += 1
                last_tag = "-"
                idx += 1
            elif line.startswith("+"):
                if add_seen >= new_count:
                    raise DiffParseError(
                        f"too many '+' lines in hunk {header!r}: expected {new_count}"
                    )
                new_lines.append(line[1:] + "\n")
                add_seen += 1
                last_tag = "+"
                idx += 1
            else:
                raise DiffParseError(f"unexpected line inside -U0 hunk {header!r}: {line!r}")

        if rem_seen != old_count or add_seen != new_count:
            raise DiffParseError(
                f"incomplete hunk {header!r}: expected (-{old_count}, +{new_count}), "
                f"saw (-{rem_seen}, +{add_seen})"
            )

        hunks.append(Hunk(old_start=old_start, old_count=old_count, new_lines=tuple(new_lines)))

    return tuple(hunks)
