"""M9a: git subprocess wrapper -- base snapshot, first-parent commits, cached per-commit diffs.

All subprocess calls operate on raw ``bytes`` (never ``text=True``) and force
``core.quotepath=off`` and ``diff.noprefix=false`` so local Git configurations cannot alter
diff output or corrupt lone-CR / non-LF line boundaries (DESIGN.md §6 M9a, §14 D3/D5).
"""

from __future__ import annotations

import contextlib
import logging
import os
import subprocess
import tempfile
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import IO

__all__ = ["GitError", "GitRepo"]

_logger = logging.getLogger(__name__)


class GitError(RuntimeError):
    """Raised when a ``git`` command fails or returns malformed output."""


class GitRepo:
    """Read-only interface to a local Git repository for history replay.

    Args:
        path: Path to a Git working tree or bare repository.
        cache_dir: Optional directory for caching raw per-commit ``.diff`` bytes.
    """

    def __init__(self, path: Path | str, cache_dir: Path | str | None = None) -> None:
        self.path = Path(path)
        if not self.path.is_dir():
            raise GitError(f"repository path does not exist or is not a directory: {self.path}")
        self.cache_dir: Path | None = Path(cache_dir) if cache_dir is not None else None
        # Verify that git recognizes this directory as a repository or worktree.
        self._run(["rev-parse", "--git-dir"])

    # ------------------------------------------------------------------ internal helpers

    def _base_cmd(self) -> list[str]:
        return [
            "git",
            "-C",
            str(self.path),
            "-c",
            "core.quotepath=off",
            "-c",
            "diff.noprefix=false",
        ]

    def _run(self, args: Sequence[str]) -> bytes:
        """Execute a git subcommand and return raw stdout bytes. O(output size)."""
        cmd = [*self._base_cmd(), *args]
        try:
            proc = subprocess.run(cmd, capture_output=True, check=False)
        except OSError as exc:
            raise GitError(f"failed to execute git: {exc}") from exc
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise GitError(f"git {' '.join(args)} failed (exit {proc.returncode}): {err}")
        return proc.stdout

    # ------------------------------------------------------------------ revisions & commits

    def resolve_rev(self, rev: str) -> str:
        """Resolve ``rev`` to a 40-character commit SHA. O(1) git lookup."""
        out = self._run(["rev-parse", "--verify", f"{rev}^{{commit}}"])
        sha = out.decode("utf-8", errors="replace").strip()
        if not sha:
            raise GitError(f"empty commit SHA for revision {rev!r}")
        return sha

    def first_parent_commits(self, base: str, count: int, end_rev: str = "HEAD") -> list[str]:
        """Return up to ``count`` chronological first-parent SHAs in ``base..end_rev``.

        Walking the first-parent chain (rather than ``--no-merges``) ensures each commit can be
        diffed against its first parent with zero state drift (DESIGN.md §14 D3).
        Cost: O(total commits in ``base..end_rev``).
        """
        if count < 0:
            raise ValueError(f"count must be >= 0, got {count}")
        if count == 0:
            return []
        base_sha = self.resolve_rev(base)
        end_sha = self.resolve_rev(end_rev)
        out = self._run(["rev-list", "--reverse", "--first-parent", f"{base_sha}..{end_sha}"])
        commits = [line.decode("ascii") for line in out.split(b"\n") if line]
        return commits[:count]

    def resolve_base_and_commits(
        self,
        count: int,
        end_rev: str = "HEAD",
        base_rev: str | None = None,
    ) -> tuple[str, list[str]]:
        """Select a base SHA and up to ``count`` chronological first-parent commits.

        When ``base_rev`` is ``None``, walks back up to ``count + 1`` first-parent commits from
        ``end_rev`` so repositories with fewer than ``count`` commits work cleanly without failing
        on ``HEAD~N``. Cost: O(min(count, history length)).
        """
        if count < 0:
            raise ValueError(f"count must be >= 0, got {count}")
        if base_rev is not None:
            base_sha = self.resolve_rev(base_rev)
            return base_sha, self.first_parent_commits(base_sha, count, end_rev=end_rev)
        if count == 0:
            return self.resolve_rev(end_rev), []

        out = self._run(["rev-list", "--first-parent", "--max-count", str(count + 1), end_rev])
        newest_first = [line.decode("ascii") for line in out.split(b"\n") if line]
        if not newest_first:
            raise GitError(f"no commits found for revision {end_rev!r}")
        oldest_first = list(reversed(newest_first))
        return oldest_first[0], oldest_first[1:]

    # ------------------------------------------------------------------ tree & blobs

    def list_files(self, rev: str) -> list[str]:
        """Return sorted tracked file paths at ``rev`` decoded as UTF-8 (``errors="replace"``).

        Cost: O(files in tree).
        """
        out = self._run(["ls-tree", "-r", "-z", "--name-only", rev])
        paths = [token.decode("utf-8", errors="replace") for token in out.split(b"\x00") if token]
        paths.sort()
        return paths

    def read_blobs(self, rev: str, paths: Sequence[str]) -> Iterator[tuple[str, bytes]]:
        """Stream ``(path, raw_bytes)`` for ``paths`` at ``rev`` via one ``git cat-file --batch``.

        Uses a dedicated writer thread so piping large path lists cannot deadlock stdin/stdout.
        Cost: O(sum of requested blob sizes).

        Raises:
            GitError: if any requested path is missing or ``git cat-file`` exits non-zero.
        """
        if not paths:
            return

        cmd = [*self._base_cmd(), "cat-file", "--batch"]
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError as exc:
            raise GitError(f"failed to start git cat-file --batch: {exc}") from exc

        assert proc.stdin is not None
        assert proc.stdout is not None
        assert proc.stderr is not None

        write_error: list[BaseException] = []

        def _feed_stdin() -> None:
            assert proc.stdin is not None
            try:
                for path in paths:
                    proc.stdin.write(f"{rev}:{path}\n".encode("utf-8", errors="surrogateescape"))
                proc.stdin.flush()
            except BrokenPipeError:
                pass
            except BaseException as exc:  # pragma: no cover - defensive
                write_error.append(exc)
            finally:
                with contextlib.suppress(OSError):
                    proc.stdin.close()

        writer = threading.Thread(target=_feed_stdin, daemon=True)
        writer.start()

        try:
            for path in paths:
                header_bytes = proc.stdout.readline()
                if not header_bytes:
                    raise GitError(f"unexpected EOF from git cat-file --batch at {path!r}")
                if header_bytes.endswith(b"\n"):
                    header_bytes = header_bytes[:-1]
                header = header_bytes.decode("utf-8", errors="replace")
                if header.endswith(" missing"):
                    raise GitError(f"git object missing for {rev}:{path}")
                parts = header.rsplit(" ", 2)
                if len(parts) != 3:
                    raise GitError(f"malformed git cat-file header for {path!r}: {header!r}")
                try:
                    size = int(parts[2])
                except ValueError as exc:
                    raise GitError(
                        f"invalid blob size in git cat-file header for {path!r}: {header!r}"
                    ) from exc

                data = _read_exact(proc.stdout, size, path)
                trailer = proc.stdout.read(1)
                if trailer != b"\n":
                    raise GitError(
                        f"missing trailing newline after blob {path!r}: got {trailer!r}"
                    )
                yield path, data

            writer.join()
            if write_error:
                raise GitError(f"failed writing to git cat-file stdin: {write_error[0]}")
            stderr_bytes = proc.stderr.read()
            returncode = proc.wait()
            if returncode != 0:
                err = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise GitError(f"git cat-file --batch failed (exit {returncode}): {err}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            for stream in (proc.stdout, proc.stderr):
                with contextlib.suppress(OSError):
                    stream.close()
            writer.join(timeout=1.0)

    # ------------------------------------------------------------------ diffs & cache

    def commit_diff(self, parent: str, commit: str) -> bytes:
        """Return raw unified ``-U0 --no-renames`` diff bytes for ``parent..commit``.

        If ``cache_dir`` is configured, reads from ``<cache_dir>/<commit>.diff`` on a hit and
        writes atomically on a miss. Cost: O(diff size).
        """
        cache_file: Path | None = None
        if self.cache_dir is not None:
            cache_file = self.cache_dir / f"{commit}.diff"
            if cache_file.is_file():
                _logger.debug("diff cache hit: %s", cache_file)
                return cache_file.read_bytes()

        raw = self._run(
            [
                "diff",
                "--no-color",
                "--no-ext-diff",
                "--no-renames",
                "-U0",
                "--src-prefix=a/",
                "--dst-prefix=b/",
                parent,
                commit,
            ]
        )

        if cache_file is not None:
            assert self.cache_dir is not None
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=self.cache_dir,
                    prefix=f".{commit}.",
                    suffix=".tmp",
                    delete=False,
                ) as tmp:
                    tmp_path = tmp.name
                    tmp.write(raw)
                    tmp.flush()
                os.replace(tmp_path, cache_file)
                tmp_path = None
            finally:
                if tmp_path is not None:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp_path)

        return raw


def _read_exact(stream: IO[bytes], size: int, path: str) -> bytes:
    """Read exactly ``size`` bytes from a binary readable stream or raise ``GitError``."""
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise GitError(
                f"truncated blob stream for {path!r}: expected {size} bytes, "
                f"got {size - remaining}"
            )
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks) if len(chunks) != 1 else chunks[0]
