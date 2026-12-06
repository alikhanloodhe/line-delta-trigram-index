"""M9c: replay event dataclasses and the lazy EventBuilder (shadow store)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from trigram_delta.core.errors import InvalidRangeError, UnknownFileError
from trigram_delta.core.line_store import LineStore
from trigram_delta.core.text import normalize
from trigram_delta.replay.diff_parser import FilePatch, Hunk, parse_diff
from trigram_delta.replay.filters import FilterStats, RejectionReason, ReplayFilter, has_lone_cr
from trigram_delta.replay.git_source import GitRepo

__all__ = [
    "CommitStart",
    "EventBuilder",
    "FileAdded",
    "FileDeleted",
    "FileModified",
    "ReplayDivergenceError",
    "ReplayEvent",
]


class ReplayDivergenceError(RuntimeError):
    """Raised when hunk application, shadow-store state, or engine verification diverges."""


@dataclass(frozen=True, slots=True)
class CommitStart:
    """Marker emitted before the file events of a single commit."""

    index: int
    sha: str


@dataclass(frozen=True, slots=True)
class FileAdded:
    """A newly added (and filter-accepted) file with normalized text."""

    path: str
    text: str


@dataclass(frozen=True, slots=True)
class FileDeleted:
    """A deleted or newly excluded file that was previously tracked."""

    path: str


@dataclass(frozen=True, slots=True)
class FileModified:
    """A modified tracked file with hunks sorted bottom-up (descending ``old_start``).

    Attributes:
        path: Repository-relative POSIX path.
        hunks: Hunks sorted by ``old_start`` descending so pre-commit coordinates remain valid.
        new_text: Full normalized post-commit file text (for file-mode engines & verification).
        old_chars: Pre-commit character count of the normalized file.
        old_lines: Pre-commit line (chunk) count of the normalized file.
    """

    path: str
    hunks: tuple[Hunk, ...]
    new_text: str
    old_chars: int
    old_lines: int


ReplayEvent = CommitStart | FileAdded | FileDeleted | FileModified


class EventBuilder:
    """Lazily transforms Git first-parent diffs into validated :data:`ReplayEvent`s.

    Maintains a shadow :class:`~trigram_delta.core.line_store.LineStore` outside timed sections so
    every hunk range is validated and every ``FileModified`` carries the exact post-commit text.

    Args:
        repo: Source :class:`GitRepo`.
        base_rev: Base revision whose tree forms the initial corpus.
        commits: Chronological first-parent commits to replay after ``base_rev``.
        file_filter: Optional :class:`ReplayFilter` (defaults to allowing all extensions, 1 MiB).
    """

    def __init__(
        self,
        repo: GitRepo,
        base_rev: str,
        commits: Sequence[str],
        file_filter: ReplayFilter | None = None,
    ) -> None:
        self.repo = repo
        self.base_sha = repo.resolve_rev(base_rev)
        self.commits = list(commits)
        self.file_filter = file_filter if file_filter is not None else ReplayFilter()
        self.filter_stats = FilterStats()
        self.excluded_paths: set[str] = set()
        self._shadow = LineStore(cache_text=True)
        self._path_to_sfid: dict[str, int] = {}
        self._next_sfid = 0
        self._base_loaded = False

    # ------------------------------------------------------------------ state inspection

    def shadow_text(self, path: str) -> str:
        """Return the shadow store's current normalized text for ``path``. O(1) on cache hit."""
        sfid = self._path_to_sfid.get(path)
        if sfid is None:
            raise ReplayDivergenceError(f"path {path!r} is not tracked in shadow store")
        return self._shadow.text(sfid)

    def tracked_paths(self) -> list[str]:
        """Return sorted paths currently tracked in the shadow store. O(F log F)."""
        return sorted(self._path_to_sfid)

    # ------------------------------------------------------------------ base & event stream

    def load_base(self) -> list[tuple[str, str]]:
        """Load, filter, and populate the shadow store from ``base_sha``.

        Returns sorted ``(path, normalized_text)`` pairs ready for ``Replayer.load_base()``.
        Cost: O(total base bytes).
        """
        if self._base_loaded:
            raise RuntimeError("EventBuilder.load_base() has already been called")
        self._base_loaded = True

        all_paths = self.repo.list_files(self.base_sha)
        allowed_paths: list[str] = []
        for path in all_paths:
            if self.file_filter.path_allowed(path):
                allowed_paths.append(path)
            else:
                self.filter_stats.extension += 1

        loaded: list[tuple[str, str]] = []
        for path, data in self.repo.read_blobs(self.base_sha, allowed_paths):
            text, reason = self.file_filter.check_blob(path, data)
            if reason is not None:
                self._record_rejection(reason, is_eviction=False)
                if reason == "lone_cr":
                    self.excluded_paths.add(path)
                continue
            assert text is not None
            sfid = self._next_sfid
            self._next_sfid += 1
            self._shadow.add(sfid, text)
            self._path_to_sfid[path] = sfid
            loaded.append((path, text))

        return loaded

    def iter_events(self) -> Iterator[ReplayEvent]:
        """Lazily yield :data:`ReplayEvent` objects across ``commits``.

        ``load_base()`` must be called first. Diff extraction, parsing, filtering, and shadow
        updates all happen here (strictly outside timed engine replay).
        """
        if not self._base_loaded:
            raise RuntimeError("EventBuilder.load_base() must be called before iter_events()")

        parent = self.base_sha
        for index, sha in enumerate(self.commits):
            yield CommitStart(index=index, sha=sha)
            raw_diff = self.repo.commit_diff(parent, sha)
            patches = parse_diff(raw_diff)
            for patch in patches:
                ev = self._apply_patch(index, sha, patch)
                if ev is not None:
                    yield ev
            parent = sha

    # ------------------------------------------------------------------ internal helpers

    def _record_rejection(self, reason: RejectionReason, *, is_eviction: bool) -> None:
        if reason == "extension":
            self.filter_stats.extension += 1
        elif reason == "too_large":
            self.filter_stats.too_large += 1
            if is_eviction:
                self.filter_stats.size_evictions += 1
        elif reason == "binary":
            self.filter_stats.binary += 1
        elif reason == "lone_cr":
            self.filter_stats.lone_cr += 1
            if is_eviction:
                self.filter_stats.lone_cr_evictions += 1

    def _evict_path(self, path: str) -> FileDeleted | None:
        sfid = self._path_to_sfid.pop(path, None)
        if sfid is None:
            return None
        self._shadow.remove(sfid)
        return FileDeleted(path=path)

    def _apply_patch(self, commit_index: int, sha: str, patch: FilePatch) -> ReplayEvent | None:
        path = patch.path

        if patch.kind == "skip":
            self.filter_stats.quoted_path += 1
            return self._evict_path(path)

        if not self.file_filter.path_allowed(path):
            self.filter_stats.extension += 1
            return None

        if path in self.excluded_paths:
            if patch.kind != "delete":
                self.filter_stats.untracked_skip += 1
            return None

        if patch.kind == "binary":
            self.filter_stats.binary += 1
            return self._evict_path(path)

        if patch.kind == "delete":
            return self._evict_path(path)

        if patch.kind == "add":
            if path in self._path_to_sfid:
                raise ReplayDivergenceError(
                    f"commit {sha} ({commit_index}): FilePatch kind='add' for already tracked "
                    f"path {path!r}"
                )
            raw_text = "".join(line for h in patch.hunks for line in h.new_lines)
            reason = self.file_filter.check_text(path, raw_text)
            if reason is not None:
                self._record_rejection(reason, is_eviction=False)
                if reason == "lone_cr":
                    self.excluded_paths.add(path)
                return None
            norm_text = normalize(raw_text)
            sfid = self._next_sfid
            self._next_sfid += 1
            self._shadow.add(sfid, norm_text)
            self._path_to_sfid[path] = sfid
            return FileAdded(path=path, text=norm_text)

        # patch.kind == "modify"
        mod_sfid = self._path_to_sfid.get(path)
        if mod_sfid is None:
            self.filter_stats.untracked_skip += 1
            return None

        if any("\x00" in line for h in patch.hunks for line in h.new_lines):
            self._record_rejection("binary", is_eviction=True)
            return self._evict_path(path)

        if any(has_lone_cr(line) for h in patch.hunks for line in h.new_lines):
            self._record_rejection("lone_cr", is_eviction=True)
            self.excluded_paths.add(path)
            return self._evict_path(path)

        # Bottom-up descending sort by old_start preserves pre-commit coordinates (DESIGN.md D4).
        desc_hunks = tuple(sorted(patch.hunks, key=lambda h: h.old_start, reverse=True))
        old_chars = self._shadow.char_count(mod_sfid)
        old_lines = self._shadow.line_count(mod_sfid)

        for hunk in desc_hunks:
            try:
                self._shadow.replace_lines(
                    mod_sfid,
                    hunk.old_start,
                    hunk.old_start + hunk.old_count,
                    hunk.new_lines,
                )
            except (InvalidRangeError, UnknownFileError) as exc:
                raise ReplayDivergenceError(
                    f"commit {sha} ({commit_index}) path {path!r}: "
                    f"hunk ({hunk.old_start}, {hunk.old_count}) failed: {exc}"
                ) from exc

        new_text = self._shadow.text(mod_sfid)
        if len(new_text.encode("utf-8", errors="replace")) > self.file_filter.max_file_bytes:
            self._record_rejection("too_large", is_eviction=True)
            return self._evict_path(path)

        return FileModified(
            path=path,
            hunks=desc_hunks,
            new_text=new_text,
            old_chars=old_chars,
            old_lines=old_lines,
        )
