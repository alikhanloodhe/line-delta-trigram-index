"""M9e: Replayer -- applies events to an engine in hunk or file mode and times engine calls."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from trigram_delta.core.protocol import TrigramIndex
from trigram_delta.replay.events import (
    CommitStart,
    EventBuilder,
    FileAdded,
    FileDeleted,
    FileModified,
    ReplayDivergenceError,
    ReplayEvent,
)

__all__ = ["EventRecord", "ReplayMode", "Replayer"]

_logger = logging.getLogger(__name__)

ReplayMode = Literal["hunk", "file"]
EventKind = Literal["add", "delete", "modify"]


@dataclass(frozen=True, slots=True)
class EventRecord:
    """Telemetry recorded for a single replayed file event (DESIGN.md §6 M9e, §11.3)."""

    engine: str
    tau: float
    mode: ReplayMode
    commit_index: int
    commit_sha: str
    event_kind: EventKind
    path: str
    fid: int
    file_lines: int
    file_chars: int
    hunks: int
    changed_chars: int
    latency_ns: int
    compactions_triggered: int
    compaction_ns: int
    buffer_entries: int
    main_entries: int
    chars_tokenized_delta: int


class Replayer:
    """Drives a :class:`~trigram_delta.core.protocol.TrigramIndex` from a replay event stream.

    Timing strictly wraps only the engine mutation call(s) via ``time.perf_counter_ns()``.

    Args:
        engine: Any engine implementing ``TrigramIndex``.
        mode: ``"hunk"`` (one ``update_lines`` call per hunk, summed latency) or ``"file"``
            (one ``update_file_full`` call per modified file).
    """

    def __init__(self, engine: TrigramIndex, mode: ReplayMode) -> None:
        if mode not in ("hunk", "file"):
            raise ValueError(f"invalid replay mode {mode!r}; expected 'hunk' or 'file'")
        self.engine = engine
        self.mode: ReplayMode = mode
        self._path_to_fid: dict[str, int] = {}
        self._commit_index = -1
        self._commit_sha = ""

    @property
    def path_to_fid(self) -> Mapping[str, int]:
        """Read-only view mapping tracked repository paths to engine file IDs. O(1)."""
        return MappingProxyType(self._path_to_fid)

    def load_base(self, files: Sequence[tuple[str, str]]) -> None:
        """Bulk-load the base snapshot into the engine and record ``path -> fid``.

        Cost: O(total chars).
        """
        fids = self.engine.bulk_load([text for _, text in files])
        if len(fids) != len(files):
            raise ReplayDivergenceError(
                f"bulk_load returned {len(fids)} fids for {len(files)} base files"
            )
        self._path_to_fid = {path: fid for (path, _), fid in zip(files, fids, strict=True)}

    def apply(self, ev: ReplayEvent) -> EventRecord | None:
        """Apply one :data:`ReplayEvent` to the engine, timing only the engine call(s).

        For ``FileModified``, ``changed_chars`` is the total character count of ``new_lines``
        across all hunks, and ``file_lines`` / ``file_chars`` record pre-edit size (``L``).
        Cost: delegates to the underlying engine operation.
        """
        if isinstance(ev, CommitStart):
            self._commit_index = ev.index
            self._commit_sha = ev.sha
            return None

        stats = self.engine.stats
        comp_before = stats.compactions
        comp_ns_before = stats.compaction_ns_total
        tok_before = stats.chars_tokenized

        event_kind: EventKind
        fid: int
        file_lines: int
        file_chars: int
        hunks_count: int
        changed_chars: int
        latency_ns: int

        if isinstance(ev, FileAdded):
            if ev.path in self._path_to_fid:
                raise ReplayDivergenceError(
                    f"commit {self._commit_sha} ({self._commit_index}): "
                    f"cannot add already tracked path {ev.path!r}"
                )
            t0 = time.perf_counter_ns()
            fid = self.engine.add_file(ev.text)
            latency_ns = time.perf_counter_ns() - t0
            self._path_to_fid[ev.path] = fid
            event_kind = "add"
            file_lines = self.engine.line_count(fid)
            file_chars = len(ev.text)
            hunks_count = 0
            changed_chars = file_chars

        elif isinstance(ev, FileDeleted):
            popped = self._path_to_fid.pop(ev.path, None)
            if popped is None:
                raise ReplayDivergenceError(
                    f"commit {self._commit_sha} ({self._commit_index}): "
                    f"cannot delete untracked path {ev.path!r}"
                )
            fid = popped
            file_lines = self.engine.line_count(fid)
            file_chars = len(self.engine.file_text(fid))
            t0 = time.perf_counter_ns()
            self.engine.delete_file(fid)
            latency_ns = time.perf_counter_ns() - t0
            event_kind = "delete"
            hunks_count = 0
            changed_chars = file_chars

        elif isinstance(ev, FileModified):
            looked_up = self._path_to_fid.get(ev.path)
            if looked_up is None:
                raise ReplayDivergenceError(
                    f"commit {self._commit_sha} ({self._commit_index}): "
                    f"cannot modify untracked path {ev.path!r}"
                )
            fid = looked_up
            event_kind = "modify"
            file_lines = ev.old_lines
            file_chars = ev.old_chars
            hunks_count = len(ev.hunks)
            changed_chars = sum(len(line) for h in ev.hunks for line in h.new_lines)

            if self.mode == "hunk":
                t0 = time.perf_counter_ns()
                for hunk in ev.hunks:
                    self.engine.update_lines(
                        fid,
                        hunk.old_start,
                        hunk.old_start + hunk.old_count,
                        hunk.new_lines,
                    )
                latency_ns = time.perf_counter_ns() - t0
            else:
                t0 = time.perf_counter_ns()
                self.engine.update_file_full(fid, ev.new_text)
                latency_ns = time.perf_counter_ns() - t0

        else:
            raise TypeError(f"unsupported replay event type: {type(ev).__name__}")

        return EventRecord(
            engine=self.engine.name,
            tau=self.engine.config.tau,
            mode=self.mode,
            commit_index=self._commit_index,
            commit_sha=self._commit_sha,
            event_kind=event_kind,
            path=ev.path,
            fid=fid,
            file_lines=file_lines,
            file_chars=file_chars,
            hunks=hunks_count,
            changed_chars=changed_chars,
            latency_ns=latency_ns,
            compactions_triggered=stats.compactions - comp_before,
            compaction_ns=stats.compaction_ns_total - comp_ns_before,
            buffer_entries=self.engine.buffer_entries,
            main_entries=self.engine.main_entries,
            chars_tokenized_delta=stats.chars_tokenized - tok_before,
        )

    def verify_against(
        self,
        shadow_lookup: Callable[[str], str],
        paths: Sequence[str] | None = None,
        *,
        sample_size: int | None = None,
        rng: random.Random | None = None,
    ) -> int:
        """Compare engine file texts against ``shadow_lookup`` and return count verified.

        When ``paths`` and ``sample_size`` are ``None``, also verifies that tracked live file IDs
        match ``engine.file_ids()`` exactly. Cost: O(sum of verified file lengths).

        Raises:
            ReplayDivergenceError: on any missing file, extra live file, or text mismatch.
        """
        if sample_size is not None and sample_size < 0:
            raise ValueError(f"sample_size must be >= 0, got {sample_size}")

        if paths is None:
            target_paths = sorted(self._path_to_fid)
            if sample_size is None:
                expected_fids = sorted(self._path_to_fid.values())
                actual_fids = self.engine.file_ids()
                if actual_fids != expected_fids:
                    raise ReplayDivergenceError(
                        f"commit {self._commit_sha} ({self._commit_index}): "
                        f"live fid set mismatch (expected {len(expected_fids)}, "
                        f"got {len(actual_fids)})"
                    )
        else:
            target_paths = list(paths)

        if sample_size is not None and sample_size < len(target_paths):
            sampler = rng if rng is not None else random.Random(42)
            target_paths = sampler.sample(target_paths, sample_size)

        for path in target_paths:
            fid = self._path_to_fid.get(path)
            if fid is None:
                raise ReplayDivergenceError(
                    f"commit {self._commit_sha} ({self._commit_index}): "
                    f"path {path!r} is missing from replayer map"
                )
            actual = self.engine.file_text(fid)
            expected = shadow_lookup(path)
            if actual != expected:
                snippet = _mismatch_snippet(expected, actual)
                raise ReplayDivergenceError(
                    f"commit {self._commit_sha} ({self._commit_index}) path {path!r} "
                    f"(fid={fid}) diverged: {snippet}"
                )

        return len(target_paths)

    def replay_all(
        self,
        builder: EventBuilder,
        *,
        verify_every: int = 0,
        verify_sample: int | None = None,
        verify_seed: int = 42,
        audit_at_end: bool = False,
    ) -> list[EventRecord]:
        """Run a complete replay from ``builder`` through this replayer.

        Loads the base snapshot, streams all commit events, verifies against the shadow store every
        ``verify_every`` commits (and once at the end when ``verify_every > 0``), and optionally
        runs ``engine.audit()`` at completion.
        """
        if verify_every < 0:
            raise ValueError(f"verify_every must be >= 0, got {verify_every}")

        rng = random.Random(verify_seed)
        self.load_base(builder.load_base())
        records: list[EventRecord] = []
        commits_applied = 0

        for ev in builder.iter_events():
            if isinstance(ev, CommitStart):
                if commits_applied > 0 and verify_every > 0 and commits_applied % verify_every == 0:
                    verified = self.verify_against(
                        builder.shadow_text,
                        sample_size=verify_sample,
                        rng=rng,
                    )
                    _logger.debug(
                        "verified %d files before commit %d (%s)",
                        verified,
                        ev.index,
                        ev.sha,
                    )
                self.apply(ev)
                commits_applied += 1
            else:
                rec = self.apply(ev)
                if rec is not None:
                    records.append(rec)

        if verify_every > 0:
            if set(self._path_to_fid) != set(builder.tracked_paths()):
                raise ReplayDivergenceError(
                    f"commit {self._commit_sha} ({self._commit_index}): "
                    "tracked path set differs from shadow store at end of replay"
                )
            self.verify_against(
                builder.shadow_text,
                sample_size=verify_sample,
                rng=rng,
            )

        if audit_at_end:
            self.engine.audit()

        return records


def _mismatch_snippet(expected: str, actual: str) -> str:
    """Describe the first character position where ``expected`` and ``actual`` differ."""
    limit = min(len(expected), len(actual))
    pos = limit
    for idx in range(limit):
        if expected[idx] != actual[idx]:
            pos = idx
            break
    exp_slice = expected[max(0, pos - 20) : pos + 40]
    act_slice = actual[max(0, pos - 20) : pos + 40]
    return (
        f"first diff at char {pos} (len expected={len(expected)}, actual={len(actual)}); "
        f"expected={exp_slice!r}, actual={act_slice!r}"
    )
