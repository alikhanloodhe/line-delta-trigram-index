"""Private helpers shared by the engines: the rarest-first query and store auditing.

These sit in ``engines/`` rather than ``core/`` because they are engine internals, not part of the
frozen core API (DESIGN.md §13.3). Both indexed engines run the *same* query procedure, so the
comparison between them is fair (DESIGN.md §3 principle 2, §7.4).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from trigram_delta.core.errors import InvariantViolation
from trigram_delta.core.line_store import LineStore
from trigram_delta.core.stats import IndexStats
from trigram_delta.core.text import normalize, split_lines_lf
from trigram_delta.core.trigrams import query_trigrams

__all__ = ["audit_store", "merge_sorted_disjoint", "rarest_first_query"]


def rarest_first_query(
    pattern: str,
    store: LineStore,
    stats: IndexStats,
    size: Callable[[str], int],
    candidates: Callable[[str], Iterable[int]],
    live: Callable[[str, int], bool],
) -> set[int]:
    """Shared query skeleton (DESIGN.md §7.4).

    Args:
        pattern: The raw query. It is normalized here.
        store: The engine's line store, used for short-query scans and exact verification.
        stats: Query counters are updated here.
        size: Estimated posting size of a trigram (``|I[g]| + |B[g]|``), used for ordering.
        candidates: The live fids for one trigram (used for the rarest trigram only).
        live: Whether file ``fid`` currently contains trigram ``g``.

    Cost: O(|I[g0]| + |B[g0]| + |C|·r·log N) to filter, plus O(Σ L) over the surviving candidates
    to verify.
    """
    p = normalize(pattern)
    stats.queries += 1
    if len(p) < 3:  # no trigrams: fall back to an exact scan (FR-06, TC-10)
        stats.short_query_scans += 1
        ids = store.ids()
        stats.candidates_verified += len(ids)
        return {fid for fid in ids if p in store.text(fid)}

    grams = query_trigrams(p)
    grams.sort(key=size)  # rarest first (NFR-03); stable, so ties keep first-occurrence order
    cand = set(candidates(grams[0]))
    for g in grams[1:]:
        if not cand:
            break
        cand = {fid for fid in cand if live(g, fid)}
    stats.candidates_verified += len(cand)
    return {fid for fid in cand if p in store.text(fid)}


def merge_sorted_disjoint(a: list[int], b: list[int]) -> list[int]:
    """Two-pointer merge of two strictly ascending, disjoint lists. O(len(a) + len(b))."""
    if not b:
        return a
    if not a:
        return b
    out: list[int] = []
    i = j = 0
    la, lb = len(a), len(b)
    while i < la and j < lb:
        if a[i] < b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    if i < la:
        out.extend(a[i:])
    if j < lb:
        out.extend(b[j:])
    return out


def audit_store(store: LineStore) -> None:
    """Check INV-01 for every live file: canonical chunks and a consistent text cache."""
    for fid in store.ids():
        chunks = list(store.chunks(fid))
        joined = "".join(chunks)
        if chunks != split_lines_lf(joined):
            raise InvariantViolation(f"INV-01: file {fid} chunks are not canonical")
        if store.text(fid) != joined:
            raise InvariantViolation(f"INV-01: file {fid} text cache is stale")
