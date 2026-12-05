"""M4: bucket_sort_by_fid, the O(|B| + D) regrouping of buffer entries shared by both engines.

Both engines must produce, for each touched trigram, its buffered entries sorted by fid, so they
can be two-pointer merged into the sorted main posting lists. A comparison sort would cost
O(|B| log |B|). File ids are dense integers in ``[0, D)``, so a bucket sort does it in
O(|B| + D) (NFR-02, DESIGN.md §6 M4).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TypeVar

__all__ = ["bucket_sort_by_fid"]

T = TypeVar("T")


def bucket_sort_by_fid(
    entries_by_trigram: Mapping[str, Iterable[tuple[int, T]]], d: int
) -> dict[str, list[tuple[int, T]]]:
    """Regroup buffer entries so each trigram's list is sorted by fid (ascending).

    Args:
        entries_by_trigram: For each trigram, its ``(fid, payload)`` entries in any order. The
            Line-Delta engine passes ``{g: m.items() for g, m in delta_buf.items()}``.
        d: The fid range size (``next_file_id``). Every fid must satisfy ``0 <= fid < d``.

    Returns:
        A dict mapping each trigram with at least one entry to its entries sorted by fid. Entries
        that share a fid keep their input order (the sort is stable).

    Cost: O(|B| + D) time and extra space, with no comparisons between fids.

    Raises:
        ValueError: if a fid is outside ``[0, d)``.

    >>> bucket_sort_by_fid({"abc": [(2, "x"), (0, "y")], "bcd": [(1, "z")]}, 3)
    {'abc': [(0, 'y'), (2, 'x')], 'bcd': [(1, 'z')]}
    """
    buckets: list[list[tuple[str, T]]] = [[] for _ in range(d)]
    for g, entries in entries_by_trigram.items():
        for fid, payload in entries:
            if not 0 <= fid < d:
                raise ValueError(f"fid {fid} outside the dense range [0, {d})")
            buckets[fid].append((g, payload))

    out: dict[str, list[tuple[int, T]]] = {}
    for fid, bucket in enumerate(buckets):
        for g, payload in bucket:
            lst = out.get(g)
            if lst is None:
                out[g] = lst = []
            lst.append((fid, payload))
    return out
