"""M10: seeded query sampling (rare / medium / common / multi-line) and JSON I/O."""

from __future__ import annotations

import json
import math
import random
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, cast

from trigram_delta.core.text import normalize, split_lines_lf

__all__ = [
    "IDENTIFIER_RE",
    "QueryClass",
    "SampledQuery",
    "load_queries",
    "sample_queries",
    "save_queries",
]

QueryClass = Literal["rare", "medium", "common", "multiline"]

IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")


@dataclass(frozen=True, slots=True)
class SampledQuery:
    """A deterministically sampled benchmark query.

    Attributes:
        query_id: 0-based sequential identifier within the saved workload.
        query_class: Frequency bucket (``"rare"``, ``"medium"``, ``"common"``, or ``"multiline"``).
        pattern: Exact literal substring query pattern (normalized LF for multi-line).
        doc_freq: Number of base-corpus documents containing ``pattern``.
    """

    query_id: int
    query_class: QueryClass
    pattern: str
    doc_freq: int


def sample_queries(
    texts: Sequence[str],
    rng: random.Random,
    n_per_class: int = 100,
    n_multiline: int = 20,
) -> list[SampledQuery]:
    """Sample rare, medium, common, and multi-line queries deterministically from ``texts``.

    Identifiers matching ``[A-Za-z_][A-Za-z0-9_]{3,}`` are bucketed by document frequency:
    ``rare`` (``df <= 3``), ``common`` (top 10% of all identifiers by ``df`` with ``df > 3``),
    and ``medium`` (``df > 3`` and not in ``common``). Multi-line queries take the last <= 8
    characters of one line + ``"\\n"`` + the first <= 8 characters of the next non-empty line.
    All intermediate pools are sorted before calling ``rng.sample`` so set iteration order
    never leaks into the output (DESIGN.md §6 M10, §12.2).

    Cost: O(total characters in ``texts`` + M log M) for M distinct identifiers.
    """
    if n_per_class < 0:
        raise ValueError(f"n_per_class must be >= 0, got {n_per_class}")
    if n_multiline < 0:
        raise ValueError(f"n_multiline must be >= 0, got {n_multiline}")

    norm_texts = [normalize(t) for t in texts]

    df: dict[str, int] = {}
    for text in norm_texts:
        for ident in set(IDENTIFIER_RE.findall(text)):
            df[ident] = df.get(ident, 0) + 1

    ordered = sorted(df.items(), key=lambda kv: (kv[1], kv[0]))
    total_idents = len(ordered)

    rare_pool: list[tuple[str, int]] = [(ident, c) for ident, c in ordered if c <= 3]
    if total_idents > 0:
        top_k = max(1, math.ceil(0.10 * total_idents))
        top_slice = ordered[-top_k:]
        common_pool = [(ident, c) for ident, c in top_slice if c > 3]
        common_names = {ident for ident, _ in common_pool}
        medium_pool = [
            (ident, c) for ident, c in ordered if c > 3 and ident not in common_names
        ]
    else:
        common_pool = []
        medium_pool = []

    sampled: list[SampledQuery] = []
    buckets: tuple[tuple[QueryClass, list[tuple[str, int]]], ...] = (
        ("rare", rare_pool),
        ("medium", medium_pool),
        ("common", common_pool),
    )
    for q_class, pool in buckets:
        if not pool or n_per_class == 0:
            continue
        chosen = rng.sample(pool, min(n_per_class, len(pool)))
        for ident, count in chosen:
            sampled.append(
                SampledQuery(
                    query_id=len(sampled),
                    query_class=q_class,
                    pattern=ident,
                    doc_freq=count,
                )
            )

    if n_multiline > 0:
        multiline_candidates: set[str] = set()
        for text in norm_texts:
            chunks = split_lines_lf(text)
            for idx in range(len(chunks) - 1):
                prev_chunk = chunks[idx]
                next_chunk = chunks[idx + 1]
                if not prev_chunk.endswith("\n"):
                    continue
                prev_body = prev_chunk[:-1]
                next_body = next_chunk[:-1] if next_chunk.endswith("\n") else next_chunk
                if not prev_body or not next_body:
                    continue
                pattern = f"{prev_body[-8:]}\n{next_body[:8]}"
                if len(pattern) >= 3:
                    multiline_candidates.add(pattern)

        ml_pool = sorted(multiline_candidates)
        if ml_pool:
            chosen_ml = rng.sample(ml_pool, min(n_multiline, len(ml_pool)))
            for pattern in chosen_ml:
                pat_df = sum(1 for t in norm_texts if pattern in t)
                sampled.append(
                    SampledQuery(
                        query_id=len(sampled),
                        query_class="multiline",
                        pattern=pattern,
                        doc_freq=pat_df,
                    )
                )

    return sampled


def save_queries(queries: Sequence[SampledQuery], path: Path) -> None:
    """Serialize ``queries`` to ``path`` as deterministic UTF-8 JSON. O(len(queries))."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(q) for q in queries]
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_queries(path: Path) -> list[SampledQuery]:
    """Load :class:`SampledQuery` objects from a JSON file written by :func:`save_queries`."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"expected JSON list in {path}")
    out: list[SampledQuery] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f"expected JSON object entry in {path}")
        q_class_raw = item["query_class"]
        if q_class_raw not in ("rare", "medium", "common", "multiline"):
            raise ValueError(f"invalid query_class {q_class_raw!r} in {path}")
        out.append(
            SampledQuery(
                query_id=int(item["query_id"]),
                query_class=cast(QueryClass, q_class_raw),
                pattern=str(item["pattern"]),
                doc_freq=int(item["doc_freq"]),
            )
        )
    return out
