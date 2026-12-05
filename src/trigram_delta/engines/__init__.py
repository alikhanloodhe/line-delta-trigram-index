"""Engine implementations and ENGINE_REGISTRY (DESIGN.md §6 M5-M7).

Code outside ``engines/`` (replay, bench, demo, tests) should create engines through
:func:`create_engine` or :data:`ENGINE_REGISTRY`, never by importing engine internals
(DESIGN.md §13.3 rule 2). Every engine can be built as ``EngineClass(config)``, with
``config=None`` meaning the default :class:`~trigram_delta.core.config.IndexConfig`.
"""

from __future__ import annotations

from collections.abc import Callable

from trigram_delta.core.config import IndexConfig
from trigram_delta.core.protocol import TrigramIndex
from trigram_delta.engines.baseline import FileDirtyBufferIndex
from trigram_delta.engines.delta import LineDeltaIndex
from trigram_delta.engines.oracle import BruteForceOracle

__all__ = [
    "ENGINE_REGISTRY",
    "BruteForceOracle",
    "EngineFactory",
    "FileDirtyBufferIndex",
    "LineDeltaIndex",
    "create_engine",
]

EngineFactory = Callable[[IndexConfig | None], TrigramIndex]

ENGINE_REGISTRY: dict[str, EngineFactory] = {
    BruteForceOracle.name: BruteForceOracle,
    FileDirtyBufferIndex.name: FileDirtyBufferIndex,
    LineDeltaIndex.name: LineDeltaIndex,
}
"""Engine name → factory: ``"oracle"``, ``"baseline"`` and ``"delta"``."""


def create_engine(name: str, config: IndexConfig | None = None) -> TrigramIndex:
    """Create a registered engine by name.

    Raises:
        KeyError: if ``name`` is not registered.
    """
    try:
        factory = ENGINE_REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(ENGINE_REGISTRY))
        raise KeyError(f"unknown engine {name!r}; known engines: {known}") from None
    return factory(config)
