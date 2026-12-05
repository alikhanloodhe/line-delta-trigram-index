"""Line-Level Signed Frequency-Delta Trigram Index.

See docs/DESIGN.md for the full design.
"""

from __future__ import annotations

from trigram_delta.core.config import IndexConfig
from trigram_delta.core.protocol import TrigramIndex
from trigram_delta.core.stats import IndexStats
from trigram_delta.engines import ENGINE_REGISTRY, create_engine

__version__ = "1.0.0"

__all__ = [
    "ENGINE_REGISTRY",
    "IndexConfig",
    "IndexStats",
    "TrigramIndex",
    "__version__",
    "create_engine",
]
