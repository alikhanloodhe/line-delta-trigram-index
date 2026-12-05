"""Shared pytest fixtures (engine factories, small corpora, seeds)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from trigram_delta.core.config import IndexConfig
from trigram_delta.core.protocol import TrigramIndex
from trigram_delta.engines import ENGINE_REGISTRY

ENGINE_NAMES = sorted(ENGINE_REGISTRY)

# Small trigger values so that indexed engines compact often inside short tests.
TEST_CONFIG: dict[str, Any] = {"tau": 0.1, "min_compact_entries": 4}

EngineMaker = Callable[..., TrigramIndex]


@pytest.fixture(params=ENGINE_NAMES)
def engine_name(request: pytest.FixtureRequest) -> str:
    """Each registered engine name in turn. New engines join every contract test automatically."""
    name: str = request.param
    return name


@pytest.fixture
def make_engine(engine_name: str) -> EngineMaker:
    """Factory: ``make_engine(**config_overrides)`` builds the current engine with a test config."""

    def make(**overrides: Any) -> TrigramIndex:
        return ENGINE_REGISTRY[engine_name](IndexConfig(**{**TEST_CONFIG, **overrides}))

    return make


@pytest.fixture
def engine(make_engine: EngineMaker) -> TrigramIndex:
    """A fresh engine with the default test config."""
    return make_engine()


@pytest.fixture
def sample_corpus() -> list[str]:
    """A small corpus covering empty, short, CRLF, blank-line and code-like files."""
    return [
        "def compute_tax(x):\n    return x * 0.2\n\n\ndef main():\n    return compute_tax(10)\n",
        "",
        "ab",
        "class Foo:\r\n    pass\r\n",
        "\n\n\n",
        "return return return\nno newline at end",
    ]
