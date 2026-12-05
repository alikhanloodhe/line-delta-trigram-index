"""Smoke test: the package installs and imports."""

from __future__ import annotations

import trigram_delta


def test_version() -> None:
    assert trigram_delta.__version__ == "1.0.0"
