"""Stage 1: Automated AST architectural & hot-path compliance audit (DESIGN.md §12.3, §13.3)."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src" / "trigram_delta"
_DEMO = _ROOT / "demo"
_TESTS = _ROOT / "tests"


def _iter_py_files(*dirs: Path) -> list[Path]:
    out: list[Path] = []
    for base in dirs:
        if base.is_dir():
            out.extend(sorted(base.rglob("*.py")))
    return out


def _imported_modules(tree: ast.AST) -> list[str]:
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            mods.append(node.module)
    return mods


def test_layer_dependency_boundaries() -> None:
    """Enforce downward-only layer dependencies and protocol-only engine access."""
    for path in _iter_py_files(_SRC / "core"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for mod in _imported_modules(tree):
            assert not mod.startswith(
                (
                    "trigram_delta.engines",
                    "trigram_delta.diffing",
                    "trigram_delta.replay",
                    "trigram_delta.bench",
                    "demo",
                )
            ), f"{path} violates core/ dependency boundary by importing {mod}"

    for path in _iter_py_files(_SRC / "diffing"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for mod in _imported_modules(tree):
            assert not mod.startswith(
                (
                    "trigram_delta.engines",
                    "trigram_delta.replay",
                    "trigram_delta.bench",
                    "demo",
                )
            ), f"{path} violates diffing/ dependency boundary by importing {mod}"

    for path in _iter_py_files(_SRC / "engines"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for mod in _imported_modules(tree):
            assert not mod.startswith(
                ("trigram_delta.replay", "trigram_delta.bench", "demo")
            ), f"{path} violates engines/ dependency boundary by importing {mod}"

    banned_engine_internals = (
        "trigram_delta.engines.baseline",
        "trigram_delta.engines.delta",
        "trigram_delta.engines.oracle",
        "trigram_delta.engines._shared",
    )
    for path in _iter_py_files(_SRC / "replay", _SRC / "bench", _DEMO):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for mod in _imported_modules(tree):
            assert not mod.startswith(banned_engine_internals), (
                f"{path} imports forbidden engine internal {mod}"
            )


def test_banned_hot_path_and_hygiene_patterns() -> None:
    """Enforce zero .splitlines(), text=True, print(), global random, type: ignore, etc."""
    quiet_library_files = _iter_py_files(
        _SRC / "core",
        _SRC / "diffing",
        _SRC / "engines",
        _SRC / "replay",
    ) + [
        p
        for p in _iter_py_files(_SRC / "bench")
        if p.name in {"workload.py", "memory.py", "metrics.py", "runner.py", "plots.py"}
    ]

    for path in _iter_py_files(_SRC):
        src_text = path.read_text(encoding="utf-8")
        tree = ast.parse(src_text, filename=str(path))

        assert "# type: ignore" not in src_text, f"forbidden '# type: ignore' in {path}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr == "splitlines":
                    pytest.fail(f"forbidden .splitlines() call in {path}:{node.lineno}")

                if isinstance(node.func, ast.Attribute) and node.func.attr in ("run", "Popen"):
                    for kw in node.keywords:
                        if (
                            kw.arg in ("text", "universal_newlines")
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value is True
                        ):
                            pytest.fail(
                                f"forbidden subprocess {kw.arg}=True in {path}:{node.lineno}"
                            )

                if (
                    path in quiet_library_files
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "print"
                ):
                    pytest.fail(f"forbidden print() call in {path}:{node.lineno}")

                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "random"
                    and node.func.attr != "Random"
                ):
                    pytest.fail(
                        f"forbidden global random.{node.func.attr}() in {path}:{node.lineno}"
                    )


def test_no_global_random_and_future_annotations_everywhere() -> None:
    """Every .py file under src/, tests/, demo/ uses __future__.annotations & no global random."""
    for path in _iter_py_files(_SRC, _TESTS, _DEMO):
        src_text = path.read_text(encoding="utf-8")
        tree = ast.parse(src_text, filename=str(path))

        has_future = any(
            isinstance(stmt, ast.ImportFrom)
            and stmt.module == "__future__"
            and any(alias.name == "annotations" for alias in stmt.names)
            for stmt in tree.body
        )
        assert has_future, f"missing 'from __future__ import annotations' in {path}"

        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "random"
                and node.func.attr != "Random"
            ):
                pytest.fail(f"forbidden global random.{node.func.attr}() in {path}:{node.lineno}")


def test_delta_and_baseline_compaction_hygiene() -> None:
    """Verify no defaultdict for delta_buf and no sorted() inside engine compact() methods."""
    delta_path = _SRC / "engines" / "delta.py"
    delta_text = delta_path.read_text(encoding="utf-8")
    delta_tree = ast.parse(delta_text, filename=str(delta_path))
    for node in ast.walk(delta_tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and target.attr == "delta_buf"
                    and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "defaultdict"
                ):
                    pytest.fail("delta_buf must be a plain dict, not defaultdict")

    for engine_file in (_SRC / "engines" / "delta.py", _SRC / "engines" / "baseline.py"):
        tree = ast.parse(engine_file.read_text(encoding="utf-8"), filename=str(engine_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "compact":
                for inner in ast.walk(node):
                    if (
                        isinstance(inner, ast.Call)
                        and isinstance(inner.func, ast.Name)
                        and inner.func.id == "sorted"
                    ):
                        pytest.fail(f"forbidden sorted() inside {engine_file}::compact()")


def test_stdlib_only_and_lazy_import_isolation() -> None:
    """Core, engines, diffing, replay, and bench.plots import cleanly without third-party extras."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "sys.modules['matplotlib'] = None; "
                "sys.modules['streamlit'] = None; "
                "import trigram_delta, trigram_delta.core, trigram_delta.diffing, "
                "trigram_delta.engines, trigram_delta.replay, trigram_delta.bench, "
                "trigram_delta.bench.plots; "
                "print('ISOLATION_OK')"
            ),
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    assert b"ISOLATION_OK" in proc.stdout
