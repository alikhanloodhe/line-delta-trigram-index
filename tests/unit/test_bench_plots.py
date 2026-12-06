"""Unit tests for M10 ``bench/plots.py`` (DESIGN.md §6 M10, §11.4)."""

from __future__ import annotations

import csv
import json
import struct
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from trigram_delta.bench.plots import (
    CONFIG_COLORS,
    PLOT_DPI,
    compute_binned_stats,
    compute_cumulative_compaction,
    generate_all_plots,
    load_run_artifacts,
    select_target_tau,
)

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _make_synthetic_run_dir(
    run_dir: Path,
    *,
    taus: Sequence[float] = (0.05, 0.10, 0.20),
    zero_compactions: bool = False,
    include_ablation: bool = False,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "meta.json").write_text(
        json.dumps({"repo": "synth", "commits_replayed": 12, "seed": 42}) + "\n",
        encoding="utf-8",
    )

    configs = ["baseline-file", "delta-hunk", "delta-file"]
    if include_ablation:
        configs.append("baseline-hunk")

    event_fields = [
        "config_id",
        "engine",
        "tau",
        "mode",
        "commit_index",
        "commit_sha",
        "event_kind",
        "path",
        "fid",
        "file_lines",
        "file_chars",
        "hunks",
        "changed_chars",
        "latency_ns",
        "compactions_triggered",
        "compaction_ns",
        "buffer_entries",
        "main_entries",
        "chars_tokenized_delta",
    ]
    event_rows: list[dict[str, object]] = []
    for cfg in configs:
        eng = "baseline" if cfg.startswith("baseline") else "delta"
        mode = "file" if cfg.endswith("file") else "hunk"
        for tau in taus:
            for c_idx in range(12):
                file_chars = 200 * (2 ** (c_idx % 5))
                comp = (
                    0
                    if zero_compactions
                    else (1 if c_idx in (3, 8) and cfg == "baseline-file" else 0)
                )
                comp_ns = 0 if comp == 0 else 2_500_000
                tok = file_chars if cfg == "baseline-file" else 40
                lat = 200_000 + file_chars * 10 if cfg == "baseline-file" else 15_000
                event_rows.append(
                    {
                        "config_id": cfg,
                        "engine": eng,
                        "tau": tau,
                        "mode": mode,
                        "commit_index": c_idx,
                        "commit_sha": f"{c_idx:040x}",
                        "event_kind": "modify",
                        "path": "a.py",
                        "fid": 0,
                        "file_lines": file_chars // 20,
                        "file_chars": file_chars,
                        "hunks": 1,
                        "changed_chars": 20,
                        "latency_ns": lat,
                        "compactions_triggered": comp,
                        "compaction_ns": comp_ns,
                        "buffer_entries": 10,
                        "main_entries": 1000,
                        "chars_tokenized_delta": tok,
                    }
                )
    _write_csv(run_dir / "events.csv", event_fields, event_rows)

    mem_fields = [
        "config_id",
        "engine",
        "tau",
        "mode",
        "base_main_bytes",
        "base_store_bytes",
        "base_store_cache_bytes",
        "end_main_bytes",
        "end_buffer_bytes",
        "end_store_bytes",
        "end_store_cache_bytes",
        "peak_buffer_bytes",
        "peak_buffer_entries",
        "tracemalloc_current_bytes",
        "tracemalloc_peak_bytes",
    ]
    mem_rows: list[dict[str, object]] = []
    for cfg in configs:
        eng = "baseline" if cfg.startswith("baseline") else "delta"
        mode = "file" if cfg.endswith("file") else "hunk"
        for tau in taus:
            mem_rows.append(
                {
                    "config_id": cfg,
                    "engine": eng,
                    "tau": tau,
                    "mode": mode,
                    "base_main_bytes": 1_000_000,
                    "base_store_bytes": 800_000,
                    "base_store_cache_bytes": 250_000,
                    "end_main_bytes": 1_500_000 if eng == "baseline" else 2_400_000,
                    "end_buffer_bytes": 120_000,
                    "end_store_bytes": 900_000,
                    "end_store_cache_bytes": 300_000,
                    "peak_buffer_bytes": 450_000 if eng == "baseline" else 180_000,
                    "peak_buffer_entries": 500,
                    "tracemalloc_current_bytes": 4_000_000,
                    "tracemalloc_peak_bytes": 5_000_000,
                }
            )
    _write_csv(run_dir / "memory.csv", mem_fields, mem_rows)

    q_fields = [
        "config_id",
        "engine",
        "tau",
        "mode",
        "checkpoint_event_idx",
        "commit_index",
        "query_id",
        "query_class",
        "latency_ns",
        "result_count",
        "result_hash",
    ]
    q_rows: list[dict[str, object]] = []
    for cfg in [*configs, "oracle"]:
        eng = (
            "oracle"
            if cfg == "oracle"
            else ("baseline" if cfg.startswith("baseline") else "delta")
        )
        mode = "file" if cfg in ("oracle", "baseline-file", "delta-file") else "hunk"
        cfg_taus = [0.0] if cfg == "oracle" else list(taus)
        for tau in cfg_taus:
            for q_idx in range(6):
                lat = 3_000_000 if cfg == "oracle" else 40_000 + q_idx * 5_000
                q_rows.append(
                    {
                        "config_id": cfg,
                        "engine": eng,
                        "tau": tau,
                        "mode": mode,
                        "checkpoint_event_idx": 5,
                        "commit_index": 4,
                        "query_id": q_idx,
                        "query_class": "rare",
                        "latency_ns": lat,
                        "result_count": 2,
                        "result_hash": "a" * 64,
                    }
                )
    _write_csv(run_dir / "queries.csv", q_fields, q_rows)
    return run_dir


def test_select_target_tau() -> None:
    assert select_target_tau([0.02, 0.05, 0.10, 0.20], 0.10) == 0.10
    assert select_target_tau([0.02, 0.05, 0.20], 0.10) == 0.05
    with pytest.raises(ValueError):
        select_target_tau([], 0.10)


def test_compute_binned_stats_properties() -> None:
    assert compute_binned_stats([], []) == []
    assert compute_binned_stats([0, -5], [10.0, 20.0]) == []

    # Single distinct x collapses to one bin
    single = compute_binned_stats([100, 100, 100], [10.0, 20.0, 30.0])
    assert len(single) == 1
    assert single[0].bin_center == 100.0
    assert single[0].count == 3
    assert single[0].median == 20.0
    assert single[0].p95 == 30.0

    # Log-spaced spread across decades
    xs = [10, 10, 100, 100, 1000, 1000, 10000, 10000]
    ys = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]
    bins = compute_binned_stats(xs, ys, n_bins=4, min_bin_count=2)
    assert len(bins) == 4
    assert all(b.count == 2 for b in bins)
    assert [b.median for b in bins] == [1.0, 10.0, 100.0, 1000.0]
    assert [b.p95 for b in bins] == [3.0, 30.0, 300.0, 3000.0]

    with pytest.raises(ValueError):
        compute_binned_stats([1], [1.0, 2.0])


def test_compute_cumulative_compaction() -> None:
    events = [
        {
            "config_id": "baseline-file",
            "tau": "0.10",
            "commit_index": "1",
            "compaction_ns": "500000",
            "compactions_triggered": "1",
        },
        {
            "config_id": "baseline-file",
            "tau": "0.10",
            "commit_index": "1",
            "compaction_ns": "500000",
            "compactions_triggered": "1",
        },
        {
            "config_id": "baseline-file",
            "tau": "0.10",
            "commit_index": "3",
            "compaction_ns": "2000000",
            "compactions_triggered": "1",
        },
        {
            "config_id": "delta-hunk",
            "tau": "0.10",
            "commit_index": "2",
            "compaction_ns": "9000000",
            "compactions_triggered": "1",
        },
    ]
    xs, ys, total = compute_cumulative_compaction(events, "baseline-file", 0.10, max_commit=4)
    assert xs == [0, 1, 2, 3, 4]
    assert ys == [0.0, 1.0, 1.0, 3.0, 3.0]
    assert total == 3


def test_lazy_import_and_missing_matplotlib_error(tmp_path: Path) -> None:
    run_dir = _make_synthetic_run_dir(tmp_path / "run_lazy")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules['matplotlib'] = None; "
                "import trigram_delta, trigram_delta.bench, trigram_delta.bench.plots as p; "
                f"p.generate_all_plots({str(run_dir)!r})"
            ),
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode != 0
    stderr = proc.stderr.decode("utf-8", errors="replace")
    assert "RuntimeError: matplotlib is required to generate plots" in stderr


def _read_png_dpi(png_path: Path) -> tuple[int, int] | None:
    """Parse PNG pHYs chunk (pixels per meter) to verify 300 DPI."""
    raw = png_path.read_bytes()
    assert raw.startswith(_PNG_MAGIC)
    pos = 8
    while pos + 8 <= len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        data = raw[pos + 8 : pos + 8 + length]
        if ctype == b"pHYs" and len(data) == 9:
            ppu_x, ppu_y, unit = struct.unpack(">IIB", data)
            if unit == 1:
                return round(ppu_x * 0.0254), round(ppu_y * 0.0254)
        pos += 12 + length
    return None


@pytest.mark.parametrize(
    ("taus", "zero_compactions", "include_ablation"),
    [
        ((0.05, 0.10, 0.20), False, False),
        ((0.02,), True, True),
    ],
)
def test_generate_all_plots_renders_300dpi_pngs(
    tmp_path: Path,
    taus: Sequence[float],
    zero_compactions: bool,
    include_ablation: bool,
) -> None:
    pytest.importorskip("matplotlib")
    run_dir = _make_synthetic_run_dir(
        tmp_path / "run_plots",
        taus=taus,
        zero_compactions=zero_compactions,
        include_ablation=include_ablation,
    )
    artifacts = load_run_artifacts(run_dir)
    assert artifacts.meta["repo"] == "synth"

    outputs = generate_all_plots(run_dir)
    assert [p.name for p in outputs] == [
        "plot1_edit_latency_vs_length.png",
        "plot2_compaction_vs_commit.png",
        "plot3_memory_breakdown.png",
        "plot4_query_latency.png",
    ]
    for p in outputs:
        assert p.is_file()
        assert p.stat().st_size > 10_000
        dpi = _read_png_dpi(p)
        if dpi is not None:
            assert dpi == (PLOT_DPI, PLOT_DPI)

    # Confirm Okabe-Ito palette completeness
    assert {"baseline-file", "delta-hunk", "delta-file", "oracle"}.issubset(CONFIG_COLORS)
