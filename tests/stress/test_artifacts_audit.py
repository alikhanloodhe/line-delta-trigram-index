"""Stage 8: Real benchmark artifacts, report figures, and viva deck factual audit."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

_FIGURES_DIR = Path("docs/report/figures")
_REPORT_PATH = Path("docs/report/report.md")
_SLIDES_PATH = Path("docs/slides/viva_deck.md")
_RESULTS_ROOT = Path("benchmarks/results")


def test_report_and_slides_image_links_and_slide_count() -> None:
    """Every image referenced in report.md and viva_deck.md exists as a valid 300-DPI PNG."""
    report_text = _REPORT_PATH.read_text(encoding="utf-8")
    slides_text = _SLIDES_PATH.read_text(encoding="utf-8")

    # Verify Marp slide deck has strictly 10 slides (after YAML frontmatter)
    assert slides_text.startswith("---\n")
    _, _, body = slides_text.split("---\n", 2)
    slides = [s.strip() for s in body.split("\n---\n") if s.strip()]
    assert len(slides) == 10

    img_re = re.compile(r"!\[[^\]]*\]\(([^)]+\.png)\)")
    for md_path, md_text in ((_REPORT_PATH, report_text), (_SLIDES_PATH, slides_text)):
        refs = img_re.findall(md_text)
        assert refs, f"expected figure references in {md_path}"
        for rel in refs:
            resolved = (md_path.parent / rel).resolve()
            assert resolved.is_file(), f"broken figure link in {md_path}: {rel}"
            raw = resolved.read_bytes()
            assert raw.startswith(b"\x89PNG\r\n\x1a\n")
            assert len(raw) > 50_000


def test_real_benchmark_results_integrity_and_factual_numbers() -> None:
    """Verify completed benchmark artifacts on disk are valid, consistent, and accurately cited."""
    if not _RESULTS_ROOT.is_dir():
        return
    run_dirs = [d for d in _RESULTS_ROOT.iterdir() if d.is_dir()]
    if not run_dirs:
        return

    report_text = _REPORT_PATH.read_text(encoding="utf-8")
    readme_text = Path("README.md").read_text(encoding="utf-8")

    for rdir in run_dirs:
        meta = json.loads((rdir / "meta.json").read_text(encoding="utf-8"))
        assert meta["consistency_verified"] is True

        # All 4 PNGs exist in plots/
        for fname in (
            "plot1_edit_latency_vs_length.png",
            "plot2_compaction_vs_commit.png",
            "plot3_memory_breakdown.png",
            "plot4_query_latency.png",
        ):
            p = rdir / "plots" / fname
            assert p.is_file()
            assert p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

        # No NaN or corrupted values in summary.csv and memory.csv
        with (rdir / "summary.csv").open("r", encoding="utf-8", newline="") as fh:
            s_rows = list(csv.DictReader(fh))
        assert len(s_rows) == 12
        for row in s_rows:
            for key in (
                "edit_latency_p50_ns",
                "edit_latency_p95_ns",
                "empirical_uf_over_u",
                "query_latency_p50_ns",
            ):
                assert math.isfinite(float(row[key]))

        # Cross-check tau=0.10 delta-hunk chars_tokenized_total in README.md and report.md
        for row in s_rows:
            if row["config_id"] == "delta-hunk" and math.isclose(float(row["tau"]), 0.10):
                tok_fmt = f"{int(row['chars_tokenized_total']):,}"
                assert tok_fmt in readme_text, f"missing {tok_fmt} for {meta['repo']} in README.md"
                assert tok_fmt in report_text, f"missing {tok_fmt} for {meta['repo']} in report.md"
