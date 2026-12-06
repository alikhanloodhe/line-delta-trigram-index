"""M10: the four report plots (300 DPI PNG, Okabe-Ito palette, lazy matplotlib import)."""

from __future__ import annotations

import csv
import json
import logging
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trigram_delta.bench.metrics import percentile
from trigram_delta.bench.runner import resolve_results_dir

__all__ = [
    "CONFIG_COLORS",
    "CONFIG_LABELS",
    "CONFIG_MARKERS",
    "CONFIG_ORDER",
    "PLOT_DPI",
    "BinnedPoint",
    "RunArtifacts",
    "compute_binned_stats",
    "compute_cumulative_compaction",
    "generate_all_plots",
    "load_run_artifacts",
    "plot_compaction_vs_commit",
    "plot_edit_latency_vs_length",
    "plot_memory_breakdown",
    "plot_query_latency",
    "select_target_tau",
]

_logger = logging.getLogger(__name__)

PLOT_DPI: int = 300

# Colour-blind-safe Okabe-Ito palette (DESIGN.md §11.4)
CONFIG_COLORS: dict[str, str] = {
    "baseline-file": "#D55E00",
    "delta-hunk": "#0072B2",
    "delta-file": "#009E73",
    "baseline-hunk": "#CC79A7",
    "oracle": "#E69F00",
}

CONFIG_LABELS: dict[str, str] = {
    "baseline-file": "Baseline (file)",
    "delta-hunk": "Line-Delta (hunk)",
    "delta-file": "Line-Delta (file / watcher)",
    "baseline-hunk": "Baseline (hunk)",
    "oracle": "Brute-Force Oracle",
}

CONFIG_MARKERS: dict[str, str] = {
    "baseline-file": "s",
    "delta-hunk": "o",
    "delta-file": "^",
    "baseline-hunk": "D",
    "oracle": "x",
}

CONFIG_ORDER: tuple[str, ...] = (
    "baseline-file",
    "delta-hunk",
    "delta-file",
    "baseline-hunk",
    "oracle",
)

_STORE_CHUNKS_COLOR = "#999999"
_STORE_CACHE_COLOR = "#56B4E9"

_TAU_LINESTYLES: tuple[tuple[float, str], ...] = (
    (0.05, "--"),
    (0.10, "-"),
    (0.20, ":"),
    (0.02, "-."),
)


@dataclass(frozen=True, slots=True)
class BinnedPoint:
    """Summary of one logarithmic file-length bin."""

    bin_center: float
    count: int
    median: float
    p95: float


@dataclass(frozen=True, slots=True)
class RunArtifacts:
    """Raw CSV rows and metadata loaded from a benchmark output directory."""

    results_dir: Path
    meta: dict[str, Any]
    events: list[dict[str, str]]
    queries: list[dict[str, str]]
    memory: list[dict[str, str]]


# --------------------------------------------------------------------------- pure data-prep helpers


def load_run_artifacts(results_dir: Path | str) -> RunArtifacts:
    """Load ``meta.json``, ``events.csv``, ``queries.csv``, and ``memory.csv`` from a run dir.

    Cost: O(total CSV rows).
    """
    resolved = resolve_results_dir(Path(results_dir))
    meta_path = resolved / "meta.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(raw_meta, dict):
            meta = raw_meta

    return RunArtifacts(
        results_dir=resolved,
        meta=meta,
        events=_read_csv(resolved / "events.csv"),
        queries=_read_csv(resolved / "queries.csv"),
        memory=_read_csv(resolved / "memory.csv"),
    )


def select_target_tau(available_taus: Collection[float], target_tau: float) -> float:
    """Return ``target_tau`` if present, else the closest available ``tau`` deterministically.

    Cost: O(len(available_taus) log len(available_taus)).
    """
    if not available_taus:
        raise ValueError("no available tau values")
    ordered = sorted({float(t) for t in available_taus})
    for t in ordered:
        if math.isclose(t, target_tau, rel_tol=1e-9, abs_tol=1e-12):
            return t
    return min(ordered, key=lambda t: (abs(t - target_tau), t))


def compute_binned_stats(
    xs: Sequence[int | float],
    ys: Sequence[float],
    *,
    n_bins: int = 10,
    min_bin_count: int = 1,
) -> list[BinnedPoint]:
    """Bin positive ``xs`` logarithmically and compute median (p50) and p95 per bin.

    Points with ``x <= 0`` are excluded. Uses nearest-rank percentiles. Cost: O(n log n).
    """
    if len(xs) != len(ys):
        raise ValueError(f"xs and ys lengths must match ({len(xs)} != {len(ys)})")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    if min_bin_count < 1:
        raise ValueError(f"min_bin_count must be >= 1, got {min_bin_count}")

    pairs = [(float(x), float(y)) for x, y in zip(xs, ys, strict=True) if x > 0]
    if not pairs:
        return []

    min_x = min(x for x, _ in pairs)
    max_x = max(x for x, _ in pairs)
    if math.isclose(min_x, max_x, rel_tol=1e-12, abs_tol=1e-12):
        vals = [y for _, y in pairs]
        if len(vals) < min_bin_count:
            return []
        return [
            BinnedPoint(
                bin_center=min_x,
                count=len(vals),
                median=percentile(vals, 50.0),
                p95=percentile(vals, 95.0),
            )
        ]

    log_min = math.log10(min_x)
    log_max = math.log10(max_x)
    span = log_max - log_min
    buckets: list[list[float]] = [[] for _ in range(n_bins)]
    for x, y in pairs:
        pos = (math.log10(x) - log_min) / span
        idx = min(n_bins - 1, max(0, int(pos * n_bins)))
        buckets[idx].append(y)

    out: list[BinnedPoint] = []
    for idx, bucket in enumerate(buckets):
        if len(bucket) < min_bin_count:
            continue
        edge_lo = 10.0 ** (log_min + (idx / n_bins) * span)
        edge_hi = 10.0 ** (log_min + ((idx + 1) / n_bins) * span)
        out.append(
            BinnedPoint(
                bin_center=math.sqrt(edge_lo * edge_hi),
                count=len(bucket),
                median=percentile(bucket, 50.0),
                p95=percentile(bucket, 95.0),
            )
        )
    return out


def compute_cumulative_compaction(
    events: Sequence[Mapping[str, str]],
    config_id: str,
    tau: float,
    max_commit: int,
) -> tuple[list[int], list[float], int]:
    """Aggregate cumulative compaction time (ms) per commit index for ``(config_id, tau)``.

    Returns ``(commit_indices, cumulative_ms, total_compactions)``.
    Cost: O(len(events) + max_commit).
    """
    if max_commit < 0:
        return [], [], 0

    ns_by_commit: dict[int, int] = {}
    total_compactions = 0
    for row in events:
        if row.get("config_id") != config_id:
            continue
        row_tau = float(row.get("tau", "0"))
        if not math.isclose(row_tau, tau, rel_tol=1e-9, abs_tol=1e-12):
            continue
        c_idx = int(row["commit_index"])
        if c_idx < 0:
            continue
        ns_by_commit[c_idx] = ns_by_commit.get(c_idx, 0) + int(row["compaction_ns"])
        total_compactions += int(row["compactions_triggered"])

    xs = list(range(max_commit + 1))
    ys: list[float] = []
    running_ns = 0
    for c_idx in xs:
        running_ns += ns_by_commit.get(c_idx, 0)
        ys.append(running_ns / 1_000_000.0)
    return xs, ys, total_compactions


# --------------------------------------------------------------------------- plotting entry points


def generate_all_plots(results_dir: Path | str, *, target_tau: float = 0.10) -> list[Path]:
    """Generate all four 300-DPI PNG plots in ``<results_dir>/plots/``.

    Imports ``matplotlib`` lazily with the headless ``Agg`` backend. Cost: O(total CSV rows).
    """
    artifacts = load_run_artifacts(results_dir)
    plots_dir = artifacts.results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        plot_edit_latency_vs_length(
            artifacts,
            plots_dir / "plot1_edit_latency_vs_length.png",
            target_tau=target_tau,
        ),
        plot_compaction_vs_commit(
            artifacts,
            plots_dir / "plot2_compaction_vs_commit.png",
        ),
        plot_memory_breakdown(
            artifacts,
            plots_dir / "plot3_memory_breakdown.png",
            target_tau=target_tau,
        ),
        plot_query_latency(
            artifacts,
            plots_dir / "plot4_query_latency.png",
            target_tau=target_tau,
        ),
    ]
    _logger.info("Generated %d plots in %s", len(outputs), plots_dir)
    return outputs


def plot_edit_latency_vs_length(
    artifacts: RunArtifacts,
    out_path: Path,
    *,
    target_tau: float = 0.10,
) -> Path:
    """Plot 1: binned median + p95 edit latency (us) and ``chars_tokenized`` vs file length ``L``.

    Cost: O(len(artifacts.events) log len(artifacts.events)).
    """
    plt = _import_pyplot()
    avail_taus = _available_taus(artifacts.events)
    chosen_tau = select_target_tau(avail_taus, target_tau) if avail_taus else target_tau

    modify_rows = [
        r
        for r in artifacts.events
        if r.get("event_kind") == "modify"
        and math.isclose(float(r.get("tau", "0")), chosen_tau, rel_tol=1e-9, abs_tol=1e-12)
    ]
    if not modify_rows:
        modify_rows = [
            r
            for r in artifacts.events
            if math.isclose(float(r.get("tau", "0")), chosen_tau, rel_tol=1e-9, abs_tol=1e-12)
        ]

    present_configs = _ordered_configs({r["config_id"] for r in modify_rows})
    fig, (ax_lat, ax_tok) = plt.subplots(1, 2, figsize=(12.0, 4.8), sharex=True)

    try:
        has_pos_lat = False
        has_pos_tok = False
        for cfg in present_configs:
            rows = [r for r in modify_rows if r["config_id"] == cfg]
            xs = [int(r["file_chars"]) for r in rows if int(r["file_chars"]) > 0]
            lats_us = [
                max(int(r["latency_ns"]) / 1_000.0, 1e-3)
                for r in rows
                if int(r["file_chars"]) > 0
            ]
            toks = [
                max(float(int(r["chars_tokenized_delta"])), 0.5)
                for r in rows
                if int(r["file_chars"]) > 0
            ]
            min_count = 3 if len(xs) >= 30 else 1
            lat_bins = compute_binned_stats(xs, lats_us, n_bins=10, min_bin_count=min_count)
            tok_bins = compute_binned_stats(xs, toks, n_bins=10, min_bin_count=min_count)

            color = CONFIG_COLORS.get(cfg, "#333333")
            label = CONFIG_LABELS.get(cfg, cfg)
            marker = CONFIG_MARKERS.get(cfg, "o")

            if lat_bins:
                has_pos_lat = True
                bx = [b.bin_center for b in lat_bins]
                med = [b.median for b in lat_bins]
                p95 = [b.p95 for b in lat_bins]
                ax_lat.plot(
                    bx, med, marker=marker, color=color, linewidth=1.8, markersize=4.5, label=label
                )
                ax_lat.fill_between(bx, med, p95, color=color, alpha=0.18)

            if tok_bins:
                has_pos_tok = True
                bx = [b.bin_center for b in tok_bins]
                med = [b.median for b in tok_bins]
                p95 = [b.p95 for b in tok_bins]
                ax_tok.plot(
                    bx, med, marker=marker, color=color, linewidth=1.8, markersize=4.5, label=label
                )
                ax_tok.fill_between(bx, med, p95, color=color, alpha=0.18)

        for ax, title, ylabel, use_log_y in (
            (ax_lat, "Edit Latency (median line, p50-p95 band)", "Edit latency (µs)", has_pos_lat),
            (
                ax_tok,
                "Characters Tokenized (deterministic work proxy)",
                "Characters tokenized per edit",
                has_pos_tok,
            ),
        ):
            if has_pos_lat or has_pos_tok:
                ax.set_xscale("log")
            if use_log_y:
                ax.set_yscale("log")
            ax.set_xlabel("Pre-edit file length L (characters)")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(True, which="both", linestyle="--", alpha=0.3)
            if present_configs:
                ax.legend(frameon=True, fontsize=8.5, loc="best")

        repo = artifacts.meta.get("repo", artifacts.results_dir.name)
        commits = artifacts.meta.get("commits_replayed", "?")
        fig.suptitle(
            f"{repo}: Edit Cost vs. File Length L (τ = {chosen_tau:.2f}, {commits} commits)",
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight")
    finally:
        plt.close(fig)

    return out_path


def plot_compaction_vs_commit(artifacts: RunArtifacts, out_path: Path) -> Path:
    """Plot 2: cumulative compaction stall time (ms) vs commit index across ``tau`` values.

    Cost: O(len(artifacts.events) + max_commit).
    """
    plt = _import_pyplot()
    avail_taus = _available_taus(artifacts.events)
    preferred = [
        t
        for t in (0.05, 0.10, 0.20)
        if any(math.isclose(t, a, rel_tol=1e-9, abs_tol=1e-12) for a in avail_taus)
    ]
    taus_to_plot = preferred if preferred else avail_taus

    all_configs = {r["config_id"] for r in artifacts.events}
    configs_to_plot: list[str] = []
    if "baseline-file" in all_configs:
        configs_to_plot.append("baseline-file")
    if "delta-hunk" in all_configs:
        configs_to_plot.append("delta-hunk")
    elif "delta-file" in all_configs:
        configs_to_plot.append("delta-file")
    if not configs_to_plot:
        configs_to_plot = _ordered_configs(all_configs)

    max_commit = max(
        (int(r["commit_index"]) for r in artifacts.events if int(r["commit_index"]) >= 0),
        default=0,
    )

    fig, ax = plt.subplots(figsize=(9.8, 4.8))
    try:
        for cfg in configs_to_plot:
            color = CONFIG_COLORS.get(cfg, "#333333")
            base_label = CONFIG_LABELS.get(cfg, cfg)
            for tau in taus_to_plot:
                xs, ys, n_comp = compute_cumulative_compaction(
                    artifacts.events, cfg, tau, max_commit
                )
                if not xs:
                    continue
                ls = _linestyle_for_tau(tau)
                ax.step(
                    xs,
                    ys,
                    where="post",
                    color=color,
                    linestyle=ls,
                    linewidth=1.8,
                    label=f"{base_label}, τ={tau:.2f} (n={n_comp})",
                )

        ax.set_xlabel("Commit index")
        ax.set_ylabel("Cumulative compaction time (ms)")
        repo = artifacts.meta.get("repo", artifacts.results_dir.name)
        commits = artifacts.meta.get("commits_replayed", max_commit + 1)
        ax.set_title(
            f"{repo}: Cumulative Compaction Time vs. Commit Index ({commits} commits)",
            fontweight="bold",
        )
        ax.set_ylim(bottom=0.0)
        ax.grid(True, linestyle="--", alpha=0.35)
        if configs_to_plot and taus_to_plot:
            ax.legend(frameon=True, fontsize=8.5, loc="upper left")
        fig.tight_layout()
        fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight")
    finally:
        plt.close(fig)

    return out_path


def plot_memory_breakdown(
    artifacts: RunArtifacts,
    out_path: Path,
    *,
    target_tau: float = 0.10,
) -> Path:
    """Plot 3: stacked main-index + peak-buffer MiB per config and separate shared LineStore bar.

    Cost: O(len(artifacts.memory)).
    """
    plt = _import_pyplot()
    avail_taus = _available_taus(artifacts.memory)
    chosen_tau = select_target_tau(avail_taus, target_tau) if avail_taus else target_tau

    rows = [
        r
        for r in artifacts.memory
        if math.isclose(float(r.get("tau", "0")), chosen_tau, rel_tol=1e-9, abs_tol=1e-12)
    ]
    rows_by_cfg = {r["config_id"]: r for r in rows}
    ordered_cfgs = _ordered_configs(rows_by_cfg.keys())

    mib = 1024.0 * 1024.0
    fig, (ax_eng, ax_store) = plt.subplots(
        1,
        2,
        figsize=(10.5, 4.8),
        sharey=True,
        gridspec_kw={"width_ratios": [3.0, 1.25]},
    )

    try:
        if ordered_cfgs:
            x_pos = list(range(len(ordered_cfgs)))
            mains = [int(rows_by_cfg[c]["end_main_bytes"]) / mib for c in ordered_cfgs]
            bufs = [int(rows_by_cfg[c]["peak_buffer_bytes"]) / mib for c in ordered_cfgs]
            colors = [CONFIG_COLORS.get(c, "#333333") for c in ordered_cfgs]
            labels = [CONFIG_LABELS.get(c, c) for c in ordered_cfgs]

            ax_eng.bar(x_pos, mains, width=0.55, color=colors, alpha=0.9, label="Main index")
            ax_eng.bar(
                x_pos,
                bufs,
                width=0.55,
                bottom=mains,
                color=colors,
                alpha=0.4,
                hatch="//",
                edgecolor=colors,
                linewidth=0.8,
                label="Peak buffer",
            )
            for idx, (m_val, b_val) in enumerate(zip(mains, bufs, strict=True)):
                total = m_val + b_val
                ax_eng.text(
                    idx,
                    total + max(total * 0.02, 0.02),
                    f"{total:.2f}\n({m_val:.2f}+{b_val:.2f})",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                )
            ax_eng.set_xticks(x_pos)
            ax_eng.set_xticklabels(labels, rotation=12, ha="right")

            # Shared LineStore bar from the representative first config
            ref = rows_by_cfg[ordered_cfgs[0]]
            store_total = int(ref["end_store_bytes"]) / mib
            store_cache = int(ref["end_store_cache_bytes"]) / mib
            store_chunks = max(0.0, store_total - store_cache)
            ax_store.bar(
                [0],
                [store_chunks],
                width=0.45,
                color=_STORE_CHUNKS_COLOR,
                label="Line chunks",
            )
            ax_store.bar(
                [0],
                [store_cache],
                width=0.45,
                bottom=[store_chunks],
                color=_STORE_CACHE_COLOR,
                label="Text cache",
            )
            ax_store.text(
                0,
                store_total + max(store_total * 0.02, 0.02),
                f"{store_total:.2f}\n({store_chunks:.2f}+{store_cache:.2f})",
                ha="center",
                va="bottom",
                fontsize=8.0,
            )
            ax_store.set_xticks([0])
            ax_store.set_xticklabels(["Shared LineStore"])

            max_y = max(
                [m + b for m, b in zip(mains, bufs, strict=True)] + [store_total]
            )
            ax_eng.set_ylim(0.0, max(max_y * 1.22, 0.1))

        ax_eng.set_ylabel("Memory (MiB)")
        ax_eng.set_title("Index & Peak Buffer Memory")
        ax_eng.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_eng.legend(frameon=True, fontsize=8.5, loc="upper left")

        ax_store.set_title("Shared LineStore")
        ax_store.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax_store.legend(frameon=True, fontsize=8.5, loc="upper right")

        repo = artifacts.meta.get("repo", artifacts.results_dir.name)
        fig.suptitle(
            f"{repo}: Memory Breakdown at End of Replay (τ = {chosen_tau:.2f})",
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight")
    finally:
        plt.close(fig)

    return out_path


def plot_query_latency(
    artifacts: RunArtifacts,
    out_path: Path,
    *,
    target_tau: float = 0.10,
) -> Path:
    """Plot 4: box plot of query latencies (µs, log scale) across engines including Oracle.

    Cost: O(len(artifacts.queries) log len(artifacts.queries)).
    """
    plt = _import_pyplot()
    indexed_taus = _available_taus(
        [r for r in artifacts.queries if r.get("config_id") != "oracle"]
    )
    chosen_tau = select_target_tau(indexed_taus, target_tau) if indexed_taus else target_tau

    grouped: dict[str, list[float]] = {}
    for row in artifacts.queries:
        cfg = row["config_id"]
        if cfg != "oracle":
            row_tau = float(row.get("tau", "0"))
            if not math.isclose(row_tau, chosen_tau, rel_tol=1e-9, abs_tol=1e-12):
                continue
        val_us = max(int(row["latency_ns"]) / 1_000.0, 1e-3)
        grouped.setdefault(cfg, []).append(val_us)

    ordered_cfgs = _ordered_configs(grouped.keys())
    fig, ax = plt.subplots(figsize=(9.5, 4.8))

    try:
        if ordered_cfgs:
            data = [grouped[cfg] for cfg in ordered_cfgs]
            bp = ax.boxplot(
                data,
                patch_artist=True,
                medianprops={"color": "#000000", "linewidth": 1.6},
                whiskerprops={"linewidth": 1.1},
                capprops={"linewidth": 1.1},
                flierprops={"marker": ".", "markersize": 3.0, "alpha": 0.35},
            )
            for patch, cfg in zip(bp["boxes"], ordered_cfgs, strict=True):
                patch.set_facecolor(CONFIG_COLORS.get(cfg, "#888888"))
                patch.set_alpha(0.75)

            tick_labels: list[str] = []
            for cfg in ordered_cfgs:
                vals = grouped[cfg]
                p50 = percentile(vals, 50.0)
                p99 = percentile(vals, 99.0)
                base_name = CONFIG_LABELS.get(cfg, cfg)
                tick_labels.append(f"{base_name}\n(p50={p50:.1f}µs, p99={p99:.1f}µs)")
            ax.set_xticklabels(tick_labels)
            ax.set_yscale("log")

        ax.set_ylabel("Query latency (µs)")
        repo = artifacts.meta.get("repo", artifacts.results_dir.name)
        n_queries = len(grouped[ordered_cfgs[0]]) if ordered_cfgs else 0
        ax.set_title(
            f"{repo}: Query Latency Distribution "
            f"(τ = {chosen_tau:.2f}, {n_queries} queries/engine)",
            fontweight="bold",
        )
        ax.grid(True, axis="y", which="both", linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight")
    finally:
        plt.close(fig)

    return out_path


# --------------------------------------------------------------------------- internal helpers


def _import_pyplot() -> Any:
    """Lazily import ``matplotlib.pyplot`` with headless ``Agg`` backend."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required to generate plots; install with: pip install -e '.[bench]'"
        ) from exc
    return plt


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"required benchmark CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _available_taus(rows: Sequence[Mapping[str, str]]) -> list[float]:
    taus: set[float] = set()
    for row in rows:
        raw = row.get("tau")
        if raw is not None and raw != "":
            taus.add(float(raw))
    return sorted(taus)


def _ordered_configs(present: Collection[str]) -> list[str]:
    known = [cfg for cfg in CONFIG_ORDER if cfg in present]
    extras = sorted(cfg for cfg in present if cfg not in CONFIG_ORDER)
    return known + extras


def _linestyle_for_tau(tau: float) -> str:
    for ref, style in _TAU_LINESTYLES:
        if math.isclose(tau, ref, rel_tol=1e-9, abs_tol=1e-12):
            return style
    return "-"
