"""M10: argparse CLI -- run, plots, summarize (DESIGN.md §6 M10)."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from trigram_delta.bench.metrics import format_summary_table
from trigram_delta.bench.runner import (
    ABLATION_ENGINE_CONFIG,
    DEFAULT_ENGINE_CONFIGS,
    BenchmarkError,
    RepoSpec,
    ensure_repo_clone,
    load_benchmark_config,
    resolve_results_dir,
    run_repo_benchmark,
)

__all__ = ["build_parser", "main"]

_DEFAULT_TAUS: tuple[float, ...] = (0.02, 0.05, 0.10, 0.20)
_DEFAULT_COMMITS = 1000
_DEFAULT_SEED = 42


def build_parser() -> argparse.ArgumentParser:
    """Construct the ``trigram_delta.bench`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="tdi-bench",
        description="Line-Delta Trigram Index benchmark harness (DESIGN.md §11).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ------------------------------------------------------------------ run
    run_p = sub.add_parser("run", help="Run Git-replay timing, query, and memory benchmarks.")
    run_p.add_argument(
        "--config",
        type=Path,
        default=Path("benchmarks/repos.json"),
        help="Path to benchmark config JSON (default: benchmarks/repos.json).",
    )
    run_p.add_argument(
        "--repo",
        type=str,
        default=None,
        help="Comma-separated repo name(s) from config, or label when using --repo-path.",
    )
    run_p.add_argument(
        "--repo-path",
        type=Path,
        default=None,
        help="Local repository path (bypasses cloning).",
    )
    run_p.add_argument(
        "--extensions",
        type=str,
        default=None,
        help="Comma-separated extensions when using --repo-path (e.g. .py or .c,.h).",
    )
    run_p.add_argument(
        "--commits",
        type=int,
        default=None,
        help="Override number of first-parent commits to replay.",
    )
    run_p.add_argument(
        "--taus",
        type=str,
        default=None,
        help="Comma-separated tau values (e.g. 0.02,0.05,0.10,0.20).",
    )
    run_p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override PRNG seed for query sampling.",
    )
    run_p.add_argument(
        "--verify",
        action="store_true",
        help="Verify engine file contents against shadow store and run audit().",
    )
    run_p.add_argument(
        "--include-ablation",
        action="store_true",
        help="Include baseline-hunk ablation configuration.",
    )
    run_p.add_argument(
        "--repos-dir",
        type=Path,
        default=Path("benchmarks/repos"),
        help="Directory holding cloned repositories (default: benchmarks/repos).",
    )
    run_p.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("benchmarks/cache"),
        help="Directory holding cached per-commit diffs (default: benchmarks/cache).",
    )
    run_p.add_argument(
        "--out",
        type=Path,
        default=Path("benchmarks/results"),
        help="Output root directory (default: benchmarks/results).",
    )

    # ------------------------------------------------------------------ summarize
    sum_p = sub.add_parser("summarize", help="Print a formatted summary table for a run.")
    sum_p.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Run directory or latest pointer path (e.g. benchmarks/results/latest).",
    )

    # ------------------------------------------------------------------ plots
    plot_p = sub.add_parser("plots", help="Generate the 4 report PNG plots (build step S10).")
    plot_p.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Run directory or latest pointer path (e.g. benchmarks/results/latest).",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m trigram_delta.bench`` and ``tdi-bench``."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "summarize":
            return _cmd_summarize(args)
        if args.command == "plots":
            return _cmd_plots(args)
    except (BenchmarkError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 1  # pragma: no cover


def _parse_taus(raw: str) -> tuple[float, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--taus must not be empty")
    taus = tuple(float(p) for p in parts)
    for t in taus:
        if not 0.0 < t < 1.0:
            raise ValueError(f"tau must satisfy 0 < tau < 1, got {t}")
    return taus


def _parse_extensions(raw: str | None) -> tuple[str, ...]:
    if raw is None:
        return (".py",)
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--extensions must not be empty")
    return tuple(parts)


def _cmd_run(args: argparse.Namespace) -> int:
    configs = list(DEFAULT_ENGINE_CONFIGS)
    if args.include_ablation:
        configs.append(ABLATION_ENGINE_CONFIG)

    if args.repo_path is not None:
        repo_path = Path(args.repo_path)
        repo_name = args.repo if args.repo else repo_path.resolve().name
        extensions = _parse_extensions(args.extensions)

        default_commits = _DEFAULT_COMMITS
        default_taus = _DEFAULT_TAUS
        default_seed = _DEFAULT_SEED
        if args.config is not None and Path(args.config).is_file():
            cfg = load_benchmark_config(Path(args.config))
            default_commits = cfg.commits
            default_taus = cfg.taus
            default_seed = cfg.seed

        commits = args.commits if args.commits is not None else default_commits
        taus = _parse_taus(args.taus) if args.taus is not None else default_taus
        seed = args.seed if args.seed is not None else default_seed

        spec = RepoSpec(name=repo_name, url=str(repo_path), extensions=extensions)
        run_dir = run_repo_benchmark(
            spec,
            repo_path,
            Path(args.cache_dir),
            Path(args.out),
            commits=commits,
            taus=taus,
            seed=seed,
            configs=configs,
            verify=bool(args.verify),
        )
        print(f"Benchmark completed: {run_dir}")
        return 0

    cfg = load_benchmark_config(Path(args.config))
    commits = args.commits if args.commits is not None else cfg.commits
    taus = _parse_taus(args.taus) if args.taus is not None else cfg.taus
    seed = args.seed if args.seed is not None else cfg.seed

    selected_repos = list(cfg.repos)
    if args.repo is not None:
        wanted = {name.strip() for name in args.repo.split(",") if name.strip()}
        selected_repos = [r for r in cfg.repos if r.name in wanted]
        found = {r.name for r in selected_repos}
        missing = sorted(wanted - found)
        if missing:
            known = ", ".join(r.name for r in cfg.repos)
            raise BenchmarkError(
                f"unknown repo name(s) {', '.join(missing)}; configured repos: {known}"
            )

    for spec in selected_repos:
        repo_path = ensure_repo_clone(spec, Path(args.repos_dir))
        run_dir = run_repo_benchmark(
            spec,
            repo_path,
            Path(args.cache_dir),
            Path(args.out),
            commits=commits,
            taus=taus,
            seed=seed,
            configs=configs,
            verify=bool(args.verify),
        )
        print(f"Benchmark completed ({spec.name}): {run_dir}")

    return 0


def _cmd_summarize(args: argparse.Namespace) -> int:
    results_dir = resolve_results_dir(Path(args.results))
    summary_path = results_dir / "summary.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(f"summary.csv not found in {results_dir}")

    with summary_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    meta: dict[str, object] | None = None
    meta_path = results_dir / "meta.json"
    if meta_path.is_file():
        loaded = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            meta = loaded

    print(format_summary_table(rows, meta=meta))
    return 0


def _cmd_plots(args: argparse.Namespace) -> int:
    results_dir = resolve_results_dir(Path(args.results))
    plots_mod = importlib.import_module("trigram_delta.bench.plots")
    gen = getattr(plots_mod, "generate_all_plots", None)
    if not callable(gen):
        print(
            "Plotting is implemented in build step S10 (trigram_delta.bench.plots).",
            file=sys.stderr,
        )
        return 2
    try:
        outputs = gen(results_dir)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for out_path in outputs:
        print(out_path)
    return 0
