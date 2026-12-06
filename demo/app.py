"""M11: Obsidian Monochrome 5-Tab Streamlit Demo (Baseline vs Line-Delta vs Oracle)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib  # noqa: E402
import streamlit as st  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from demo.logic import (  # noqa: E402
    DemoSession,
    DuplicateTrigramWalkthrough,
    EditOutcome,
    apply_edit,
    build_demo_session,
    discover_local_repos,
    get_memory_snapshot,
    parse_extensions_csv,
    run_replay_commits,
    run_search,
    undo_last_edit,
)
from demo.theme import (  # noqa: E402
    ACCENT_BASELINE,
    ACCENT_DELTA,
    ACCENT_NEUTRAL,
    ACCENT_ORACLE,
    ACCENT_WARN,
    GLOBAL_CSS,
    apply_obsidian_axes_style,
    render_buffer_bar,
    render_code_preview,
    render_kpi_card,
    render_masthead,
    render_parity_banner,
)
from trigram_delta.core.errors import TrigramIndexError  # noqa: E402
from trigram_delta.core.text import normalize, split_lines_lf  # noqa: E402


def _init_state() -> None:
    if "demo_session" not in st.session_state:
        repos = discover_local_repos()
        default_repo = next((r for r in repos if r.name == "flask"), repos[0] if repos else None)
        st.session_state.demo_session = build_demo_session(
            use_sandbox=(default_repo is None),
            repo_path=default_repo,
            extensions=(".py",),
            base_offset=200,
            tau=0.10,
        )
    if "walkthrough" not in st.session_state:
        st.session_state.walkthrough = DuplicateTrigramWalkthrough(tau=0.10)
        st.session_state.wt_snap = st.session_state.walkthrough.reset()
    if "last_edit_outcome" not in st.session_state:
        st.session_state.last_edit_outcome = None
    if "search_query" not in st.session_state:
        st.session_state.search_query = "return"


def _render_sidebar() -> None:
    repos = discover_local_repos()
    default_path = str(next((r for r in repos if r.name == "flask"), repos[0])) if repos else ""

    with st.sidebar:
        st.markdown(
            '<div class="obs-micro" style="margin-top:0.2rem;">INDEX WORKSPACE</div>',
            unsafe_allow_html=True,
        )
        source_mode = st.radio(
            "Corpus source",
            options=["Local Git Repo", "Built-in Sandbox"],
            index=0 if default_path else 1,
        )
        use_sandbox = source_mode == "Built-in Sandbox"

        repo_input = st.text_input(
            "Local repository path",
            value=default_path,
            disabled=use_sandbox,
        )
        default_ext = ".c,.h" if Path(repo_input).name == "redis" else ".py"
        ext_input = st.text_input(
            "Extensions (comma-separated)",
            value=default_ext,
            disabled=use_sandbox,
        )
        base_offset = int(
            st.number_input(
                "Commit window (base = HEAD~N)",
                min_value=10,
                max_value=1000,
                value=200,
                step=50,
                disabled=use_sandbox,
            )
        )
        tau = float(
            st.slider(
                "Compaction ratio (τ)",
                min_value=0.02,
                max_value=0.25,
                value=0.10,
                step=0.01,
            )
        )

        if st.button("Build Indexes", type="primary", use_container_width=True):
            try:
                repo_path = None if use_sandbox else Path(repo_input)
                exts = parse_extensions_csv(ext_input)
                st.session_state.demo_session = build_demo_session(
                    use_sandbox=use_sandbox,
                    repo_path=repo_path,
                    extensions=exts,
                    base_offset=base_offset,
                    tau=tau,
                )
                st.session_state.last_edit_outcome = None
            except Exception as exc:
                st.error(f"Failed to build indexes: {exc}")

        session: DemoSession = st.session_state.demo_session
        st.markdown(
            render_kpi_card(
                title="Active Corpus",
                hero=f"{len(session.path_to_fid):,} files",
                accent=ACCENT_DELTA,
                badge=session.source_label,
                meta_items=[
                    ("N", f"{session.main_postings:,}"),
                    ("commits queued", f"{len(session.remaining_commits):,}"),
                ],
            ),
            unsafe_allow_html=True,
        )


def _render_search_tab(session: DemoSession) -> None:
    c1, c2, c3, c4 = st.columns([4.5, 1.1, 1.1, 1.1])
    with c2:
        if st.button("Identifier", use_container_width=True):
            st.session_state.search_query = (
                "compute_tax" if session.base_sha == "sandbox" else "Blueprint"
            )
    with c3:
        if st.button("Multi-line", use_container_width=True):
            st.session_state.search_query = ":\n    return"
    with c4:
        if st.button("Short (<3)", use_container_width=True):
            st.session_state.search_query = "if"
    with c1:
        query = st.text_input(
            "Literal substring query (supports \\n escape for multi-line)",
            value=st.session_state.search_query,
            label_visibility="collapsed",
        )
    st.session_state.search_query = query
    effective_query = query.replace("\\n", "\n")

    res = run_search(session, effective_query)
    st.markdown(
        render_parity_banner(res.parity, len(res.matched_paths)),
        unsafe_allow_html=True,
    )

    col_d, col_b, col_o = st.columns(3)
    oracle_us = max(res.oracle.latency_ns / 1_000.0, 0.001)
    delta_us = max(res.delta.latency_ns / 1_000.0, 0.001)
    base_us = max(res.baseline.latency_ns / 1_000.0, 0.001)

    with col_d:
        speedup_d = oracle_us / delta_us
        st.markdown(
            render_kpi_card(
                title="Line-Delta Index",
                hero=f"{delta_us:.1f} µs",
                accent=ACCENT_DELTA,
                badge=f"{speedup_d:.1f}x vs Oracle" if not res.delta.short_scan else "SHORT SCAN",
                meta_items=[
                    ("Matches", f"{res.delta.match_count:,}"),
                    ("Verified", f"{res.delta.candidates_verified:,}"),
                ],
            ),
            unsafe_allow_html=True,
        )
    with col_b:
        speedup_b = oracle_us / base_us
        st.markdown(
            render_kpi_card(
                title="Baseline (Dirty Buffer)",
                hero=f"{base_us:.1f} µs",
                accent=ACCENT_BASELINE,
                badge=(
                    f"{speedup_b:.1f}x vs Oracle"
                    if not res.baseline.short_scan
                    else "SHORT SCAN"
                ),
                meta_items=[
                    ("Matches", f"{res.baseline.match_count:,}"),
                    ("Verified", f"{res.baseline.candidates_verified:,}"),
                ],
            ),
            unsafe_allow_html=True,
        )
    with col_o:
        st.markdown(
            render_kpi_card(
                title="Brute-Force Oracle",
                hero=f"{oracle_us:.1f} µs",
                accent=ACCENT_ORACLE,
                badge="GROUND TRUTH",
                meta_items=[
                    ("Matches", f"{res.oracle.match_count:,}"),
                    ("Files scanned", f"{len(session.path_to_fid):,}"),
                ],
            ),
            unsafe_allow_html=True,
        )

    if res.matched_paths:
        selected = st.selectbox("Matched file preview", options=res.matched_paths[:50])
        fid = session.path_to_fid[selected]
        lines = split_lines_lf(session.oracle.file_text(fid))
        norm_q = normalize(effective_query)
        st.markdown(
            render_code_preview(lines[:40], highlight_substring=norm_q),
            unsafe_allow_html=True,
        )


def _render_edit_tab(session: DemoSession) -> None:
    paths = sorted(session.path_to_fid)
    if not paths:
        st.info("No tracked files in index.")
        return

    left, right = st.columns([1.15, 1.0])
    with left:
        chosen = st.selectbox("Target file", options=paths, key="edit_target_path")
        fid = session.path_to_fid[chosen]
        text = session.delta.file_text(fid)
        lines = split_lines_lf(text)
        n_lines = len(lines)

        c_s, c_e = st.columns(2)
        with c_s:
            start = int(
                st.number_input("Start line (0-based)", min_value=0, max_value=n_lines, value=0)
            )
        with c_e:
            default_end = min(n_lines, start + 1)
            end = int(
                st.number_input(
                    "End line (exclusive)", min_value=start, max_value=n_lines, value=default_end
                )
            )

        st.markdown(
            f'<div class="obs-micro">Selected Slice ({n_lines} total lines · {len(text):,} chars)'
            "</div>",
            unsafe_allow_html=True,
        )
        preview_lo = max(0, start - 2)
        preview_hi = min(n_lines, end + 2)
        st.markdown(
            render_code_preview(
                lines[preview_lo:preview_hi],
                start_lineno=preview_lo + 1,
                highlight_range=(start, end),
            ),
            unsafe_allow_html=True,
        )

        initial_slice = "".join(lines[start:end])
        replacement = st.text_area("Replacement text", value=initial_slice, height=110)

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Apply Edit", type="primary", use_container_width=True):
                try:
                    st.session_state.last_edit_outcome = apply_edit(
                        session, chosen, start, end, replacement
                    )
                    st.rerun()
                except TrigramIndexError as exc:
                    st.error(f"Edit rejected: {exc}")
        with b2:
            if st.button(
                "Undo Last Edit",
                use_container_width=True,
                disabled=not session.edit_history,
            ):
                try:
                    st.session_state.last_edit_outcome = undo_last_edit(session)
                    st.rerun()
                except TrigramIndexError as exc:
                    st.error(f"Undo rejected: {exc}")

    with right:
        outcome: EditOutcome | None = st.session_state.last_edit_outcome
        if outcome is not None:
            st.markdown(
                render_parity_banner(
                    outcome.parity,
                    1,
                    f"{outcome.path} · L={outcome.pre_chars:,} chars",
                ),
                unsafe_allow_html=True,
            )
            red = (
                100.0
                * (1.0 - outcome.delta.chars_tokenized / max(1, outcome.baseline.chars_tokenized))
            )
            c_d, c_b = st.columns(2)
            with c_d:
                st.markdown(
                    render_kpi_card(
                        title="Line-Delta Work",
                        hero=f"{outcome.delta.chars_tokenized:,} chars",
                        accent=ACCENT_DELTA,
                        badge=f"{red:.1f}% LESS TOKENIZED" if red >= 0 else "WINDOWED",
                        meta_items=[
                            ("buf writes", f"{outcome.delta.buffer_writes:,}"),
                            ("cancelled_local", f"{outcome.delta.cancelled_local:,}"),
                            ("cancelled_revert", f"{outcome.delta.cancelled_revert:,}"),
                            ("latency", f"{outcome.delta.latency_ns / 1_000:.1f} µs"),
                        ],
                    ),
                    unsafe_allow_html=True,
                )
            with c_b:
                st.markdown(
                    render_kpi_card(
                        title="Baseline Work",
                        hero=f"{outcome.baseline.chars_tokenized:,} chars",
                        accent=ACCENT_BASELINE,
                        badge="FULL FILE O(L)",
                        meta_items=[
                            ("buf writes", f"{outcome.baseline.buffer_writes:,}"),
                            ("compactions", f"{outcome.baseline.compactions_triggered}"),
                            ("latency", f"{outcome.baseline.latency_ns / 1_000:.1f} µs"),
                        ],
                    ),
                    unsafe_allow_html=True,
                )

        d_thresh = session.delta.config.compaction_threshold(session.delta.main_entries)
        b_thresh = session.baseline.config.compaction_threshold(session.baseline.main_entries)
        st.markdown(
            render_buffer_bar(
                label="Line-Delta Buffer Pressure",
                buffer_entries=session.delta.buffer_entries,
                threshold=d_thresh,
                accent=ACCENT_DELTA,
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            render_buffer_bar(
                label="Baseline Buffer Pressure",
                buffer_entries=session.baseline.buffer_entries,
                threshold=b_thresh,
                accent=ACCENT_BASELINE,
            ),
            unsafe_allow_html=True,
        )


def _render_walkthrough_tab() -> None:
    wt: DuplicateTrigramWalkthrough = st.session_state.walkthrough
    snap = st.session_state.wt_snap

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button("1. Remove 1x return", type="primary", use_container_width=True):
            snap = wt.step_delete_one_return()
    with c2:
        if st.button("2. Rename compute_tax → calc_vat", use_container_width=True):
            snap = wt.step_replace_unique()
    with c3:
        if st.button("3. Undo Rename", use_container_width=True):
            snap = wt.step_undo_replace()
    with c4:
        if st.button("Reset Walkthrough", use_container_width=True):
            snap = wt.reset()
    st.session_state.wt_snap = snap

    st.markdown(
        render_parity_banner(snap.parity, 1 if snap.return_matches else 0, snap.step_title),
        unsafe_allow_html=True,
    )

    col_code, col_stats = st.columns([1.2, 1.0])
    with col_code:
        st.markdown(
            render_code_preview(split_lines_lf(snap.text)),
            unsafe_allow_html=True,
        )
    with col_stats:
        k1, k2, k3 = st.columns(3)
        with k1:
            st.markdown(
                render_kpi_card(
                    title="query('return')",
                    hero="MATCH" if snap.return_matches else "NONE",
                    accent=ACCENT_ORACLE if snap.return_matches else ACCENT_BASELINE,
                ),
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                render_kpi_card(
                    title="query('compute_tax')",
                    hero="MATCH" if snap.compute_tax_matches else "NONE",
                    accent=ACCENT_ORACLE if snap.compute_tax_matches else ACCENT_NEUTRAL,
                ),
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                render_kpi_card(
                    title="query('calc_vat')",
                    hero="MATCH" if snap.calc_vat_matches else "NONE",
                    accent=ACCENT_ORACLE if snap.calc_vat_matches else ACCENT_NEUTRAL,
                ),
                unsafe_allow_html=True,
            )

        st.markdown(
            render_kpi_card(
                title="Line-Delta vs Baseline (Last Step)",
                hero=f"|B| = {snap.delta_buffer_entries} entries",
                accent=ACCENT_DELTA,
                badge=f"cancelled_local={snap.delta_cancelled_local} · "
                f"cancelled_revert={snap.delta_cancelled_revert}",
                meta_items=[
                    ("Delta tok", f"{snap.delta_chars_tokenized}"),
                    ("Baseline tok", f"{snap.baseline_chars_tokenized}"),
                    ("Delta writes", f"{snap.delta_buffer_writes}"),
                    ("Baseline writes", f"{snap.baseline_buffer_writes}"),
                ],
            ),
            unsafe_allow_html=True,
        )


def _render_replay_tab(session: DemoSession) -> None:
    total_avail = len(session.remaining_commits)
    if session.repo_path is None or not session.remaining_commits:
        st.info("Switch to a Local Git Repo in the sidebar to replay real commit history.")
        return

    c_sl, c_btn = st.columns([3.5, 1.2])
    with c_sl:
        n_commits = st.slider(
            "Commits to replay (Baseline: file mode · Line-Delta: hunk mode)",
            min_value=1,
            max_value=max(1, min(200, total_avail)),
            value=min(50, total_avail),
        )
    with c_btn:
        st.markdown('<div style="height:1.45rem;"></div>', unsafe_allow_html=True)
        if st.button("Run Replay", type="primary", use_container_width=True):
            run_replay_commits(session, n_commits)

    log = session.replay_events_log
    if not log:
        st.caption(f"{total_avail} commits queued from {session.source_label}.")
        return

    last = log[-1]
    b_comps = sum(1 for p in log if p.baseline_compacted)
    d_comps = sum(1 for p in log if p.delta_compacted)
    tok_red = 100.0 * (1.0 - last.delta_cum_tok / max(1, last.baseline_cum_tok))

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            render_kpi_card(
                title="Events Replayed",
                hero=f"{len(log):,}",
                accent=ACCENT_ORACLE,
                meta_items=[("Commits", f"{session.replay_commits_done}")],
            ),
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            render_kpi_card(
                title="Delta Tokenized",
                hero=f"{last.delta_cum_tok:,}",
                accent=ACCENT_DELTA,
                badge=f"{tok_red:.1f}% LESS",
            ),
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            render_kpi_card(
                title="Baseline Tokenized",
                hero=f"{last.baseline_cum_tok:,}",
                accent=ACCENT_BASELINE,
                badge="FULL FILE",
            ),
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            render_kpi_card(
                title="Compactions",
                hero=f"{d_comps} vs {b_comps}",
                accent=ACCENT_WARN,
                badge="DELTA vs BASELINE",
            ),
            unsafe_allow_html=True,
        )

    xs = [p.event_idx for p in log]
    b_us = [max(p.baseline_ns / 1_000.0, 0.5) for p in log]
    d_us = [max(p.delta_ns / 1_000.0, 0.5) for p in log]

    fig, (ax_lat, ax_tok) = plt.subplots(1, 2, figsize=(11.5, 4.0))
    try:
        ax_lat.plot(
            xs,
            b_us,
            color=ACCENT_BASELINE,
            linewidth=1.2,
            alpha=0.85,
            label="Baseline (file)",
        )
        ax_lat.plot(
            xs,
            d_us,
            color=ACCENT_DELTA,
            linewidth=1.2,
            alpha=0.95,
            label="Line-Delta (hunk)",
        )

        b_cx = [p.event_idx for p in log if p.baseline_compacted]
        b_cy = [max(p.baseline_ns / 1_000.0, 0.5) for p in log if p.baseline_compacted]
        d_cx = [p.event_idx for p in log if p.delta_compacted]
        d_cy = [max(p.delta_ns / 1_000.0, 0.5) for p in log if p.delta_compacted]
        if b_cx:
            ax_lat.scatter(
                b_cx,
                b_cy,
                marker="D",
                s=22,
                color=ACCENT_WARN,
                zorder=5,
                label="Baseline compact",
            )
        if d_cx:
            ax_lat.scatter(
                d_cx,
                d_cy,
                marker="o",
                s=26,
                color=ACCENT_ORACLE,
                zorder=6,
                label="Delta compact",
            )
        ax_lat.set_yscale("log")
        ax_lat.set_title("Per-Event Latency (µs, log scale)")
        ax_lat.set_xlabel("File event index")
        ax_lat.set_ylabel("Latency (µs)")
        ax_lat.legend(facecolor="#18181B", edgecolor="#27272A", labelcolor="#FAFAFA", fontsize=8)

        ax_tok.plot(
            xs,
            [p.baseline_cum_tok / 1_000 for p in log],
            color=ACCENT_BASELINE,
            linewidth=1.8,
            label="Baseline (file)",
        )
        ax_tok.plot(
            xs,
            [p.delta_cum_tok / 1_000 for p in log],
            color=ACCENT_DELTA,
            linewidth=1.8,
            label="Line-Delta (hunk)",
        )
        ax_tok.set_title("Cumulative Characters Tokenized (thousands)")
        ax_tok.set_xlabel("File event index")
        ax_tok.set_ylabel("Cumulative chars (thousands)")
        ax_tok.legend(facecolor="#18181B", edgecolor="#27272A", labelcolor="#FAFAFA", fontsize=8)

        apply_obsidian_axes_style(fig, [ax_lat, ax_tok])
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
    finally:
        plt.close(fig)


def _render_memory_tab(session: DemoSession) -> None:
    snap = get_memory_snapshot(session)
    mib = 1024.0 * 1024.0

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            render_kpi_card(
                title="Line-Delta Main + Peak Buf",
                hero=f"{(snap.delta_main_bytes + snap.delta_peak_buf_bytes) / mib:.2f} MiB",
                accent=ACCENT_DELTA,
                meta_items=[
                    ("Main", f"{snap.delta_main_bytes / mib:.2f} MiB"),
                    ("Peak Buf", f"{snap.delta_peak_buf_bytes / mib:.2f} MiB"),
                ],
            ),
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            render_kpi_card(
                title="Baseline Main + Peak Buf",
                hero=f"{(snap.baseline_main_bytes + snap.baseline_peak_buf_bytes) / mib:.2f} MiB",
                accent=ACCENT_BASELINE,
                meta_items=[
                    ("Main", f"{snap.baseline_main_bytes / mib:.2f} MiB"),
                    ("Peak Buf", f"{snap.baseline_peak_buf_bytes / mib:.2f} MiB"),
                ],
            ),
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            render_kpi_card(
                title="Shared LineStore",
                hero=f"{snap.store_bytes / mib:.2f} MiB",
                accent=ACCENT_NEUTRAL,
                meta_items=[
                    ("Chunks", f"{snap.store_chunks_bytes / mib:.2f} MiB"),
                    ("Text Cache", f"{snap.store_cache_bytes / mib:.2f} MiB"),
                ],
            ),
            unsafe_allow_html=True,
        )

    fig, (ax_eng, ax_store) = plt.subplots(
        1,
        2,
        figsize=(9.5, 4.0),
        sharey=True,
        gridspec_kw={"width_ratios": [2.4, 1.1]},
    )
    try:
        b_main = snap.baseline_main_bytes / mib
        b_buf = snap.baseline_peak_buf_bytes / mib
        d_main = snap.delta_main_bytes / mib
        d_buf = snap.delta_peak_buf_bytes / mib

        ax_eng.bar(
            [0, 1],
            [b_main, d_main],
            width=0.5,
            color=[ACCENT_BASELINE, ACCENT_DELTA],
            alpha=0.9,
            label="Main index",
        )
        ax_eng.bar(
            [0, 1],
            [b_buf, d_buf],
            width=0.5,
            bottom=[b_main, d_main],
            color=[ACCENT_BASELINE, ACCENT_DELTA],
            alpha=0.38,
            hatch="//",
            label="Peak buffer",
        )
        ax_eng.set_xticks([0, 1])
        ax_eng.set_xticklabels(["Baseline", "Line-Delta"])
        ax_eng.set_ylabel("Memory (MiB)")
        ax_eng.set_title("Engine Index + Peak Buffer")
        ax_eng.legend(facecolor="#18181B", edgecolor="#27272A", labelcolor="#FAFAFA", fontsize=8)

        s_chunks = snap.store_chunks_bytes / mib
        s_cache = snap.store_cache_bytes / mib
        ax_store.bar([0], [s_chunks], width=0.42, color=ACCENT_NEUTRAL, label="Line chunks")
        ax_store.bar(
            [0],
            [s_cache],
            width=0.42,
            bottom=[s_chunks],
            color=ACCENT_DELTA,
            alpha=0.45,
            label="Text cache",
        )
        ax_store.set_xticks([0])
        ax_store.set_xticklabels(["Shared LineStore"])
        ax_store.set_title("Shared Storage")
        ax_store.legend(facecolor="#18181B", edgecolor="#27272A", labelcolor="#FAFAFA", fontsize=8)

        apply_obsidian_axes_style(fig, [ax_eng, ax_store])
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
    finally:
        plt.close(fig)


def main() -> None:
    """Streamlit entrypoint for the offline M11 demo."""
    st.set_page_config(
        page_title="Line-Delta Trigram Index",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
    _init_state()
    _render_sidebar()

    session: DemoSession = st.session_state.demo_session
    st.markdown(
        render_masthead(
            repo_label=session.source_label,
            file_count=len(session.path_to_fid),
            main_postings=session.main_postings,
            tau=session.tau,
            base_sha=session.base_sha,
        ),
        unsafe_allow_html=True,
    )

    t_search, t_edit, t_dup, t_replay, t_mem = st.tabs(
        ["Search", "Edit", "Duplicate Trigram", "Replay", "Memory"]
    )
    with t_search:
        _render_search_tab(session)
    with t_edit:
        _render_edit_tab(session)
    with t_dup:
        _render_walkthrough_tab()
    with t_replay:
        _render_replay_tab(session)
    with t_mem:
        _render_memory_tab(session)


if __name__ == "__main__":
    main()
