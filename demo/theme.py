"""Obsidian Monochrome High-Contrast Design System for the Streamlit demo (M11)."""

from __future__ import annotations

import html
from collections.abc import Sequence
from typing import Any

# Visual Tokens (Obsidian Monochrome + High-Contrast Semantic Accents)
BG_CANVAS = "#09090B"
BG_SURFACE = "#111114"
BG_SUBTLE = "#18181B"
BORDER_HAIRLINE = "#27272A"
TEXT_PRIMARY = "#FAFAFA"
TEXT_MUTED = "#A1A1AA"

ACCENT_DELTA = "#38BDF8"  # Electric Cyan
ACCENT_BASELINE = "#FF5A36"  # Signal Vermilion
ACCENT_ORACLE = "#10B981"  # Crisp Emerald
ACCENT_WARN = "#FBBF24"  # Pure Amber
ACCENT_NEUTRAL = "#71717A"  # Slate

GLOBAL_CSS = """
<style>
  /* Fonts with offline-safe system fallbacks */
  :root {
    --font-sans: "Inter", "SF Pro Display", -apple-system, BlinkMacSystemFont, "Segoe UI",
      Roboto, system-ui, sans-serif;
    --font-mono: "JetBrains Mono", "Cascadia Code", "Fira Code", ui-monospace, SFMono-Regular,
      Menlo, Consolas, monospace;
  }

  /* Strip Streamlit chrome while preserving sidebar collapse button */
  #MainMenu, footer, [data-testid="stDecoration"] {
    display: none !important;
  }
  header[data-testid="stHeader"] {
    background: transparent !important;
  }

  .stApp {
    background-color: #09090B;
    color: #FAFAFA;
    font-family: var(--font-sans);
  }

  .block-container {
    padding-top: 1.25rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1280px !important;
  }

  /* Sidebar styling */
  section[data-testid="stSidebar"] {
    background-color: #0D0D10 !important;
    border-right: 1px solid #27272A !important;
  }
  section[data-testid="stSidebar"] label,
  section[data-testid="stSidebar"] .stMarkdown p {
    color: #A1A1AA;
    font-size: 0.80rem;
  }

  /* Primary buttons */
  .stButton > button {
    background-color: #18181B !important;
    color: #FAFAFA !important;
    border: 1px solid #27272A !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.02em !important;
    transition: border-color 120ms ease, background-color 120ms ease !important;
  }
  .stButton > button:hover {
    border-color: #38BDF8 !important;
    background-color: #1F1F25 !important;
  }
  .stButton > button[kind="primary"] {
    background-color: rgba(56, 189, 248, 0.14) !important;
    border-color: #38BDF8 !important;
    color: #FAFAFA !important;
  }

  /* Custom Tab Bar */
  .stTabs [data-baseweb="tab-list"] {
    gap: 1.25rem;
    border-bottom: 1px solid #27272A;
    padding-bottom: 0;
  }
  .stTabs [data-baseweb="tab"] {
    background-color: transparent !important;
    color: #A1A1AA !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.03em !important;
    padding: 0.55rem 0.25rem !important;
    border-bottom: 2px solid transparent !important;
  }
  .stTabs [aria-selected="true"] {
    color: #FAFAFA !important;
    border-bottom: 2px solid #38BDF8 !important;
  }
  .stTabs [data-baseweb="tab-highlight"],
  .stTabs [data-baseweb="tab-border"] {
    display: none !important;
  }

  /* Inputs & textareas */
  .stTextInput input, .stTextArea textarea, .stNumberInput input,
  .stSelectbox [data-baseweb="select"] > div {
    background-color: #111114 !important;
    color: #FAFAFA !important;
    border: 1px solid #27272A !important;
    border-radius: 6px !important;
    font-family: var(--font-mono) !important;
    font-size: 0.84rem !important;
  }

  /* Masthead */
  .obs-masthead {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    padding: 0.9rem 1.15rem;
    margin-bottom: 1rem;
    background: #111114;
    border: 1px solid #27272A;
    border-radius: 8px;
  }
  .obs-title-row {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    flex-wrap: wrap;
  }
  .obs-title {
    font-size: 1.05rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: #FAFAFA;
    text-transform: uppercase;
  }
  .obs-badge {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.2rem 0.55rem;
    border-radius: 4px;
    border: 1px solid rgba(56, 189, 248, 0.45);
    background: rgba(56, 189, 248, 0.12);
    color: #38BDF8;
    letter-spacing: 0.04em;
  }
  .obs-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
  }
  .obs-pill {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    padding: 0.2rem 0.5rem;
    border-radius: 4px;
    border: 1px solid #27272A;
    background: #18181B;
    color: #A1A1AA;
    font-variant-numeric: tabular-nums;
  }
  .obs-pill strong {
    color: #FAFAFA;
    font-weight: 600;
  }
  .obs-pill-ok {
    border-color: rgba(16, 185, 129, 0.4);
    background: rgba(16, 185, 129, 0.12);
    color: #10B981;
  }

  /* Parity banner */
  .obs-banner {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.65rem 1rem;
    border-radius: 6px;
    margin: 0.5rem 0 0.9rem 0;
    font-family: var(--font-mono);
    font-size: 0.80rem;
    font-weight: 600;
    letter-spacing: 0.04em;
  }
  .obs-banner-ok {
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.45);
    color: #10B981;
  }
  .obs-banner-err {
    background: rgba(255, 90, 54, 0.14);
    border: 1px solid rgba(255, 90, 54, 0.55);
    color: #FF5A36;
  }

  /* Telemetry KPI cards */
  .obs-card {
    background: #111114;
    border: 1px solid #27272A;
    border-radius: 6px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.75rem;
  }
  .obs-micro {
    font-size: 0.70rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #A1A1AA;
    margin-bottom: 0.35rem;
  }
  .obs-hero {
    font-family: var(--font-mono);
    font-size: 1.55rem;
    font-weight: 700;
    color: #FAFAFA;
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
  }
  .obs-sub {
    margin-top: 0.45rem;
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    align-items: center;
    font-family: var(--font-mono);
    font-size: 0.74rem;
    color: #A1A1AA;
  }
  .obs-tag {
    display: inline-block;
    padding: 0.15rem 0.45rem;
    border-radius: 4px;
    font-family: var(--font-mono);
    font-size: 0.70rem;
    font-weight: 600;
    letter-spacing: 0.03em;
  }

  /* Buffer pressure bars */
  .obs-bar-wrap {
    background: #111114;
    border: 1px solid #27272A;
    border-radius: 6px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.65rem;
  }
  .obs-bar-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 0.4rem;
    font-family: var(--font-mono);
    font-size: 0.76rem;
    color: #FAFAFA;
    font-variant-numeric: tabular-nums;
  }
  .obs-bar-track {
    width: 100%;
    height: 7px;
    background: #18181B;
    border: 1px solid #27272A;
    border-radius: 3px;
    overflow: hidden;
  }
  .obs-bar-fill {
    height: 100%;
    border-radius: 2px;
    transition: width 160ms ease;
  }

  /* Minimal code box */
  .obs-code {
    background: #111114;
    border: 1px solid #27272A;
    border-radius: 6px;
    padding: 0.65rem 0.85rem;
    font-family: var(--font-mono);
    font-size: 0.78rem;
    line-height: 1.48;
    overflow-x: auto;
    color: #FAFAFA;
  }
  .obs-code-line {
    display: flex;
    gap: 0.8rem;
    white-space: pre;
  }
  .obs-code-line-hl {
    background: rgba(56, 189, 248, 0.12);
    border-left: 2px solid #38BDF8;
    padding-left: 0.4rem;
    margin-left: -0.4rem;
  }
  .obs-lineno {
    color: #71717A;
    user-select: none;
    min-width: 2.2rem;
    text-align: right;
  }
</style>
"""


def render_masthead(
    *,
    repo_label: str,
    file_count: int,
    main_postings: int,
    tau: float,
    base_sha: str,
) -> str:
    """Return escaped HTML for the top obsidian masthead banner."""
    repo_esc = html.escape(repo_label)
    sha_short = html.escape(base_sha[:10]) if base_sha else "sandbox"
    return (
        '<div class="obs-masthead">'
        '  <div class="obs-title-row">'
        '    <span class="obs-title">Line-Delta Trigram Index</span>'
        '    <span class="obs-badge">O(k + u/&tau;) AMORTIZED</span>'
        "  </div>"
        '  <div class="obs-pills">'
        f'    <span class="obs-pill">SRC <strong>{repo_esc}</strong></span>'
        f'    <span class="obs-pill">BASE <strong>{sha_short}</strong></span>'
        f'    <span class="obs-pill">FILES <strong>{file_count:,}</strong></span>'
        f'    <span class="obs-pill">N <strong>{main_postings:,}</strong></span>'
        f'    <span class="obs-pill">&tau; <strong>{tau:.2f}</strong></span>'
        '    <span class="obs-pill obs-pill-ok">OFFLINE READY</span>'
        "  </div>"
        "</div>"
    )


def render_parity_banner(parity: bool, match_count: int, detail: str = "") -> str:
    """Return escaped HTML for the Oracle/Baseline/Delta agreement banner."""
    detail_esc = html.escape(detail)
    suffix = f" &middot; {detail_esc}" if detail_esc else ""
    if parity:
        return (
            '<div class="obs-banner obs-banner-ok">'
            f"<span>EXACT PARITY VERIFIED &mdash; {match_count:,} MATCHES"
            f"{suffix}</span>"
            "<span>DELTA == BASELINE == ORACLE</span>"
            "</div>"
        )
    return (
        '<div class="obs-banner obs-banner-err">'
        f"<span>PARITY MISMATCH DETECTED{suffix}</span>"
        "<span>CHECK ENGINE AUDIT</span>"
        "</div>"
    )


def render_kpi_card(
    *,
    title: str,
    hero: str,
    accent: str,
    badge: str = "",
    meta_items: Sequence[tuple[str, str]] = (),
) -> str:
    """Return escaped HTML for an obsidian KPI card with a 3px colored left border."""
    title_esc = html.escape(title)
    hero_esc = html.escape(hero)
    accent_esc = html.escape(accent)
    badge_html = ""
    if badge:
        badge_esc = html.escape(badge)
        badge_html = (
            f'<span class="obs-tag" style="background:{accent_esc}22;'
            f'border:1px solid {accent_esc}66;color:{accent_esc};">'
            f"{badge_esc}</span>"
        )
    meta_html = "".join(
        f"<span>{html.escape(k)}: <strong style='color:#FAFAFA;'>{html.escape(v)}</strong></span>"
        for k, v in meta_items
    )
    return (
        f'<div class="obs-card" style="border-left:3px solid {accent_esc};">'
        f'  <div class="obs-micro">{title_esc}</div>'
        f'  <div class="obs-hero">{hero_esc}</div>'
        f'  <div class="obs-sub">{badge_html}{meta_html}</div>'
        "</div>"
    )


def render_buffer_bar(
    *,
    label: str,
    buffer_entries: int,
    threshold: int,
    accent: str,
) -> str:
    """Return escaped HTML for a slim buffer-pressure progress bar ``|B| / threshold``."""
    safe_thresh = max(1, threshold)
    pct = min(100.0, (buffer_entries / safe_thresh) * 100.0)
    fill_color = html.escape(ACCENT_WARN if pct >= 85.0 else accent)
    return (
        '<div class="obs-bar-wrap">'
        '  <div class="obs-bar-head">'
        f"    <span>{html.escape(label)}</span>"
        f"    <span>|B| = {buffer_entries:,} / {safe_thresh:,} ({pct:.1f}%)</span>"
        "  </div>"
        '  <div class="obs-bar-track">'
        f'    <div class="obs-bar-fill" style="width:{pct:.2f}%;background:{fill_color};"></div>'
        "  </div>"
        "</div>"
    )


def render_code_preview(
    lines: Sequence[str],
    *,
    start_lineno: int = 1,
    highlight_range: tuple[int, int] | None = None,
    highlight_substring: str = "",
) -> str:
    """Return escaped HTML for a numbered monospace code block with optional highlights."""
    rendered: list[str] = []
    for offset, raw_line in enumerate(lines):
        lineno = start_lineno + offset
        text = raw_line.rstrip("\n")
        in_range = (
            highlight_range is not None
            and highlight_range[0] <= (lineno - 1) < highlight_range[1]
        )
        has_sub = bool(highlight_substring) and (highlight_substring in raw_line)
        cls = "obs-code-line obs-code-line-hl" if (in_range or has_sub) else "obs-code-line"
        rendered.append(
            f'<div class="{cls}">'
            f'<span class="obs-lineno">{lineno}</span>'
            f"<span>{html.escape(text)}</span>"
            "</div>"
        )
    if not rendered:
        rendered.append(
            '<div class="obs-code-line"><span class="obs-lineno">-</span>'
            "<span>(empty)</span></div>"
        )
    return f'<div class="obs-code">{"".join(rendered)}</div>'


def apply_obsidian_axes_style(fig: Any, axes: Sequence[Any]) -> None:
    """Apply the Obsidian Monochrome theme to a Matplotlib figure and its axes."""
    fig.patch.set_facecolor(BG_CANVAS)
    for ax in axes:
        ax.set_facecolor(BG_SURFACE)
        ax.tick_params(colors=TEXT_PRIMARY, which="both")
        ax.xaxis.label.set_color(TEXT_MUTED)
        ax.yaxis.label.set_color(TEXT_MUTED)
        ax.title.set_color(TEXT_PRIMARY)
        for spine in ax.spines.values():
            spine.set_color(BORDER_HAIRLINE)
        ax.grid(True, which="both", color=BORDER_HAIRLINE, linestyle="--", alpha=0.6)
