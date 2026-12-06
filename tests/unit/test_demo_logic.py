"""Unit and smoke tests for the M11 demo backend, theme escaping, and Streamlit AppTest."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from demo.logic import (
    DuplicateTrigramWalkthrough,
    apply_edit,
    build_demo_session,
    get_memory_snapshot,
    parse_extensions_csv,
    run_replay_commits,
    run_search,
    undo_last_edit,
)
from demo.theme import (
    ACCENT_BASELINE,
    ACCENT_DELTA,
    render_buffer_bar,
    render_code_preview,
    render_kpi_card,
    render_masthead,
    render_parity_banner,
)


def test_parse_extensions_csv() -> None:
    assert parse_extensions_csv("") == (".py",)
    assert parse_extensions_csv(" .c , .h ") == (".c", ".h")


def test_sandbox_session_search_edit_undo_and_memory() -> None:
    session = build_demo_session(use_sandbox=True, tau=0.10)
    assert len(session.path_to_fid) == 4
    assert session.main_postings > 0

    # Identifier, multi-line, and short (<3) queries all agree with Oracle
    for pat in ("compute_tax", ":\n    return", "if", "nonexistent_token"):
        res = run_search(session, pat)
        assert res.parity is True
        assert res.delta.match_count == res.baseline.match_count == res.oracle.match_count

    # Apply a 1-line edit to the multi-function billing/tax.py file
    outcome = apply_edit(
        session,
        "billing/tax.py",
        2,
        3,
        "TAX_RATE_STANDARD = 0.25\n",
    )
    assert outcome.parity is True
    assert outcome.delta.chars_tokenized < outcome.baseline.chars_tokenized
    assert run_search(session, "0.25").parity is True

    # Undo reverses the edit and triggers cross-edit revert cancellation
    undone = undo_last_edit(session)
    assert undone is not None
    assert undone.parity is True
    assert undone.delta.cancelled_revert > 0
    assert undo_last_edit(session) is None

    # Memory snapshot uses protocol-safe inspection cleanly
    mem = get_memory_snapshot(session)
    assert mem.delta_main_bytes > mem.baseline_main_bytes > 0
    assert mem.store_bytes > 0


def test_duplicate_trigram_walkthrough_steps() -> None:
    wt = DuplicateTrigramWalkthrough(tau=0.10)
    s0 = wt.snapshot(0, 0, 0, 0, 0, 0)
    assert s0.parity is True
    assert s0.return_matches is True
    assert s0.compute_tax_matches is True
    assert s0.calc_vat_matches is False

    # Step 1: Delete 1 of 5 'return' statements; 'return' still matches
    s1 = wt.step_delete_one_return()
    assert s1.parity is True
    assert s1.return_matches is True
    assert s1.delta_chars_tokenized < s1.baseline_chars_tokenized

    # Step 2: Rename unique compute_tax -> calc_vat; immediate toggle
    s2 = wt.step_replace_unique()
    assert s2.parity is True
    assert s2.compute_tax_matches is False
    assert s2.calc_vat_matches is True

    # Step 3: Undo rename -> cancelled_revert > 0 and |B| shrinks back
    s3 = wt.step_undo_replace()
    assert s3.parity is True
    assert s3.compute_tax_matches is True
    assert s3.calc_vat_matches is False
    assert s3.delta_cancelled_revert > 0


@pytest.mark.git
def test_demo_session_local_git_repo_and_replay(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git executable not found")

    repo = tmp_path / "demo_repo"
    repo.mkdir()
    for args in (
        ("init",),
        ("config", "user.name", "Demo"),
        ("config", "user.email", "demo@example.com"),
    ):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    (repo / "mod.py").write_bytes(b"def f():\n    return 0\n" * 10)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-m", "base"], check=True, capture_output=True
    )

    for step in range(1, 5):
        (repo / "mod.py").write_bytes(
            f"def f():\n    return {step}\n".encode() + b"def f():\n    return 0\n" * 9
        )
        subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
        subprocess.run(
            ["git", "-C", str(repo), "commit", "-m", f"step {step}"],
            check=True,
            capture_output=True,
        )

    session = build_demo_session(use_sandbox=False, repo_path=repo, base_offset=4, tau=0.10)
    assert len(session.remaining_commits) == 4

    points = run_replay_commits(session, 4)
    assert len(points) == 4
    assert points[-1].delta_cum_tok < points[-1].baseline_cum_tok


def test_theme_html_escapes_untrusted_inputs() -> None:
    xss = "<script>alert(1)</script>"
    masthead = render_masthead(
        repo_label=xss, file_count=1, main_postings=10, tau=0.10, base_sha=xss
    )
    banner = render_parity_banner(True, 1, detail=xss)
    card = render_kpi_card(
        title=xss,
        hero=xss,
        accent=ACCENT_DELTA,
        badge=xss,
        meta_items=[(xss, xss)],
    )
    bar = render_buffer_bar(label=xss, buffer_entries=5, threshold=10, accent=ACCENT_BASELINE)
    code = render_code_preview([f"{xss}\n"], highlight_substring=xss)

    for rendered in (masthead, banner, card, bar, code):
        assert "<script>" not in rendered
        assert "&lt;script&gt;" in rendered


def test_streamlit_app_smoke() -> None:
    st_testing = pytest.importorskip("streamlit.testing.v1")
    demo_app = Path(__file__).resolve().parents[2] / "demo" / "app.py"
    at = st_testing.AppTest.from_file(demo_app, default_timeout=20)
    at.run()
    assert not at.exception
