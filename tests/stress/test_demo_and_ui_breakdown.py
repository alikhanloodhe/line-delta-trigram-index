"""Stage 6: Demo theme XSS security, logic breakdown, config.toml, and headless AppTest UI."""

from __future__ import annotations

import ast
from html.parser import HTMLParser
from pathlib import Path

import pytest
from demo.logic import (
    DuplicateTrigramWalkthrough,
    apply_edit,
    build_demo_session,
    get_memory_snapshot,
    run_replay_commits,
    run_search,
    undo_last_edit,
)
from demo.theme import (
    ACCENT_ORACLE,
    render_buffer_bar,
    render_code_preview,
    render_kpi_card,
    render_masthead,
    render_parity_banner,
)

from trigram_delta.core.errors import InvalidRangeError
from trigram_delta.replay import GitError


def test_streamlit_config_toml_valid_and_dark() -> None:
    """Verify .streamlit/config.toml specifies obsidian dark theme and telemetry off."""
    cfg_path = Path(".streamlit/config.toml")
    assert cfg_path.is_file()
    raw = cfg_path.read_text(encoding="utf-8")
    assert 'base = "dark"' in raw
    assert 'backgroundColor = "#09090B"' in raw
    assert 'secondaryBackgroundColor = "#111114"' in raw
    assert 'primaryColor = "#38BDF8"' in raw
    assert "gatherUsageStats = false" in raw


def test_theme_xss_escaping_across_all_renderers() -> None:
    """Hostile HTML/XSS strings cannot inject elements or event attributes in any renderer."""

    class _DomAudit(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.tags: list[str] = []
            self.attrs: list[tuple[str, str | None]] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            self.tags.append(tag.lower())
            self.attrs.extend((k.lower(), v) for k, v in attrs)

    vectors = [
        '<script>alert("xss")</script>',
        "\"'><img src=x onerror=alert(1)>",
        "&<>\"'test",
    ]
    for vec in vectors:
        rendered_items = [
            render_masthead(
                repo_label=vec, file_count=1, main_postings=10, tau=0.10, base_sha=vec
            ),
            render_parity_banner(True, 1, detail=vec),
            render_parity_banner(False, 0, detail=vec),
            render_kpi_card(
                title=vec,
                hero=vec,
                accent=vec,
                badge=vec,
                meta_items=[(vec, vec)],
            ),
            render_buffer_bar(label=vec, buffer_entries=5, threshold=10, accent=vec),
            render_code_preview([f"{vec}\n"], highlight_substring=vec),
        ]
        for out in rendered_items:
            parser = _DomAudit()
            parser.feed(out)
            parser.close()
            assert set(parser.tags) <= {"div", "span", "strong"}
            assert all(k in {"class", "style"} for k, _ in parser.attrs)
            assert "<script" not in out.lower()
            assert "<img" not in out.lower()


def test_demo_has_zero_network_imports() -> None:
    """Offline guarantee: demo/ imports zero networking modules."""
    banned = ("urllib", "requests", "httpx", "aiohttp", "socket")
    for py_file in Path("demo").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(banned)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(banned)


def test_demo_logic_hostile_inputs_and_canonical_undo() -> None:
    """Hostile queries, bad edit ranges, canonical-merge Undo, and out-of-order walkthrough."""
    session = build_demo_session(use_sandbox=True, tau=0.10)

    # Hostile queries match Oracle identically
    for q in ("", "a", "\r\n", "zzzz_never_found_9999", "<script>alert(1)</script>"):
        res = run_search(session, q)
        assert res.parity is True

    # Invalid edit ranges raise InvalidRangeError atomically without corrupting any engine
    for bad_s, bad_e in ((-1, 0), (3, 1), (0, 9999)):
        with pytest.raises(InvalidRangeError):
            apply_edit(session, "billing/tax.py", bad_s, bad_e, "broken\n")
    for eng in (session.delta, session.baseline, session.oracle):
        eng.audit()

    # Undo on empty history is a clean no-op
    assert undo_last_edit(session) is None

    # Canonical-merge Undo edge case: edit a file WITHOUT trailing newline at EOF!
    session.baseline.add_file("line1\nno_lf_end")
    fid_new = session.delta.add_file("line1\nno_lf_end")
    session.oracle.add_file("line1\nno_lf_end")
    session.path_to_fid["edge_nolf.py"] = fid_new
    session.fid_to_path[fid_new] = "edge_nolf.py"

    # Insert at [2, 2) triggers canonical_splice left-merge!
    out_ins = apply_edit(session, "edge_nolf.py", 2, 2, "_appended\n")
    assert out_ins.parity is True
    assert session.oracle.file_text(fid_new) == "line1\nno_lf_end_appended\n"

    # Undo MUST restore "line1\nno_lf_end" cleanly without raising InvalidRangeError!
    out_undo = undo_last_edit(session)
    assert out_undo is not None
    assert out_undo.parity is True
    assert session.delta.file_text(fid_new) == "line1\nno_lf_end"
    assert session.baseline.file_text(fid_new) == "line1\nno_lf_end"
    assert session.oracle.file_text(fid_new) == "line1\nno_lf_end"

    # Replay in Sandbox mode returns [] cleanly without crashing
    assert run_replay_commits(session, 50) == []

    # Invalid local repo path raises GitError cleanly
    with pytest.raises(GitError):
        build_demo_session(use_sandbox=False, repo_path=Path("no/such/repo/xyz"))

    # Out-of-order DuplicateTrigramWalkthrough clicks stay in Oracle parity
    wt = DuplicateTrigramWalkthrough(tau=0.10)
    assert wt.step_replace_unique().parity is True
    assert wt.step_undo_replace().parity is True
    assert wt.step_delete_one_return().parity is True
    assert wt.step_delete_one_return().parity is True  # double click
    assert wt.reset().parity is True

    # Memory snapshot clean
    snap = get_memory_snapshot(session)
    assert snap.store_bytes > 0
    assert ACCENT_ORACLE == "#10B981"


def test_streamlit_apptest_full_interaction() -> None:
    """Boot demo/app.py via AppTest and click interactive controls across tabs."""
    st_testing = pytest.importorskip("streamlit.testing.v1")
    demo_app = Path(__file__).resolve().parents[2] / "demo" / "app.py"
    at = st_testing.AppTest.from_file(demo_app, default_timeout=30)
    at.run()
    assert not at.exception

    # Switch to Built-in Sandbox via radio & click Build Indexes (index 0 in sidebar)
    at.sidebar.radio[0].set_value("Built-in Sandbox").run()
    assert not at.exception
    at.sidebar.button[0].click().run()
    assert not at.exception

    # Undo starts disabled before any edit
    undo_btn = next(b for b in at.button if b.label == "Undo Last Edit")
    assert undo_btn.disabled is True

    # Click through query example buttons, edit controls, and walkthrough (fresh handles)
    for label in (
        "Identifier",
        "Multi-line",
        "Short (<3)",
        "Apply Edit",
        "Undo Last Edit",
        "1. Remove 1x return",
        "2. Rename compute_tax → calc_vat",
        "3. Undo Rename",
        "Reset Walkthrough",
    ):
        btn = next(b for b in at.button if b.label == label)
        assert btn.disabled is False
        btn.click().run()
        assert not at.exception
        if label == "Apply Edit":
            assert next(b for b in at.button if b.label == "Undo Last Edit").disabled is False
        elif label == "Undo Last Edit":
            assert next(b for b in at.button if b.label == "Undo Last Edit").disabled is True
