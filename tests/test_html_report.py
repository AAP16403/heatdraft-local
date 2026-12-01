"""Regression tests for heatdraft/eval/build_html_report.py (P-264..P-283, P-289)."""

from __future__ import annotations

import re

from heatdraft.eval import build_html_report as bhr


def test_svg_bar_chart_legend_wrap_auto_ymax_and_nan_safety_p275():
    groups = [
        (
            "Group A",
            [
                ("Pure Physics (0 ML)", 12.0, "#111"),
                ("Global ML v2.0 Closures", 14.0, "#222"),
                ("Zone-Wise Physics v2.1", 45.0, "#333"),  # exceeds default y_max=30
                ("Black-Box XGBoost Baseline", float("nan"), "#444"),
                ("Unconstrained Residual Hybrid", 22.0, "#555"),
                ("Random Forest Ensemble", 19.0, "#666"),
            ],
        )
    ]
    svg = bhr._svg_bar_chart("Test Chart", groups, y_max=30.0)
    # Must never emit invalid SVG y="nan" or height="nan"
    assert "nan" not in svg.lower()
    # Auto-expanded y_max must exceed 45.0 (grid top >= 50)
    assert ">50<" in svg or ">55<" in svg
    # Long multi-item legend must wrap cleanly to a 2nd row (y="56") instead of overflowing width=880
    assert 'y="56"' in svg


def test_check_interior_monotonicity_catches_real_reversals_p265():
    # Endpoint-only check would falsely pass [53.76, 50.53, 56.61]; interior check must catch 3.23 pp dip!
    ok, rev = bhr._check_interior_monotonicity([53.76, 50.53, 56.61], increasing=True)
    assert ok is False
    assert abs(rev - 3.23) < 0.01

    ok2, rev2 = bhr._check_interior_monotonicity([10.0, 20.0, 45.0, 80.0], increasing=True)
    assert ok2 is True and rev2 == 0.0

    ok3, rev3 = bhr._check_interior_monotonicity([90.0, 80.0, 82.0, 50.0], increasing=False)
    assert ok3 is False and abs(rev3 - 2.0) < 0.01


def test_ml_closures_and_equations_spec_integrity_p264_p267_p283():
    ids = [c["id"] for c in bhr.ML_CLOSURES_SPEC]
    assert ids == ["#1A", "#1B", "#2", "#3", "#4", "#5A", "#5B", "#5C", "#6"]
    # Closure #1A must document membrane-only invariance (zero ΔP)
    c1a = bhr.ML_CLOSURES_SPEC[0]
    assert "zero" in c1a["invariance"].lower() and "log(ΔP)" not in c1a["inputs"]
    # EQ-6D must reference SequentialMembraneEngine, never non-existent HeatDraftEngine
    eq_html = bhr._build_equation_table_html()
    assert "HeatDraftEngine" not in eq_html
    assert "SequentialMembraneEngine" in eq_html
    # Raw '&' inside MathJax \begin{cases} must be HTML-escaped as &amp; (P-283)
    assert "2640 &amp; T" in eq_html


def test_build_all_reports_empty_and_live_runs_p274_p277_p278(tmp_path, monkeypatch):
    # Case A: Empty runs/ -> 6 reports, portal cards 1..5, zero dead M6/M6c links
    dir_empty = tmp_path / "empty_out"
    monkeypatch.setattr(bhr, "REPORTS_DIR", dir_empty)
    monkeypatch.setattr(bhr, "OUT_HTML", dir_empty / "HeatDraft_v2_Technical_Report.html")
    monkeypatch.setattr(bhr, "RUNS", tmp_path / "nonexistent_runs")

    written_empty = bhr.build_all_reports()
    assert len(written_empty) == 6
    idx_empty = (dir_empty / "index.html").read_text(encoding="utf-8")
    assert "M6_Zone_Wise_Q1_Benchmark_Report.html" not in idx_empty
    assert "Removal_Band_20pct_Diagnostic_Report.html" not in idx_empty
    assert re.findall(r"<h3>(\d+)\.", idx_empty) == ["1", "2", "3", "4", "5"]

    # Case B: Real repo runs/ (if present) -> clean sequential portal numbering, zero backticks, zero NaN SVGs
    dir_live = tmp_path / "live_out"
    monkeypatch.setattr(bhr, "REPORTS_DIR", dir_live)
    monkeypatch.setattr(bhr, "OUT_HTML", dir_live / "HeatDraft_v2_Technical_Report.html")
    monkeypatch.setattr(bhr, "RUNS", bhr.ROOT / "runs")

    written_live = bhr.build_all_reports()
    idx_live = (dir_live / "index.html").read_text(encoding="utf-8")
    nums = re.findall(r"<h3>(\d+)\.", idx_live)
    assert nums == [str(i) for i in range(1, len(nums) + 1)]
    for p in written_live:
        txt = p.read_text(encoding="utf-8")
        assert "`Z2_NF_NEUT`" not in txt
        assert "`Z4_COUNTERION`" not in txt
        assert "`Z6_PFAS`" not in txt
        assert 'y="nan"' not in txt.lower()
