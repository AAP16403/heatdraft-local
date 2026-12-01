"""Comprehensive unit tests for heatdraft/eval/metrics.py (fixes P-237..P-245, P-249, P-285)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from heatdraft.eval.metrics import compute_metrics, constant_baseline_oof, make_cv_splits


def test_compute_metrics_guards_shapes_empty_constant_r2_and_negative_bands():
    """Verify P-237 (2D/1D shape guard & empty safe), P-238 (neg rej & None JSON), P-239 (constant R^2), P-244 (bootstrap)."""
    # 2D vs 1D shape mismatch raises ValueError (no silent (N,N) broadcast!)
    with pytest.raises(ValueError):
        compute_metrics(np.ones((5, 1)), np.ones((5,)))

    # Empty / all-NaN returns clean JSON-serializable None metrics with zero warnings
    empty = compute_metrics(np.array([float("nan")]), np.array([50.0]))
    assert empty["n"] == 0 and empty["mae"] is None and empty["r2"] is None
    json.dumps(empty, allow_nan=False)

    # P-239: Constant non-dyadic array (0.3 -> float64 variance ~ 1e-32 > 0!) MUST return r2=None, NOT -1e27!
    const = compute_metrics(np.full(20, 30.3), np.full(20, 35.0))
    assert const["r2"] is None

    # P-238: Negative rejection (-20%) included in "0-20%" band, empty bands have None (strict RFC-8259 JSON!)
    m_neg = compute_metrics(np.array([-20.0, 10.0, 95.0]), np.array([-10.0, 12.0, 90.0]))
    assert m_neg["bands"]["0-20%"]["n"] == 2
    assert m_neg["bands"]["20-50%"]["n"] == 0 and m_neg["bands"]["20-50%"]["mae"] is None
    json.dumps(m_neg, allow_nan=False)

    # P-244: Single-cluster group returns [None, None] CI (no fake 0-width CI!), mixed None/str groups don't crash
    m_1grp = compute_metrics(np.linspace(10, 90, 15), np.linspace(12, 88, 15), groups=np.array(["A"] * 15))
    assert m_1grp["mae_ci95"] == [None, None]
    grps = np.array(["A"] * 8 + [None] * 7, dtype=object)
    m_null_grp = compute_metrics(np.linspace(10, 90, 15), np.linspace(12, 88, 15), groups=grps, n_bootstrap=50)
    assert m_null_grp["mae_ci95"][0] is not None


def test_make_cv_splits_ik14_grouping_and_constant_baseline_validation():
    """Verify P-240, P-243 (stat validation, NaN train filtering, empty splits), P-245 (IK14 & nunique checks)."""
    df = pd.DataFrame({
        "inchikey": [
            "AAAAAAAAAAAAAA-UHFFFAOYSA-N",
            "AAAAAAAAAAAAAA-UHFFFAOYSA-M",  # same 14-char IK -> MUST stay in same fold!
            "BBBBBBBBBBBBBB-UHFFFAOYSA-N",
            "CCCCCCCCCCCCCC-UHFFFAOYSA-N",
        ],
        "reference": ["Ref1", "Ref1", "Ref2", "Ref3"],
        "membrane_name": ["NF270", "NF270", "NF90", "NF90"],
        "rejection_frac": [0.80, float("nan"), 0.40, 0.60],
    })
    splits = make_cv_splits(df, "molecule", n_splits=3)
    # Row 0 and Row 1 share 14-char IK -> must NEVER be split across train and val!
    for tr, va, _ in splits:
        assert (0 in va) == (1 in va)

    # Typo in stat raises ValueError (no silent fallback to mean!)
    with pytest.raises(ValueError):
        constant_baseline_oof(df, splits, stat="medain")

    # NaN in training fold filtered cleanly (no NaN predictions!)
    yt, yp, grp = constant_baseline_oof(df, splits, stat="median")
    assert len(yt) == len(yp) == len(grp) == 4
    assert np.isfinite(yp).all()

    # Empty splits returns empty 3-tuple safely
    e1, e2, e3 = constant_baseline_oof(df, [], stat="median")
    assert len(e1) == len(e2) == len(e3) == 0
