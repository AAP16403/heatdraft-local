"""Unit tests for per-route split conformal intervals and R0 abstention fallback."""

import numpy as np

from heatdraft.eval.conformal import RouteConformalCalibrator


def test_route_conformal_calibrator_achieves_nominal_coverage():
    rng = np.random.default_rng(123)
    n = 600
    ridx = rng.integers(0, 3, size=n)
    y_true = rng.uniform(20.0, 95.0, size=n)
    # Different noise scales per route
    noise_sd = np.where(ridx == 0, 4.0, np.where(ridx == 1, 10.0, 18.0))
    y_pred = np.clip(y_true + rng.normal(0.0, noise_sd), 0.0, 100.0)

    cal = RouteConformalCalibrator(alpha=0.20, min_route_n=20).fit(
        y_true[:300], y_pred[:300], ridx[:300]
    )
    summary = cal.evaluate(y_true[300:], y_pred[300:], ridx[300:])
    # Nominal 80% coverage should land squarely near 75-86%
    assert 74.0 <= summary.empirical_coverage <= 88.0
    # Noisier route R3 should automatically receive a wider conformal half-width than tight R1!
    assert summary.per_route_half_width_pp["R3"] > summary.per_route_half_width_pp["R1"]


def test_abstain_returns_class_prior_interval():
    cal = RouteConformalCalibrator(alpha=0.20).fit(
        y_true_pct=np.array([85.0, 90.0, 92.0, 95.0, 98.0, 99.0]),
        y_pred_pct=np.array([86.0, 89.0, 93.0, 94.0, 97.0, 98.0]),
        dominant_route_idx=np.zeros(6, dtype=int),
        membrane_classes=np.array(["RO"] * 6),
    )
    lo, hi, hw = cal.predict_intervals(
        y_pred_pct=np.array([50.0]),
        dominant_route_idx=np.array([0]),
        abstain=np.array([True]),
        membrane_classes=np.array(["RO"]),
    )
    assert lo[0] >= 85.0 and hi[0] <= 99.0
    assert hw[0] > 0.0
