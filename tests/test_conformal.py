"""Unit tests for per-route split conformal intervals and R0 abstention fallback."""

import numpy as np

from heatdraft.eval.conformal import RouteConformalCalibrator, split_conformal_quantile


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


def test_p236_exact_finite_sample_conformal_order_statistic_and_small_n():
    """Verify P-236 & P-286: exact k-th order statistic (no +1 bug!) and q=100 when ceil((n+1)(1-alpha)) > n."""
    res9 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    # n=9, alpha=0.20 -> k = ceil(10 * 0.80) = 8 -> exact 8th order statistic == 8.0 (NOT 9.0!)
    assert split_conformal_quantile(res9, alpha=0.20, fallback=100.0) == 8.0

    # n=3, alpha=0.20 -> k = ceil(4 * 0.80) = 4 > 3 -> guaranteed coverage q == 100.0!
    assert split_conformal_quantile(np.array([1.0, 2.0, 3.0]), alpha=0.20, fallback=100.0) == 100.0
    # n=4, alpha=0.20 -> k = ceil(5 * 0.80) = 4 == n -> exact max == 4.0
    assert split_conformal_quantile(np.array([1.0, 2.0, 3.0, 4.0]), alpha=0.20, fallback=100.0) == 4.0


def test_p241_p242_p246_p248_nan_filtering_index_guards_and_7zone_support():
    """Verify NaN filtering, negative/OOB route index safety, consistent clipped hw, empty eval, and 7-zone names."""
    zones = ("Z1", "Z2", "Z3", "Z4", "Z5", "Z6", "Z7")
    cal = RouteConformalCalibrator(alpha=0.20, min_route_n=5, group_names=zones)
    yt = np.array([10.0, 20.0, 30.0, 40.0, 50.0, float("nan"), 60.0])
    yp = np.array([12.0, 21.0, 29.0, 42.0, 48.0, 50.0, 58.0])
    zidx = np.array([0, 0, 0, 0, 0, 0, 6])
    cal.fit(yt, yp, zidx)
    assert np.isfinite(cal.global_q_) and np.isfinite(cal.route_q_["Z1"])

    # Negative (-1) and out-of-range (99) indices fall back safely to global_q_ (no wrap or IndexError!)
    assert cal.global_q_ == 2.0
    lo, hi, hw = cal.predict_intervals(np.array([98.0, 99.0, 50.0]), np.array([-1, -1, 99]))
    np.testing.assert_allclose(lo, [96.0, 97.0, 48.0])
    np.testing.assert_allclose(hi, [100.0, 100.0, 52.0])
    np.testing.assert_allclose(hw, [2.0, 1.5, 2.0])

    # Empty evaluation returns None cleanly without NaN/warning (P-246)
    empty_sum = cal.evaluate(np.array([]), np.array([]), np.array([], dtype=int))
    assert empty_sum.empirical_coverage is None and empty_sum.mean_half_width_pp is None
