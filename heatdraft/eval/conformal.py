"""Per-route split conformal prediction intervals and abstention fallback (Milestone 4)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from heatdraft.routing.router import ACTIVE_ROUTES


@dataclass
class ConformalSummary:
    nominal_coverage: float
    empirical_coverage: float
    mean_half_width_pp: float
    per_route_half_width_pp: dict[str, float]
    per_route_coverage: dict[str, float]


class RouteConformalCalibrator:
    """Split-conformal interval calibrator stratified by dominant physical route."""

    def __init__(self, alpha: float = 0.20, min_route_n: int = 15) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.min_route_n = int(min_route_n)
        self.global_q_: float = 20.0
        self.route_q_: dict[str, float] = {}
        self.class_priors_: dict[str, tuple[float, float]] = {}

    @staticmethod
    def _conformal_quantile(abs_res: np.ndarray, alpha: float) -> float:
        n = len(abs_res)
        if n == 0:
            return 25.0
        level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
        return float(np.quantile(abs_res, level, method="higher"))

    def fit(
        self,
        y_true_pct: np.ndarray,
        y_pred_pct: np.ndarray,
        dominant_route_idx: np.ndarray,
        membrane_classes: np.ndarray | None = None,
    ) -> "RouteConformalCalibrator":
        yt = np.asarray(y_true_pct, dtype=np.float64)
        yp = np.asarray(y_pred_pct, dtype=np.float64)
        ridx = np.asarray(dominant_route_idx, dtype=np.int64)
        abs_res = np.abs(yt - yp)

        self.global_q_ = self._conformal_quantile(abs_res, self.alpha)
        self.route_q_ = {}
        for i, rname in enumerate(ACTIVE_ROUTES):
            m = ridx == i
            if int(m.sum()) >= self.min_route_n:
                self.route_q_[rname] = self._conformal_quantile(abs_res[m], self.alpha)
            else:
                self.route_q_[rname] = self.global_q_

        # Membrane-class empirical intervals for R0 abstain fallback
        self.class_priors_ = {}
        if membrane_classes is not None:
            mc = np.asarray(membrane_classes)
            for cls in np.unique(mc):
                vals = yt[mc == cls]
                if len(vals) >= 5:
                    lo = float(np.percentile(vals, 100.0 * self.alpha / 2.0))
                    hi = float(np.percentile(vals, 100.0 * (1.0 - self.alpha / 2.0)))
                    self.class_priors_[str(cls)] = (lo, hi)
        return self

    def predict_intervals(
        self,
        y_pred_pct: np.ndarray,
        dominant_route_idx: np.ndarray,
        abstain: np.ndarray | None = None,
        membrane_classes: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (lower_pct, upper_pct, half_width_pp)."""
        yp = np.asarray(y_pred_pct, dtype=np.float64)
        ridx = np.asarray(dominant_route_idx, dtype=np.int64)
        hw = np.array([self.route_q_.get(ACTIVE_ROUTES[i], self.global_q_) for i in ridx], dtype=np.float64)
        lo = np.clip(yp - hw, 0.0, 100.0)
        hi = np.clip(yp + hw, 0.0, 100.0)

        if abstain is not None:
            ab = np.asarray(abstain, dtype=bool)
            for idx in np.flatnonzero(ab):
                cls = str(membrane_classes[idx]) if membrane_classes is not None else ""
                p_lo, p_hi = self.class_priors_.get(cls, (0.0, 100.0))
                lo[idx], hi[idx], hw[idx] = p_lo, p_hi, 0.5 * (p_hi - p_lo)
        return lo, hi, hw

    def evaluate(
        self,
        y_true_pct: np.ndarray,
        y_pred_pct: np.ndarray,
        dominant_route_idx: np.ndarray,
    ) -> ConformalSummary:
        yt = np.asarray(y_true_pct, dtype=np.float64)
        ridx = np.asarray(dominant_route_idx, dtype=np.int64)
        lo, hi, hw = self.predict_intervals(y_pred_pct, ridx)
        covered = (yt >= lo) & (yt <= hi)

        per_cov: dict[str, float] = {}
        for i, rname in enumerate(ACTIVE_ROUTES):
            m = ridx == i
            if int(m.sum()) > 0:
                per_cov[rname] = round(float(np.mean(covered[m]) * 100.0), 2)

        return ConformalSummary(
            nominal_coverage=round((1.0 - self.alpha) * 100.0, 1),
            empirical_coverage=round(float(np.mean(covered) * 100.0), 2),
            mean_half_width_pp=round(float(np.mean(hw)), 2),
            per_route_half_width_pp={k: round(v, 2) for k, v in self.route_q_.items()},
            per_route_coverage=per_cov,
        )
