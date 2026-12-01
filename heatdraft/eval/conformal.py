"""Per-route / per-zone split conformal prediction intervals and abstention fallback (Milestone 4)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from heatdraft.routing.router import ACTIVE_ROUTES


def split_conformal_quantile(abs_res: np.ndarray, alpha: float, *, fallback: float) -> float:
    """Return the exact finite-sample residual quantile, or the full-support radius."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    scores = np.asarray(abs_res, dtype=np.float64).ravel()
    scores = scores[np.isfinite(scores)]
    k = math.ceil((len(scores) + 1) * (1.0 - alpha))
    if k > len(scores):
        return fallback
    return float(np.partition(scores, k - 1)[k - 1])


@dataclass
class ConformalSummary:
    nominal_coverage: float
    empirical_coverage: float | None
    mean_half_width_pp: float | None
    per_route_half_width_pp: dict[str, float]
    per_route_coverage: dict[str, float]


class RouteConformalCalibrator:
    """Exact finite-sample split-conformal interval calibrator stratified by route or zone (fixes P-236, P-241..P-248)."""

    def __init__(
        self,
        alpha: float = 0.20,
        min_route_n: int = 15,
        group_names: tuple[str, ...] = ACTIVE_ROUTES,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if int(min_route_n) < 1:
            raise ValueError(f"min_route_n must be >= 1, got {min_route_n}")
        self.alpha = float(alpha)
        self.min_route_n = int(min_route_n)
        self.group_names: tuple[str, ...] = tuple(group_names)
        # Honest conservative unfitted/empty fallback covering [0, 100]% (P-248)
        self.global_q_: float = 100.0
        self.route_q_: dict[str, float] = {}
        self.class_priors_: dict[str, tuple[float, float]] = {}

    def fit(
        self,
        y_true_pct: np.ndarray,
        y_pred_pct: np.ndarray,
        dominant_route_idx: np.ndarray,
        membrane_classes: np.ndarray | None = None,
    ) -> "RouteConformalCalibrator":
        yt = np.asarray(y_true_pct, dtype=np.float64).ravel()
        yp = np.asarray(y_pred_pct, dtype=np.float64).ravel()
        ridx = np.asarray(dominant_route_idx, dtype=np.int64).ravel()
        if not (len(yt) == len(yp) == len(ridx)):
            raise ValueError(f"Length mismatch in conformal fit: {len(yt)}, {len(yp)}, {len(ridx)}")

        # Filter NaN/inf so a single missing row never poisons global_q_ or route_q_ (fixes P-241!)
        valid = np.isfinite(yt) & np.isfinite(yp)
        yt_v, yp_v, ridx_v = yt[valid], yp[valid], ridx[valid]
        abs_res = np.abs(yt_v - yp_v)

        self.global_q_ = split_conformal_quantile(abs_res, self.alpha, fallback=100.0)
        self.route_q_ = {}
        for i, rname in enumerate(self.group_names):
            m = ridx_v == i
            if int(m.sum()) >= self.min_route_n:
                self.route_q_[rname] = split_conformal_quantile(abs_res[m], self.alpha, fallback=100.0)
            else:
                self.route_q_[rname] = self.global_q_

        # Membrane-class finite-sample order-statistic intervals for R0 abstain fallback (fixes P-247)
        self.class_priors_ = {}
        if membrane_classes is not None:
            mc = np.asarray(membrane_classes).ravel()[valid]
            for cls in np.unique(mc):
                vals = np.sort(yt_v[mc == cls])
                n_c = len(vals)
                if n_c >= 5:
                    k_lo = max(0, int(math.floor((n_c + 1) * (self.alpha / 2.0))) - 1)
                    k_hi = min(n_c - 1, int(math.ceil((n_c + 1) * (1.0 - self.alpha / 2.0))) - 1)
                    self.class_priors_[str(cls)] = (float(vals[k_lo]), float(vals[k_hi]))
        return self

    def predict_intervals(
        self,
        y_pred_pct: np.ndarray,
        dominant_route_idx: np.ndarray,
        abstain: np.ndarray | None = None,
        membrane_classes: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (lower_pct, upper_pct, clipped_half_width_pp) (fixes P-242!)."""
        yp = np.asarray(y_pred_pct, dtype=np.float64).ravel()
        ridx = np.asarray(dominant_route_idx, dtype=np.int64).ravel()
        if len(yp) != len(ridx):
            raise ValueError(f"Length mismatch in predict_intervals: {len(yp)} vs {len(ridx)}")

        n_g = len(self.group_names)
        # Guard both negative and >= n_g indices safely (NEVER wrap -1 -> R7 or raise IndexError!, P-242)
        q_raw = np.array(
            [
                self.route_q_.get(self.group_names[int(i)], self.global_q_)
                if 0 <= int(i) < n_g
                else self.global_q_
                for i in ridx
            ],
            dtype=np.float64,
        )
        lo = np.clip(yp - q_raw, 0.0, 100.0)
        hi = np.clip(yp + q_raw, 0.0, 100.0)

        if abstain is not None:
            ab = np.asarray(abstain, dtype=bool).ravel()
            mc = np.asarray(membrane_classes).ravel() if membrane_classes is not None else None
            for idx in np.flatnonzero(ab):
                cls = str(mc[idx]) if mc is not None else ""
                p_lo, p_hi = self.class_priors_.get(cls, (0.0, 100.0))
                lo[idx], hi[idx] = p_lo, p_hi

        # Consistent clipped half-width across BOTH regular and abstained predictions (fixes P-242)
        hw = 0.5 * (hi - lo)
        return lo, hi, hw

    def evaluate(
        self,
        y_true_pct: np.ndarray,
        y_pred_pct: np.ndarray,
        dominant_route_idx: np.ndarray,
        abstain: np.ndarray | None = None,
        membrane_classes: np.ndarray | None = None,
    ) -> ConformalSummary:
        """Evaluate coverage & half-width safely (honors abstain/membrane_classes & empty inputs; fixes P-246)."""
        yt = np.asarray(y_true_pct, dtype=np.float64).ravel()
        yp = np.asarray(y_pred_pct, dtype=np.float64).ravel()
        ridx = np.asarray(dominant_route_idx, dtype=np.int64).ravel()
        ab = np.asarray(abstain, dtype=bool).ravel() if abstain is not None else None
        mc = np.asarray(membrane_classes).ravel() if membrane_classes is not None else None

        valid = np.isfinite(yt) & (np.isfinite(yp) | (ab if ab is not None else False))
        if int(valid.sum()) == 0:
            return ConformalSummary(
                nominal_coverage=round((1.0 - self.alpha) * 100.0, 1),
                empirical_coverage=None,
                mean_half_width_pp=None,
                per_route_half_width_pp={k: round(v, 2) for k, v in self.route_q_.items()},
                per_route_coverage={},
            )

        yt_v = yt[valid]
        yp_v = yp[valid]
        ridx_v = ridx[valid]
        ab_v = ab[valid] if ab is not None else None
        mc_v = mc[valid] if mc is not None else None

        lo, hi, hw = self.predict_intervals(yp_v, ridx_v, abstain=ab_v, membrane_classes=mc_v)
        covered = (yt_v >= lo) & (yt_v <= hi)

        per_cov: dict[str, float] = {}
        for i, rname in enumerate(self.group_names):
            m = ridx_v == i
            if int(m.sum()) > 0:
                per_cov[rname] = round(float(np.mean(covered[m]) * 100.0), 2)

        return ConformalSummary(
            nominal_coverage=round((1.0 - self.alpha) * 100.0, 1),
            empirical_coverage=round(float(np.mean(covered) * 100.0), 2),
            mean_half_width_pp=round(float(np.mean(hw)), 2),
            per_route_half_width_pp={k: round(v, 2) for k, v in self.route_q_.items()},
            per_route_coverage=per_cov,
        )
