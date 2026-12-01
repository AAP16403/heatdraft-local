"""Leakage-free evaluation (Molecule/Membrane/Reference CV, frozen PFAS, conformal intervals)."""

from heatdraft.eval.conformal import ConformalSummary, RouteConformalCalibrator, split_conformal_quantile
from heatdraft.eval.metrics import (
    CV_GROUP_COLUMNS,
    compute_metrics,
    constant_baseline_oof,
    cv_group_labels,
    make_cv_splits,
)

__all__ = [
    "ConformalSummary",
    "RouteConformalCalibrator",
    "split_conformal_quantile",
    "CV_GROUP_COLUMNS",
    "compute_metrics",
    "constant_baseline_oof",
    "cv_group_labels",
    "make_cv_splits",
]
