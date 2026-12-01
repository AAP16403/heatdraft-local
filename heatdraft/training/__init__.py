"""Fold-safe physics calibration and end-to-end differentiable closure training."""

from heatdraft.training.zone_trainer import (
    calibrate_zone_conformal,
    compute_5band_weights,
    evaluate_by_zone,
    evaluate_zone_conformal,
    train_zone_specialized_engine,
)

__all__ = [
    "calibrate_zone_conformal",
    "compute_5band_weights",
    "evaluate_by_zone",
    "evaluate_zone_conformal",
    "train_zone_specialized_engine",
]
