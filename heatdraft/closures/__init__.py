"""Bounded PyTorch ML empirical closures (the ONLY learnable constitutive layer)."""

from heatdraft.closures.empirical import ClosureOutputs, LiteratureClosures
from heatdraft.closures.ml_closures import BoundedMLClosures
from heatdraft.closures.zone_closures import ZoneSpecializedClosures

_LAZY_CAL_EXPORTS = {
    "MonotoneBandRemovalCalibrator",
    "ZonePermeanceCalibrator",
    "compute_20pct_band_diagnostics",
    "fit_monotone_band_calibrator",
    "fit_zone_calibrator",
}

_LAZY_COUPLED_EXPORTS = {
    "CoupledAutogradTreeEngine",
    "ParameterOverrideClosures",
    "fit_predict_coupled_tree_ensemble",
}


def __getattr__(name: str):
    if name in _LAZY_CAL_EXPORTS:
        from heatdraft.closures import zone_calibrator
        return getattr(zone_calibrator, name)
    if name in _LAZY_COUPLED_EXPORTS:
        from heatdraft.closures import coupled_tree_closures
        return getattr(coupled_tree_closures, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ClosureOutputs",
    "LiteratureClosures",
    "BoundedMLClosures",
    "ZoneSpecializedClosures",
    "ZonePermeanceCalibrator",
    "MonotoneBandRemovalCalibrator",
    "compute_20pct_band_diagnostics",
    "fit_zone_calibrator",
    "fit_monotone_band_calibrator",
    "CoupledAutogradTreeEngine",
    "ParameterOverrideClosures",
    "fit_predict_coupled_tree_ensemble",
]
