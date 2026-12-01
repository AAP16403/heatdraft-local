from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

from heatdraft.training import zone_trainer


@pytest.fixture
def constant_engine(monkeypatch):
    """Keep the real training loop and isolate checkpoint selection from transport."""

    class ConstantClosures(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.prediction = nn.Parameter(torch.tensor(0.5))

        def prior_regularization(self, params=None):
            return self.prediction.new_zeros(())

        def zone_expert_parameters(self, zone):
            return [self.prediction]

    class ConstantEngine(nn.Module):
        def __init__(self, closures, router):
            super().__init__()
            self.closures = closures

        def forward(self, batch):
            target = batch["rejection_frac"]
            return SimpleNamespace(
                rejection_frac=self.closures.prediction.expand_as(target),
                ledger={"zone_id": torch.zeros_like(target, dtype=torch.long)},
            )

    def to_batch(df, device):
        return {
            "rejection_frac": torch.tensor(df["rejection_frac"].to_numpy(), dtype=torch.float32, device=device),
            "is_tier_t3": torch.zeros(len(df), dtype=torch.bool, device=device),
            "identity_valid": torch.ones(len(df), dtype=torch.bool, device=device),
        }

    monkeypatch.setattr(zone_trainer, "ZoneSpecializedClosures", ConstantClosures)
    monkeypatch.setattr(zone_trainer, "SequentialMembraneEngine", ConstantEngine)
    monkeypatch.setattr(zone_trainer, "dataframe_to_batch", to_batch)


def _training_frame():
    df = pd.DataFrame({"reference": np.repeat(np.arange(6), 20), "rejection_frac": 0.8})
    split = GroupShuffleSplit(n_splits=1, test_size=0.16, random_state=42)
    _, val_idx = next(split.split(df, groups=df["reference"].astype(str)))
    return df, val_idx


@pytest.mark.parametrize("validation_target", [0.4, 0.6])
def test_phase_three_compares_initial_and_updated_states_on_same_loss(constant_engine, validation_target):
    df, val_idx = _training_frame()
    df.loc[val_idx, "rejection_frac"] = validation_target

    engine = zone_trainer.train_zone_specialized_engine(
        df, val_early_stop=True, epochs_p1=0, epochs_p2=0, epochs_p3=1,
    )

    prediction = engine.closures.prediction.item()
    if validation_target < 0.5:
        assert prediction == 0.5
    else:
        assert prediction > 0.5


@pytest.mark.parametrize(
    ("gamma", "mse_blend", "keeps_update"),
    [(0.0, 0.30, False), (1.5, 0.0, False), (1.5, 0.30, True)],
)
def test_phase_two_checkpoint_uses_band_weights_and_mse_blend(constant_engine, gamma, mse_blend, keeps_update):
    df, val_idx = _training_frame()
    df.loc[val_idx[:12], "rejection_frac"] = 0.4
    df.loc[val_idx[12:], "rejection_frac"] = 0.95

    engine = zone_trainer.train_zone_specialized_engine(
        df, val_early_stop=True, epochs_p1=0, epochs_p2=1, epochs_p3=0,
        band_balance_gamma=gamma, mse_blend=mse_blend,
    )

    prediction = engine.closures.prediction.item()
    assert (prediction > 0.5) == keeps_update
    if not keeps_update:
        assert prediction == 0.5


def test_zone_conformal_uses_exact_unrounded_residual_rank():
    residuals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.004, 9.0])
    zone = np.zeros(9, dtype=int)
    cal = zone_trainer.calibrate_zone_conformal(residuals, np.zeros(9), zone, min_zone_n=5)
    assert cal["global_half_width_pp"] == 8.004
    assert cal["per_zone_half_width_pp"][zone_trainer.ZONE_NAMES[0]] == 8.004

    result = zone_trainer.evaluate_zone_conformal(np.array([8.004]), np.array([0.0]), np.array([0]), cal)
    assert result["empirical_coverage_pct"] == 100.0


def test_zone_conformal_covers_signed_rejection_when_calibration_is_too_small():
    cal = zone_trainer.calibrate_zone_conformal(
        np.array([10.0, 15.0, 20.0, np.nan]), np.array([8.0, 13.0, 18.0, 0.0]), np.zeros(4, dtype=int),
    )
    result = zone_trainer.evaluate_zone_conformal(np.array([-60.0]), np.array([90.0]), np.array([0]), cal)
    assert result["empirical_coverage_pct"] == 100.0


@pytest.mark.parametrize("group_col", ["membrane_name", "inchikey"])
def test_early_stopping_uses_requested_cv_group(constant_engine, monkeypatch, group_col):
    df, _ = _training_frame()
    df["membrane_name"] = np.tile(["A", "B", "C", "D"], 30)
    prefixes = df["reference"].map(lambda ref: chr(65 + ref) * 14)
    df["inchikey"] = prefixes + np.tile(["-UHFFFAOYSA-N", "-UHFFFAOYSA-M"], 60)
    expected_groups = df["membrane_name"] if group_col == "membrane_name" else prefixes

    class InspectValidationSplit(GroupShuffleSplit):
        def split(self, X, y=None, groups=None):
            np.testing.assert_array_equal(groups, expected_groups.to_numpy())
            for fit, val in super().split(X, y, groups=groups):
                assert set(groups[fit]).isdisjoint(groups[val])
                yield fit, val

    monkeypatch.setattr(zone_trainer, "GroupShuffleSplit", InspectValidationSplit)
    zone_trainer.train_zone_specialized_engine(
        df, val_early_stop=True, val_group_col=group_col, epochs_p1=0, epochs_p2=0, epochs_p3=0,
    )


def test_joint_training_runs_all_configured_epochs(constant_engine, monkeypatch):
    df, _ = _training_frame()
    steps = []
    actual_step = torch.optim.AdamW.step

    def count_step(optimizer, *args, **kwargs):
        steps.append(optimizer.param_groups[0]["lr"])
        return actual_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", count_step)
    zone_trainer.train_zone_specialized_engine(df, staged=False, epochs_p1=1, epochs_p2=2, epochs_p3=3)
    assert len(steps) == 6


def test_phase_one_compares_against_initial_validation_loss_p199(constant_engine):
    df, val_idx = _training_frame()
    # Training rows push prediction upward toward 0.8, while validation target is 0.4 (< init 0.5).
    # Phase 1 early stopping must retain the better initial state 0.5 instead of accepting a worse update.
    df.loc[val_idx, "rejection_frac"] = 0.4
    engine = zone_trainer.train_zone_specialized_engine(
        df, staged=False, val_early_stop=True, epochs_p1=2, epochs_p2=0, epochs_p3=0,
    )
    assert engine.closures.prediction.item() == 0.5


def test_compute_5band_weights_handles_nan_and_empty_p201():
    assert len(zone_trainer.compute_5band_weights(np.array([], dtype=np.float64))) == 0
    y = np.array([0.05, 0.90, 0.92, 0.95, np.nan, np.inf])
    w = zone_trainer.compute_5band_weights(y, gamma=0.55)
    assert np.all(np.isfinite(w))
    assert w[4] == pytest.approx(1.0)
    assert w[5] == pytest.approx(1.0)
    # Rare 0-20% band must weigh strictly more than crowded 80-100% band without NaN polluting bin 0
    assert w[0] > w[1]
    assert np.isclose(np.mean(w[:4]), 1.0, atol=1e-2)


def test_evaluate_zone_conformal_empty_nan_and_oob_guards_p205():
    cal = zone_trainer.calibrate_zone_conformal(
        np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        np.zeros(5),
        np.zeros(5, dtype=int),
        min_zone_n=2,
    )
    empty = zone_trainer.evaluate_zone_conformal(np.array([]), np.array([]), np.array([], dtype=int), cal)
    assert empty["n"] == 0
    assert empty["empirical_coverage_pct"] is None
    assert empty["mean_half_width_pp"] is None

    with pytest.raises(ValueError, match="out-of-range"):
        zone_trainer.evaluate_zone_conformal(np.array([50.0]), np.array([50.0]), np.array([-1]), cal)
    with pytest.raises(ValueError, match="out-of-range"):
        zone_trainer.evaluate_zone_conformal(np.array([50.0]), np.array([50.0]), np.array([99]), cal)
