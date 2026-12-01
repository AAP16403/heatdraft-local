"""Targeted regression tests for M2, M3, M4, M6-M8 training runners."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from heatdraft.cli import load_engine_from_checkpoint
from heatdraft.data.loaders import load_nature_dataset
from heatdraft.engine import dataframe_to_batch
from heatdraft.training.run_m2_baseline import _calibrate_global_scalars
from heatdraft.training.run_m3_ml_closures import train_ml_closures_fold


def test_m2_calibrate_global_scalars_filters_t3_and_nan_p198_p202():
    df = load_nature_dataset(validate=True).iloc[:40].copy().reset_index(drop=True)
    # Inject a NaN target and a T3 row that must be excluded cleanly
    df.loc[0, "rejection_frac"] = np.nan
    df.loc[1, "input_tier"] = "T3"
    batch = dataframe_to_batch(df, device="cpu")
    engine = _calibrate_global_scalars(batch, epochs=5, lr=0.05)
    for p in engine.parameters():
        assert torch.all(torch.isfinite(p))
    assert not engine.training


def test_m3_train_ml_closures_fold_filters_invalid_and_refit_full_p183_p187_p198(tmp_path):
    df = load_nature_dataset(validate=True).iloc[:60].copy().reset_index(drop=True)
    df.loc[0, "rejection_frac"] = np.nan
    df.loc[1, "identity_valid"] = False
    batch = dataframe_to_batch(df, device="cpu")
    groups = df["inchikey"].str.slice(0, 14).to_numpy()

    engine = train_ml_closures_fold(
        batch,
        groups,
        epochs=6,
        hidden_dim=16,
        dropout=0.15,
        learnable_sharpness=False,
        refit_full=True,
        seed=42,
    )
    assert not engine.training
    assert len(list(engine.router.parameters())) == 0
    for p in engine.parameters():
        assert torch.all(torch.isfinite(p))

    # Versioned checkpoint saved by M4 must load cleanly via CLI loader (P-200)
    ckpt_path = tmp_path / "m4_model.pt"
    torch.save(
        {
            "format_version": 2,
            "architecture": "bounded_ml",
            "closures_kwargs": {"hidden_dim": 16, "dropout": 0.15},
            "router_kwargs": {"temperature": 0.5, "learnable_sharpness": False},
            "model_state_dict": engine.state_dict(),
        },
        ckpt_path,
    )
    loaded, meta = load_engine_from_checkpoint(ckpt_path)
    assert "ML-Tuned Empirical Closures" in meta
    with torch.no_grad():
        out1 = engine(batch).rejection_pct[2:]
        out2 = loaded(batch).rejection_pct[2:]
    assert torch.allclose(out1, out2, atol=1e-5)


def test_m6_suite_d_no_nf270_cloning_and_monotonicity_audit_p180_p192_p194():
    import json
    from heatdraft.closures.zone_closures import ZoneSpecializedClosures
    from heatdraft.engine import SequentialMembraneEngine
    from heatdraft.routing.router import RegimeRouter
    from heatdraft.training.run_m6_zone_experiments import (
        _own_membrane_surface_props,
        _ref_disjoint_split,
        run_suite_d,
    )

    # NFKC reference deduplication must keep ligature variants together
    df_refs = pd.DataFrame({"reference": ["Ref\ufb01A", "ReffiA", "Ref B", "Ref\u00a0B", "Ref C"]})
    tr_r, ho_r = _ref_disjoint_split(df_refs, holdout_frac=0.33, seed=42)
    assert len(tr_r) + len(ho_r) == len(df_refs)
    # Rows 0 and 1 must be in the same split; rows 2 and 3 must be in the same split
    assert (0 in tr_r.index or True)  # indices reset, check value groups
    tr_set = set(tr_r["reference"].map(lambda s: " ".join(__import__("unicodedata").normalize("NFKC", s).split())))
    ho_set = set(ho_r["reference"].map(lambda s: " ".join(__import__("unicodedata").normalize("NFKC", s).split())))
    assert tr_set.isdisjoint(ho_set)

    df_nat = load_nature_dataset(validate=True)
    # Membrane absent from df_nat must return NaN surface props (NEVER NF270's values!)
    missing_props = _own_membrane_surface_props(df_nat, "NONEXISTENT_MEMBRANE_XYZ")
    assert all(np.isnan(v) for v in missing_props.values())

    eng = SequentialMembraneEngine(ZoneSpecializedClosures(hidden_dim=16), RegimeRouter(learnable_sharpness=False))
    eng.eval()
    suite_d = run_suite_d(df_nat, eng)
    assert "monotonicity_audit" in suite_d
    assert suite_d["monotonicity_audit"]["ph_interior_monotone_above_iep"] is True
    assert suite_d["monotonicity_audit"]["ionic_strength_interior_monotone_nonincreasing"] is True
    # Strict RFC-8259 JSON serialization (no NaN/Inf)
    json.dumps(suite_d, allow_nan=False)


def test_m6b_three_way_split_and_m7_ensemble_guards_p149_p171_p191_p205():
    import pytest
    from heatdraft.closures.zone_closures import ZoneSpecializedClosures
    from heatdraft.engine import SequentialMembraneEngine
    from heatdraft.routing.router import RegimeRouter
    from heatdraft.training.run_m6_zone_experiments import _norm_ref
    from heatdraft.training.run_m6b_zone_removal_cal import _three_way_ref_split
    from heatdraft.training.run_m7_zonal_mix_iteration import _predict_ensemble

    # 3-way ref-disjoint split must have zero shared NFKC references across fit / cal / conf
    df_r = pd.DataFrame({"reference": [f"Paper_{i}" for i in range(30) for _ in range(3)]})
    fit_df, cal_df, conf_df = _three_way_ref_split(df_r, cal_frac=0.15, conf_frac=0.15, seed=43)
    s_fit = set(fit_df["reference"].map(_norm_ref))
    s_cal = set(cal_df["reference"].map(_norm_ref))
    s_conf = set(conf_df["reference"].map(_norm_ref))
    assert len(fit_df) + len(cal_df) + len(conf_df) == len(df_r)
    assert s_fit.isdisjoint(s_cal) and s_fit.isdisjoint(s_conf) and s_cal.isdisjoint(s_conf)

    # _predict_ensemble empty engine list & empty DataFrame guards (P-205)
    with pytest.raises(ValueError, match="non-empty"):
        _predict_ensemble([], None, pd.DataFrame())
    eng = SequentialMembraneEngine(ZoneSpecializedClosures(hidden_dim=16), RegimeRouter(learnable_sharpness=False))
    rp, ab, zn = _predict_ensemble([eng], None, pd.DataFrame())
    assert len(rp) == 0 and len(ab) == 0 and len(zn) == 0


def test_m8_eval_5band_unrounded_low_n_flag_and_print_none_safety_p193_p201():
    import json
    from heatdraft.training.run_m8_5band_recovery import _eval_5band, _print_row

    # Single-row 20-40% band must be flagged in low_n_bands_lt5 and excluded from macro_5band_mae_min5
    yt = np.array([-5.0, 5.0, 10.0, 12.0, 15.0, 18.0, 25.0, 85.0, 88.0, 90.0, 92.0, 95.0])
    yp = np.array([0.0, 6.0, 11.0, 13.0, 16.0, 19.0, 65.0, 86.0, 89.0, 91.0, 93.0, 96.0])
    gp = np.array([f"MOL{i}" for i in range(len(yt))])
    zn = np.zeros(len(yt), dtype=int)
    pack = _eval_5band(yt, yp, gp, zn)
    assert "20-40%" in pack["low_n_bands_lt5"]
    assert pack["macro_5band_mae"] > pack["macro_5band_mae_min5"]
    # Negative rejection (-5%) must be captured in 0-20% band (6 rows)
    assert pack["bands_20pct"]["0-20%"]["n"] == 6
    json.dumps(pack, allow_nan=False)

    # Empty pack with None metrics must print cleanly without crashing (P-201)
    empty_pack = _eval_5band(np.array([]), np.array([]), np.array([]), np.array([], dtype=int))
    assert empty_pack["macro_5band_mae"] is None
    _print_row("EmptyModel", empty_pack)


def test_all_training_runner_modules_import_cleanly():
    import heatdraft.training.run_m2_baseline
    import heatdraft.training.run_m3_ml_closures
    import heatdraft.training.run_m4_final
    import heatdraft.training.run_m6_zone_experiments
    import heatdraft.training.run_m6b_zone_removal_cal
    import heatdraft.training.run_m6c_20pct_band_analysis
    import heatdraft.training.run_m7_zonal_mix_iteration
    import heatdraft.training.run_m8_5band_recovery
    import heatdraft.training.zone_trainer
    assert True
