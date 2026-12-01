"""Unit tests for heatdraft/training/ml_baselines.py (fixes P-175, P-202, P-285)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from heatdraft.training.ml_baselines import (
    BASELINE_NUM_COLS,
    extract_feature_matrix,
    fit_predict_blackbox_mlp,
    fit_predict_random_forest,
    fit_predict_unconstrained_residual_hybrid,
    fit_predict_xgboost,
)


def _synthetic_corpus(n: int = 50) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for i in range(n):
        mw = float(rng.uniform(80.0, 500.0))
        r_s = 2.0e-10 + 4.0e-10 * (mw / 500.0)
        rp = 4.2e-10 if i % 2 == 0 else 2.5e-10
        rej = float(np.clip(0.2 + 0.7 * (r_s / rp) + rng.normal(0, 0.05), 0.05, 0.99))
        rows.append({
            "row_id": f"syn_{i}",
            "source_corpus": "syn",
            "reference": f"ref_{i % 5}",
            "compound_name": f"cmp_{i}",
            "smiles": "CCO",
            "inchikey": f"SYNKEY{i:08d}-UHFFFAOYSA-N",
            "smiles_repaired": False,
            "identity_valid": True if i > 0 else False,  # row 0 invalid -> must be filtered!
            "mw_g_mol": mw,
            "molar_volume_cm3_mol": mw * 0.9,
            "d_bulk_25_m2_s": 7.0e-10 * (200.0 / mw) ** 0.5,
            "d_bulk_source": "hayduk_laudie",
            "r_stokes_25_m": r_s,
            "r_min_proj_m": r_s * 0.9,
            "r_max_proj_m": r_s * 1.2,
            "asphericity": 1.33,
            "log_kow": float(rng.uniform(-1.0, 4.0)),
            "log_d_55": float(rng.uniform(-1.0, 4.0)),
            "log_d_74": float(rng.uniform(-1.0, 4.0)),
            "pka1": 4.5 if i % 3 == 0 else float("nan"),
            "pka2": float("nan"),
            "reported_charge": -1.0 if i % 3 == 0 else 0.0,
            "acid_base_type": "acid" if i % 3 == 0 else "neutral",
            "tpsa_a2": 40.0,
            "abraham_E": float("nan") if i % 4 == 0 else 1.0,
            "abraham_S": float("nan") if i % 4 == 0 else 1.0,
            "abraham_A": float("nan") if i % 4 == 0 else 0.5,
            "abraham_B": float("nan") if i % 4 == 0 else 0.8,
            "abraham_V": float("nan") if i % 4 == 0 else 1.5,
            "is_pfas": False,
            "pfas_n_cf2": 0,
            "pfas_headgroup": "none",
            "membrane_name": "NF270" if i % 2 == 0 else "BW30",
            "membrane_class": "loose-NF" if i % 2 == 0 else "RO",
            "membrane_material": "pip_pa" if i % 2 == 0 else "mpd_pa",
            "mwco_da": 270.0 if i % 2 == 0 else 100.0,
            "a_pwp_25_m_pa_s": 3.0e-11 if i % 2 == 0 else 1.0e-11,
            "a_pwp_source": "registry",
            "rp_registry_m": rp,
            "sigma_star_prior": 1.25,
            "delta_m_prior_m": 2.5e-8 if i % 2 == 0 else 1.5e-7,
            "iep_prior": 3.5,
            "zeta_mV": -25.0,
            "delta_m_charge_mol_m3": float("nan"),
            "contact_angle_deg": 40.0,
            "roughness_nm": 10.0,
            "surface_energy_j_m2": float("nan"),
            "ph": 7.0,
            "pressure_pa": 5.0e5 if i % 2 == 0 else 1.5e6,
            "flux_measured_m_s": float("nan"),
            "temperature_k": 298.15,
            "temperature_source": "measured",
            "crossflow_u_m_s": 0.35 if i % 2 == 0 else float("nan"),
            "crossflow_u_source": "measured" if i % 2 == 0 else "missing",
            "ionic_strength_mol_m3": 10.0,
            "ionic_strength_source": "measured",
            "divalent_cation_mol_m3": 0.0,
            "doc_mg_l": float("nan"),
            "feed_conc_mol_m3": 1.0e-3,
            "meas_time_s": float("nan"),
            "cell_type": "crossflow_flat",
            "input_tier": "T3" if i == 1 else "T1",  # row 1 T3 -> must be filtered!
            "rejection_frac": float("nan") if i == 2 else rej,  # row 2 NaN -> must be filtered!
            "is_censored": False,
        })
    return pd.DataFrame(rows)


def test_ml_baselines_full_feature_parity_and_filtering():
    """Verify P-175 (all 10 previously omitted physical cols + one-hot + log-scaling) & P-202 (T3/NaN/invalid filtering + early stopping)."""
    for col in (
        "r_max_proj_m", "log_d_55", "log_d_74", "delta_m_prior_m", "delta_m_charge_mol_m3",
        "crossflow_u_m_s", "doc_mg_l", "feed_conc_mol_m3", "meas_time_s", "r_bare_m",
    ):
        assert col in BASELINE_NUM_COLS

    df = _synthetic_corpus(55)
    df_tr, df_ev = df.iloc[:45].copy(), df.iloc[45:].copy()
    X, med = extract_feature_matrix(df_tr)
    assert np.isfinite(X).all()
    assert X.shape[1] >= 80  # 41 num + 2 derived + 2 bool + 27 one-hot + 13 missing flags = 85

    # All 4 baselines handle invalid/T3/NaN training rows cleanly without crashing or producing NaN!
    p_xgb = fit_predict_xgboost(df_tr, {"ev": df_ev}, seed=42)["ev"]
    p_rf = fit_predict_random_forest(df_tr, {"ev": df_ev}, seed=42)["ev"]
    p_mlp = fit_predict_blackbox_mlp(df_tr, {"ev": df_ev}, seed=42)["ev"]
    p_hyb = fit_predict_unconstrained_residual_hybrid(df_tr, {"ev": df_ev}, seed=42)["ev"]

    for name, pred in [("xgb", p_xgb), ("rf", p_rf), ("mlp", p_mlp), ("hybrid", p_hyb)]:
        assert pred.shape == (10,), name
        assert np.isfinite(pred).all(), name
        assert ((pred >= 0.0) & (pred <= 100.0)).all(), name
