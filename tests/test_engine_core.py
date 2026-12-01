"""Unit tests for heatdraft/engine.py (fixes P-041, P-044, P-047, P-048, P-050..P-058)."""

from __future__ import annotations

import math

import pandas as pd
import pytest
import torch

import heatdraft
from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.closures.zone_closures import ZoneSpecializedClosures
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch


def _base_row(**overrides) -> dict:
    row = {
        "row_id": "r1",
        "source_corpus": "unit",
        "reference": "unit_ref",
        "compound_name": "Carbamazepine",
        "smiles": "NC(=O)N1c2ccccc2C=Cc2ccccc21",
        "inchikey": "FFGPTBGBLSHEPO-UHFFFAOYSA-N",
        "smiles_repaired": False,
        "identity_valid": True,
        "mw_g_mol": 236.27,
        "molar_volume_cm3_mol": 220.0,
        "d_bulk_25_m2_s": 5.8e-10,
        "d_bulk_source": "hayduk_laudie",
        "r_stokes_25_m": 4.2e-10,
        "r_min_proj_m": 4.48e-10,
        "r_max_proj_m": 5.5e-10,
        "asphericity": 1.23,
        "log_kow": 2.45,
        "log_d_55": 2.45,
        "log_d_74": 2.45,
        "pka1": float("nan"),
        "pka2": float("nan"),
        "reported_charge": 0.0,
        "acid_base_type": "neutral",
        "tpsa_a2": 46.3,
        "abraham_E": 2.15,
        "abraham_S": 1.90,
        "abraham_A": 0.50,
        "abraham_B": 1.15,
        "abraham_V": 1.81,
        "is_pfas": False,
        "pfas_n_cf2": 0,
        "pfas_headgroup": "none",
        "membrane_name": "NF270",
        "membrane_class": "loose-NF",
        "membrane_material": "pip_pa",
        "mwco_da": 270.0,
        "a_pwp_25_m_pa_s": 3.0e-11,
        "a_pwp_source": "registry",
        "rp_registry_m": 4.2e-10,
        "sigma_star_prior": 1.25,
        "delta_m_prior_m": 2.5e-8,
        "iep_prior": 3.3,
        "zeta_mV": -25.0,
        "delta_m_charge_mol_m3": float("nan"),
        "contact_angle_deg": 30.0,
        "roughness_nm": 5.0,
        "surface_energy_j_m2": float("nan"),
        "ph": 7.0,
        "pressure_pa": 5.0e5,
        "flux_measured_m_s": float("nan"),
        "temperature_k": 298.15,
        "temperature_source": "measured",
        "ionic_strength_mol_m3": 10.0,
        "ionic_strength_source": "measured",
        "divalent_cation_mol_m3": 0.0,
        "doc_mg_l": float("nan"),
        "feed_conc_mol_m3": 1.0e-3,
        "meas_time_s": float("nan"),
        "cell_type": "crossflow_flat",
        "input_tier": "T1",
        "rejection_frac": 0.50,
        "is_censored": False,
    }
    row.update(overrides)
    return row


def test_stage0_domain_ood_strict_booleans_and_unknown_membrane_class():
    """Verify P-041 (Stage 0 OOD), P-047 (strict bools), P-050 (unknown membrane_class), P-055 (float64)."""
    df = pd.DataFrame([
        _base_row(row_id="ok"),
        _base_row(row_id="bad_ph", ph=16.0),
        _base_row(row_id="bad_T", temperature_k=450.0),
        _base_row(row_id="bad_P", pressure_pa=-100.0),
        _base_row(row_id="bad_mem", membrane_class="INVALID_CLASS"),
        _base_row(row_id="str_false_pfas", is_pfas="False", identity_valid="False"),
    ])
    batch64 = dataframe_to_batch(df, dtype=torch.float64)
    assert batch64["ph"].dtype == torch.float64
    assert batch64["is_pfas"].tolist() == [False, False, False, False, False, False]
    assert batch64["identity_valid"].tolist() == [True, True, True, True, True, False]

    eng = SequentialMembraneEngine(closures=LiteratureClosures(False))
    eng.eval()
    with torch.no_grad():
        out = eng(batch64)
    assert out.abstain.tolist() == [False, True, True, True, True, True]
    assert torch.isfinite(out.rejection_frac).all()


def test_exact_defect_floor_iep_zone_id_and_forward_invariant():
    """Verify P-044 (P_int = p_def + (1-p_def)*P_mix), P-052 (IEP charged -> Z2 not Z3_CO), P-056 (forward check)."""
    # Row 0: charged anion at exact IEP (pH == 3.3 == iep_prior, no zeta -> X_d == 0!)
    df = pd.DataFrame([
        _base_row(
            row_id="at_iep",
            ph=3.3,
            iep_prior=3.3,
            zeta_mV=float("nan"),
            pka1=1.0,
            reported_charge=-1.0,
            acid_base_type="acid",
        ),
    ])
    batch = dataframe_to_batch(df)
    eng = SequentialMembraneEngine(closures=LiteratureClosures(False))
    eng.eval()
    with torch.no_grad():
        out = eng(batch)

    # P-052: At exact IEP (X_d == 0), zone_id must NOT be Z3_COION (2)!
    assert abs(float(out.ledger["X_d"][0])) < 1e-5
    assert int(out.ledger["zone_id"][0]) == 1  # Z2_NF_NEUT (steric/Born governed)

    # P-044: Check exact defect floor law P_int = p_def + (1 - p_def) * P_mix
    w = out.route_weights
    p_routes = torch.stack([out.ledger[f"P_r{k}"] for k in (1, 2, 3, 5, 6, 7)], dim=-1)
    p_mix = torch.sum(w * p_routes, dim=-1)
    p_def = out.closures.p_defect
    expected_r_int = 1.0 - torch.clamp(p_def + (1.0 - p_def) * p_mix, 0.0, 1.0)
    assert math.isclose(float(out.ledger["R_int"][0]), float(expected_r_int[0]), abs_tol=1e-6)

    # P-056: Flipping NO_ADDITIVE_RESIDUAL after __init__ must raise inside forward()!
    heatdraft.NO_ADDITIVE_RESIDUAL = False
    try:
        with pytest.raises(RuntimeError, match="NO_ADDITIVE_RESIDUAL"):
            eng(batch)
    finally:
        heatdraft.NO_ADDITIVE_RESIDUAL = True


def test_zone_engine_runs_without_cpu_syncs_and_emits_route_weighted_ledger():
    """Verify P-048 (no .item() branch crashes) and P-053 (route-weighted Phi_D/Phi_B in zone ledger)."""
    df = pd.DataFrame([
        _base_row(row_id="neut_nf"),
        _base_row(row_id="pfas", is_pfas=True, pfas_n_cf2=8, pfas_headgroup="sulfonate", pka1=-3.3, reported_charge=-1.0, acid_base_type="acid"),
    ])
    batch = dataframe_to_batch(df)
    eng = SequentialMembraneEngine(closures=ZoneSpecializedClosures())
    eng.eval()
    with torch.no_grad():
        out = eng(batch)
    assert torch.isfinite(out.rejection_frac).all()
    # Neutral NF row has Phi_D ~ 1.0 (not overwritten by PFAS or R3!)
    assert math.isclose(float(out.ledger["Phi_D"][0]), 1.0, abs_tol=1e-3)
    # PFAS row has strong Donnan exclusion Phi_D < 0.5
    assert float(out.ledger["Phi_D"][1]) < 0.5
