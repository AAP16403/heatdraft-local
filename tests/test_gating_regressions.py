"""Regression & parity tests for heatdraft/gating/ (fixes P-043, P-209..P-235)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.constants import BAR_TO_PA, LMH_PER_BAR_TO_SI, NM_TO_M
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
from heatdraft.gating import (
    GatedSequentialSimulator,
    GateStatus,
    MeasurementStatus,
    PhysicalState,
    Quantity,
    physical_state_from_canonical_row,
)


def _complete_state(**overrides) -> PhysicalState:
    base = dict(
        row_id="reg_1",
        compound_name="Ibuprofen",
        smiles="CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        identity_valid=True,
        membrane_name="NF270",
        membrane_class="loose-NF",
        membrane_material="pip_pa",
        cell_type="crossflow_flat",
        acid_base_type="acid",
        mw_g_mol=Quantity.derived(206.28, "g/mol"),
        molar_volume_cm3_mol=Quantity.derived(220.0, "cm^3/mol"),
        d_bulk_25_m2_s=Quantity.measured(6.0e-10, "m^2/s"),
        log_kow=Quantity.datasheet(3.97, "log10"),
        pka1=Quantity.datasheet(4.91, "pKa"),
        reported_charge=Quantity.derived(-1.0, "e"),
        a_pwp_25_m_pa_s=Quantity.measured(12.0 * LMH_PER_BAR_TO_SI, "m/(Pa*s)"),
        rp_m=Quantity.datasheet(0.42 * NM_TO_M, "m"),
        sigma_star=Quantity.datasheet(1.30, "dimless"),
        delta_m_m=Quantity.datasheet(2.5e-8, "m"),
        iep=Quantity.datasheet(3.2, "pH"),
        zeta_mV=Quantity.measured(-30.0, "mV"),
        contact_angle_deg=Quantity.measured(30.0, "deg"),
        ph=Quantity.measured(7.0, "pH"),
        pressure_pa=Quantity.measured(5.0 * BAR_TO_PA, "Pa"),
        temperature_k=Quantity.measured(298.15, "K"),
        crossflow_u_m_s=Quantity.measured(0.35, "m/s"),
        ionic_strength_mol_m3=Quantity.measured(10.0, "mol/m^3"),
        divalent_cation_mol_m3=Quantity.measured(0.0, "mol/m^3"),
        feed_conc_mol_m3=Quantity.measured(1.0e-3, "mol/m^3"),
    )
    base.update(overrides)
    return PhysicalState(**base)


def test_p209_p210_p211_all_three_critical_gating_bugs_fixed():
    """Verify P-209 (no NoneType.__format__), P-210 (missing iep/zeta -> INTERVAL_BOUNDED), P-211 (no float(None))."""
    sim = GatedSequentialSimulator()

    # P-209: Hydrophobic neutral with meas_time_s measured and feed_conc missing -> no crash!
    s209 = _complete_state(
        compound_name="Carbamazepine",
        acid_base_type="neutral",
        pka1=Quantity.missing("pKa"),
        reported_charge=Quantity.derived(0.0, "e"),
        log_kow=Quantity.datasheet(3.5, "log10"),
        meas_time_s=Quantity.measured(600.0, "s"),
        feed_conc_mol_m3=Quantity.missing("mol/m^3"),
    )
    r209 = sim.simulate(s209)
    assert r209.abstained is False
    g8 = next(g for g in r209.gates if g.eq_id == "G8.1")
    assert g8.status == GateStatus.FALLBACK and "feed_conc_mol_m3" in g8.missing_inputs

    # P-210: Charged solute with missing iep & zeta_mV MUST be INTERVAL_BOUNDED (never false EXACT_POINT!)
    s210 = _complete_state(iep=Quantity.missing("pH"), zeta_mV=Quantity.missing("mV"))
    r210 = sim.simulate(s210)
    assert r210.epistemic_mode == "INTERVAL_BOUNDED"
    assert r210.rejection_exact_pct is None
    assert "iep" in r210.missing_uncertainty_pp or "zeta_mV" in r210.missing_uncertainty_pp

    # P-211: Missing pressure_pa + missing flux_measured + missing A -> G4.3 ABSTAIN cleanly (no float(None)!)
    s211 = _complete_state(
        pressure_pa=Quantity.missing("Pa"),
        flux_measured_m_s=Quantity.datasheet(1.0e-5, "m/s"),
    )
    r211 = sim.simulate(s211)
    assert r211.abstained is False and r211.rejection_exact_pct is not None

    s211_abstain = _complete_state(
        pressure_pa=Quantity.measured(5.0 * BAR_TO_PA, "Pa"),
        a_pwp_25_m_pa_s=Quantity.missing("m/(Pa*s)"),
        flux_measured_m_s=Quantity.missing("m/s"),
    )
    r211_ab = sim.simulate(s211_abstain)
    assert r211_ab.abstained is True and r211_ab.active_regime == "R0_ABSTAIN"


def test_p212_p220_p221_p229_contract_invariants_and_canonical_row_adapter():
    """Verify Quantity invariants, immutable diagnostics, PhysicalState validation, and np.float32(nan)/NaN n_cf2."""
    with pytest.raises(TypeError):
        Quantity(True, "pH", MeasurementStatus.MEASURED)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Quantity(7.0, "pH", MeasurementStatus.MISSING)
    with pytest.raises(ValueError):
        Quantity(float("nan"), "pH", MeasurementStatus.MEASURED)

    # Caller source preserved on non-finite fallback (P-221)
    q = Quantity.measured(float("nan"), "K", source="sensor_A")
    assert q.status == MeasurementStatus.MISSING and "sensor_A" in q.source

    # Invalid membrane_class rejected (P-229)
    with pytest.raises(ValueError):
        _complete_state(membrane_class="INVALID")

    # P-220: np.float32(nan) & pfas_n_cf2=NaN do not crash physical_state_from_canonical_row!
    row = pd.Series({
        "row_id": "nan_test",
        "compound_name": "PFOS",
        "smiles": "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "identity_valid": True,
        "membrane_name": "NF270",
        "membrane_class": "loose-NF",
        "membrane_material": "pip_pa",
        "cell_type": "crossflow_flat",
        "is_pfas": True,
        "pfas_n_cf2": float("nan"),
        "pfas_headgroup": "sulfonate",
        "acid_base_type": "acid",
        "ph": np.float32(7.0),
        "pressure_pa": np.float32(5.0e5),
        "zeta_mV": np.float32("nan"),
        "temperature_k": np.float32("nan"),
        "temperature_source": "missing",
        "ionic_strength_mol_m3": np.float32("nan"),
        "ionic_strength_source": "missing",
        "a_pwp_25_m_pa_s": 3.0e-11,
        "a_pwp_source": "registry",
    })
    ps = physical_state_from_canonical_row(row)
    assert ps.pfas_n_cf2 == 0
    assert ps.zeta_mV.status == MeasurementStatus.MISSING
    assert ps.temperature_k.status == MeasurementStatus.MISSING


def test_p215_p216_zwitterion_unmeasured_i_has_nonzero_interval():
    """Verify P-215 & P-216: zwitterion with unmeasured I activates G6.5 image force at I=1 mM -> nonzero spread."""
    sim = GatedSequentialSimulator()
    s_zw = _complete_state(
        compound_name="Phenylalanine",
        acid_base_type="amphoteric",
        pka1=Quantity.datasheet(2.2, "pKa"),
        pka2=Quantity.datasheet(9.1, "pKa"),
        reported_charge=Quantity.derived(0.0, "e"),
        ph=Quantity.measured(6.0, "pH"),
        log_kow=Quantity.datasheet(-1.4, "log10"),
        ionic_strength_mol_m3=Quantity.missing("mol/m^3"),
    )
    res = sim.simulate(s_zw)
    assert res.epistemic_mode == "INTERVAL_BOUNDED"
    lo, hi = res.rejection_interval_pct
    assert hi > lo  # Non-zero physical spread from image force + osmotic pressure across [1, 50] mM!


def test_p043_engine_and_gated_simulator_parity_on_exact_inputs():
    """Verify P-043: SequentialMembraneEngine (pure physics) and GatedSequentialSimulator agree tightly (< 2 pp)!"""
    sim = GatedSequentialSimulator()
    eng = SequentialMembraneEngine(closures=LiteratureClosures(False))
    eng.eval()

    row = {
        "row_id": "parity_1",
        "source_corpus": "unit",
        "reference": "unit",
        "compound_name": "Ibuprofen",
        "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "inchikey": "HEFNNWSXXWATRW-UHFFFAOYSA-N",
        "smiles_repaired": False,
        "identity_valid": True,
        "mw_g_mol": 206.28,
        "molar_volume_cm3_mol": 220.0,
        "d_bulk_25_m2_s": 6.0e-10,
        "d_bulk_source": "measured",
        "r_stokes_25_m": 4.08e-10,
        "r_min_proj_m": float("nan"),
        "r_max_proj_m": float("nan"),
        "asphericity": 1.0,
        "log_kow": 3.97,
        "log_d_55": float("nan"),
        "log_d_74": float("nan"),
        "pka1": 4.91,
        "pka2": float("nan"),
        "reported_charge": -1.0,
        "acid_base_type": "acid",
        "tpsa_a2": 37.3,
        "abraham_E": float("nan"),
        "abraham_S": float("nan"),
        "abraham_A": float("nan"),
        "abraham_B": float("nan"),
        "abraham_V": float("nan"),
        "is_pfas": False,
        "pfas_n_cf2": 0,
        "pfas_headgroup": "none",
        "membrane_name": "NF270",
        "membrane_class": "loose-NF",
        "membrane_material": "pip_pa",
        "mwco_da": 270.0,
        "a_pwp_25_m_pa_s": 12.0 * LMH_PER_BAR_TO_SI,
        "a_pwp_source": "measured",
        "rp_registry_m": 0.42 * NM_TO_M,
        "sigma_star_prior": 1.30,
        "delta_m_prior_m": 2.5e-8,
        "iep_prior": 3.2,
        "zeta_mV": -30.0,
        "delta_m_charge_mol_m3": float("nan"),
        "contact_angle_deg": 30.0,
        "roughness_nm": 5.0,
        "surface_energy_j_m2": float("nan"),
        "ph": 7.0,
        "pressure_pa": 5.0 * BAR_TO_PA,
        "flux_measured_m_s": float("nan"),
        "temperature_k": 298.15,
        "temperature_source": "measured",
        "crossflow_u_m_s": 0.35,
        "crossflow_u_source": "measured",
        "ionic_strength_mol_m3": 15.0,  # > 10 mM so image force off on both
        "ionic_strength_source": "measured",
        "divalent_cation_mol_m3": 0.0,
        "doc_mg_l": float("nan"),
        "feed_conc_mol_m3": 1.0e-3,
        "meas_time_s": float("nan"),
        "cell_type": "crossflow_flat",
        "input_tier": "T0",
        "rejection_frac": 0.90,
        "is_censored": False,
    }
    ps = physical_state_from_canonical_row(row)
    r_gated = sim.simulate(ps)
    assert r_gated.epistemic_mode == "EXACT_POINT"

    batch = dataframe_to_batch(pd.DataFrame([row]), dtype=torch.float64)
    with torch.no_grad():
        r_eng = float(eng(batch).rejection_pct[0])
    # Was up to 17.95 pp divergence before P-043; now tight single-source-of-truth parity (< 1.5 pp)!
    assert abs(r_gated.rejection_exact_pct - r_eng) < 1.5
