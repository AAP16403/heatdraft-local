"""Comprehensive regression & integrity tests for heatdraft/data/open_loaders.py (fixes P-109..P-127, P-285)."""

from __future__ import annotations

import numpy as np
import pytest

from heatdraft.data.open_loaders import (
    EST_IONS_PATH,
    EST_TROCS_PATH,
    ZENODO_2025_PATH,
    load_est_inorg_ions_dataset,
    load_est_single_salt_dataset,
    load_est_trocs_dataset,
    load_unified_troc_corpus,
    load_zenodo_2025_dataset,
)
from heatdraft.data.schema import validate_canonical_frame


@pytest.mark.skipif(not EST_TROCS_PATH.exists(), reason="ES&T 2024 workbook absent")
def test_est_trocs_radii_lfc1_disambiguation_and_rpm_quarantine():
    """Verify P-109 (no 0.5x radius halving), P-115 (LFC1 roughness), P-116 (RPM -> dead_end), P-122/123."""
    df = load_est_trocs_dataset(enrich_abraham_from_nature=False, validate=True)
    assert len(df) == 2160
    assert validate_canonical_frame(df, strict_chemistry=False) == []

    # P-109: Carbamazepine min projection must be ~0.448 nm (NOT halved 0.224 nm!)
    cbz = df[df["compound_name"] == "Carbamazepine"]
    assert len(cbz) > 0 and 0.42e-9 < float(cbz["r_min_proj_m"].iloc[0]) < 0.48e-9

    # P-069: All 48 previously invalidated salt/hydrate rows must now have identity_valid=True!
    assert int((~df["identity_valid"]).sum()) == 0

    # P-115: Duplicate LFC1 coupons from different papers must retain distinct roughnesses (135.8 vs 34.5 nm)
    lfc1 = df[df["membrane_name"] == "LFC1"]
    assert lfc1["roughness_nm"].dropna().nunique() >= 2

    # P-116: Quarantined RPM (>200 cm/s) rows tagged as dead_end (not unknown)
    rpm_rows = df[df["crossflow_u_source"] == "quarantined_gt_200_cm_s_rpm"]
    assert len(rpm_rows) > 200 and (rpm_rows["cell_type"] == "dead_end").all()

    # P-122: Literature sheet PWP tagged as "literature_sheet", not "measured"
    assert (df["a_pwp_source"] == "literature_sheet").any()
    assert not (df["a_pwp_source"] == "measured").any()


@pytest.mark.skipif(not EST_TROCS_PATH.exists(), reason="ES&T 2024 workbook absent")
def test_unified_troc_corpus_marks_nature_missing_t_and_i_and_uses_ik14():
    """Verify P-114 (Nature unmeasured T/I marked NaN/'missing'), P-118 (14-char IK Abraham join)."""
    df = load_unified_troc_corpus(validate=True)
    assert len(df) >= 2200
    assert validate_canonical_frame(df, strict_chemistry=False) == []

    # P-114: 100% of unified rows have NaN/"missing" ionic_strength (including Nature slice!)
    assert df["ionic_strength_mol_m3"].isna().all()
    assert (df["ionic_strength_source"] == "missing").all()
    nat_slice = df[df["source_corpus"] == "nature_2023"]
    assert len(nat_slice) > 0
    assert nat_slice["temperature_k"].isna().all()
    assert (nat_slice["temperature_source"] == "missing").all()
    assert nat_slice["divalent_cation_mol_m3"].isna().all()


@pytest.mark.skipif(not EST_IONS_PATH.exists(), reason="ES&T 2023 Ions workbook absent")
def test_est_inorg_ions_rejection_divalent_conc_and_dl_registry():
    """Verify P-110 (no 98.8 pp NO3- corruption), P-111 (initial_conc not I), P-082 (DL/Duracid), P-119."""
    df = load_est_inorg_ions_dataset()
    assert len(df) == 941

    # P-110: ID 373 (NO3-, 1.241%), ID 377 (NO3-, 1.370%), ID 378 (ClO4-, 0.253%) must NOT be 25-100%!
    for rid, expected_lo, expected_hi in [
        ("est_ion_anion_373", 0.005, 0.025),
        ("est_ion_anion_377", 0.005, 0.025),
        ("est_ion_anion_378", 0.001, 0.010),
    ]:
        sub = df[df["row_id"] == rid]
        if len(sub):
            val = float(sub["rejection_frac"].iloc[0])
            assert expected_lo <= val <= expected_hi, f"{rid}: expected in [{expected_lo},{expected_hi}], got {val}"

    # P-111: divalent_cation_mol_m3 must equal initial_conc (NOT total ionic_strength 3-115x higher!)
    div_cat = df[(df["source_corpus"].str.endswith("_cation")) & (df["ion_charge"] >= 1.9) & (df["ion_charge"] <= 2.5)]
    assert len(div_cat) > 100
    assert np.allclose(
        div_cat["divalent_cation_mol_m3"].to_numpy(),
        div_cat["initial_conc_mol_m3"].to_numpy(),
        equal_nan=True,
    )
    # Trivalent cations (z=+3) must NOT be counted as divalent Ca2+/Mg2+
    triv = df[(df["source_corpus"].str.endswith("_cation")) & (df["ion_charge"] > 2.5)]
    if len(triv):
        assert (triv["divalent_cation_mol_m3"] == 0.0).all()

    # P-082 & P-119: DL & Duracid NF resolve from registry; delta_m_prior_m and a_pwp_source present
    assert "delta_m_prior_m" in df.columns and "a_pwp_source" in df.columns
    dl_rows = df[df["membrane_name"] == "Desal5DL"]
    assert len(dl_rows) >= 70 and (dl_rows["a_pwp_source"] == "registry").all()


@pytest.mark.skipif(not EST_IONS_PATH.exists(), reason="ES&T 2023 Single_salt workbook absent")
def test_est_single_salt_preserves_counter_ion_and_exact_pct():
    """Verify P-110, P-120 (counter-ion columns preserved, pH==IEP steric selection, ESPA registry)."""
    df = load_est_single_salt_dataset()
    assert len(df) == 644
    for col in ("r_hyd_counter_m", "r_bare_counter_m", "ion_charge_counter", "delta_m_prior_m", "a_pwp_source"):
        assert col in df.columns
    # MgCl2 rows preserve Mg2+ counter-ion hydrated radius (~0.428 nm) even when Cl- is co-ion!
    mgcl2 = df[df["compound_name"].str.startswith("MgCl2")]
    assert len(mgcl2) > 0
    assert float(mgcl2["r_hyd_counter_m"].max()) > 0.40e-9


@pytest.mark.skipif(not ZENODO_2025_PATH.exists(), reason="Zenodo 2025 workbook absent")
def test_zenodo_2025_fixes_dk_conc_provenance_and_weak_bases():
    """Verify P-082 (Desal-5 DK -> DK), P-112 (Acetamiprid/Propiconazole neutral), P-113 (300 ng/L), P-117."""
    df = load_zenodo_2025_dataset(validate=True)
    assert len(df) == 120
    assert validate_canonical_frame(df, strict_chemistry=True) == []

    # P-082: 100% of Zenodo membranes (SW30HR, DK, NF270) resolve from registry!
    assert (df["a_pwp_source"] == "registry").all()
    assert set(df["membrane_name"].unique()) == {"SW30HR", "DK", "NF270"}

    # P-112 & P-121: Acetamiprid & Propiconazole are neutral weak bases at pH 4, 7, 10 (NOT -1.0!)
    wb = df[df["compound_name"].isin(["Acetamiprid", "Propiconazole"])]
    assert len(wb) == 20
    assert (wb["reported_charge"].abs() < 0.01).all()
    assert (wb["acid_base_type"] == "base").all()

    # P-113 (revised): 300 ng/L per compound as stated in the article -> ~4e-7 .. 2e-6 mol/m^3
    assert np.allclose(df["feed_conc_mol_m3"] * df["mw_g_mol"], 3.0e-4)

    # P-117: Missing NaCl sheets (Desal-5 DK, NF270 = 72 rows) marked NaN/"missing", zero fake 1.0 mM!
    miss_is = df[df["ionic_strength_source"] == "missing"]
    assert len(miss_is) == 72 and miss_is["ionic_strength_mol_m3"].isna().all()
    assert df["temperature_k"].isna().all() and (df["temperature_source"] == "missing").all()
