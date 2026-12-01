"""Milestone 1 tests: data hygiene, SMILES repair, diffusivity units, membrane registry, and canonical loaders."""

import math

import numpy as np
import pandas as pd
import pytest

from heatdraft.data.chemistry import (
    harmonize_diffusivity_si,
    hayduk_laudie_d25_m2_s,
    resolve_chemistry,
    stokes_einstein_radius_m,
)
from heatdraft.data.loaders import load_nature_dataset, load_pfas_external_dataset, select_pfas_free_training_rows
from heatdraft.data.membrane_registry import lookup_membrane
from heatdraft.data.schema import (
    CANONICAL_COLUMNS,
    REQUIRED_COLUMNS,
    parse_strict_bool_series,
    validate_canonical_frame,
)


def test_smiles_repair_fixes_known_corruptions():
    # Bromoform corrupted as ester C11H22O2
    c1 = resolve_chemistry("Bromoform", "CCC(CC)OC(=O)C(CC)CC", reported_mw=252.73)
    assert c1.identity_valid is True
    assert c1.smiles_repaired is True
    assert abs(c1.mw_g_mol - 252.73) < 0.2

    # PFOS with unicode ligature and missing F
    c2 = resolve_chemistry(
        "per\ufb02uorooctane sulfonate",
        "O=S(=O)(O)C(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        reported_mw=500.13,
    )
    assert c2.identity_valid is True
    assert c2.smiles_repaired is True
    assert c2.is_pfas is True
    assert c2.pfas_n_cf2 == 8
    assert c2.pfas_headgroup == "sulfonate"
    assert abs(c2.mw_g_mol - 500.13) < 0.2


def test_diffusivity_harmonizer_detects_both_unit_populations():
    # Small organic ~200 cm^3/mol has D_HL ~ 6.5e-10 m^2/s = 6.5e-6 cm^2/s
    d_hl = hayduk_laudie_d25_m2_s(200.0)
    assert 4e-10 < d_hl < 1e-9

    # Population B: true cm^2/s (7.0e-6) -> converted to 7.0e-10 m^2/s
    d1, src1 = harmonize_diffusivity_si(7.0e-6, 200.0)
    assert src1 == "measured_cm2_s"
    assert abs(d1 - 7.0e-10) < 1e-12

    # Population A: mislabeled m^2/s (7.0e-10 stored in cm^2/s column) -> kept as 7.0e-10 m^2/s
    d2, src2 = harmonize_diffusivity_si(7.0e-10, 200.0)
    assert src2 == "measured_m2_s_fixed"
    assert abs(d2 - 7.0e-10) < 1e-12

    # Garbage value -> overridden with Hayduk-Laudie
    d3, src3 = harmonize_diffusivity_si(1.0e-2, 200.0)
    assert src3 == "hayduk_laudie_override"
    assert d3 == d_hl

    # P-070: Corrupted ~2.5x inflated Nature Pop-A diffusivity (e.g. Chloroform 3.09e-9 m^2/s)
    # must be rejected to Hayduk-Laudie instead of producing sub-atomic 0.079 nm radius!
    d4, src4 = harmonize_diffusivity_si(3.09e-9, 92.0)
    assert src4 == "hayduk_laudie_override"
    r4_nm = stokes_einstein_radius_m(d4) * 1e9
    assert r4_nm > 0.20, f"Expected physical Chloroform radius > 0.20 nm, got {r4_nm:.3f} nm"

    # P-070: Non-numeric string input must gracefully fall back without ValueError
    d5, src5 = harmonize_diffusivity_si("N/A", 200.0)
    assert src5 == "hayduk_laudie"
    assert d5 == d_hl


def test_membrane_registry_fixes_mislabeled_nf():
    spec_hl, prov = lookup_membrane("HL", fallback_type="RO", fallback_mwco_da=190.0)
    assert prov == "registry"
    assert spec_hl.membrane_class == "tight-NF"
    assert spec_hl.a_pwp_lmh_bar > 8.0

    spec_nf270, prov2 = lookup_membrane("NF270")
    assert prov2 == "registry"
    assert spec_nf270.membrane_class == "loose-NF"
    assert spec_nf270.iep < 3.6


def test_membrane_registry_missing_aliases_recovered():
    """Regression test for P-082: Desal-5 DK (Zenodo), DL (Ions), ESPA, Duracid NF resolve."""
    for alias, expected_name, expected_cls in [
        ("Desal-5 DK", "DK", "tight-NF"),
        ("DL", "Desal5DL", "tight-NF"),
        ("ESPA", "ESPA1", "RO"),
        ("Duracid NF", "DuracidNF", "tight-NF"),
    ]:
        spec, prov = lookup_membrane(alias)
        assert prov == "registry", f"{alias} fell back to prior!"
        assert spec.canonical_name == expected_name
        assert spec.membrane_class == expected_cls


def test_membrane_registry_deduplicates_identical_membranes_for_lomo():
    """Regression test for P-083: identical membranes must share one canonical_name."""
    assert lookup_membrane("SR2")[0].canonical_name == lookup_membrane("TFC-SR2")[0].canonical_name == "TFC-SR2"
    assert lookup_membrane("Desal51HL")[0].canonical_name == lookup_membrane("HL")[0].canonical_name == "HL"
    assert lookup_membrane("BW400")[0].canonical_name == lookup_membrane("BW30")[0].canonical_name == "BW30"
    assert lookup_membrane("BW30-440")[0].canonical_name == "BW30"
    assert lookup_membrane("XLE440")[0].canonical_name == lookup_membrane("XLE")[0].canonical_name == "XLE"


def test_membrane_classifier_and_material_inference_no_substring_collisions():
    """Regression test for P-084, P-085, P-086."""
    from heatdraft.data.membrane_registry import classify_membrane_class, infer_material

    # P-084: "Aromatic PA", "Crosslinked", "Hydrophilic" contain "RO" substring -> MUST NOT become "RO"!
    assert classify_membrane_class("Aromatic polyamide", mwco_da=350.0, a_pwp_lmh_bar=10.0) == "loose-NF"
    assert classify_membrane_class("Crosslinked NF", mwco_da=220.0, a_pwp_lmh_bar=6.0) == "tight-NF"
    assert classify_membrane_class("Reverse Osmosis", mwco_da=100.0, a_pwp_lmh_bar=3.0) == "RO"

    # P-086: Unseen RO membrane with mwco=100 & no mem_type must classify as "RO" (not tight-NF!),
    # and inf/0 values must be ignored safely
    assert classify_membrane_class(None, mwco_da=100.0, a_pwp_lmh_bar=3.2) == "RO"
    assert classify_membrane_class(None, mwco_da=float("inf"), a_pwp_lmh_bar=12.0) == "loose-NF"

    # P-085: Exact material inference including "rc", "unknown", and zero substring collisions
    assert infer_material("Regenerated cellulose", "loose-NF") == "rc"
    assert infer_material("Polycarbonate", "tight-NF") == "unknown"
    assert infer_material("MXene-ceramic", "loose-NF") == "unknown"
    assert infer_material("TFC polyamide on PSf support", "RO") == "mpd_pa"
    assert infer_material("Compact film", "tight-NF") == "unknown"


def test_membrane_registry_consistency_distinct_specs_and_coupled_priors():
    """Regression test for P-087 through P-091."""
    # P-087: NF200 (200 Da) and NF70 (180 Da) match tight-NF (<300 Da)
    assert lookup_membrane("NF200")[0].membrane_class == "tight-NF"
    assert lookup_membrane("NF70")[0].membrane_class == "tight-NF"

    # P-088: Both Crosslinked_RC and misspelled Crosslined_RC resolve cleanly
    s1, p1 = lookup_membrane("Crosslinked_RC")
    s2, p2 = lookup_membrane("Crosslined_RC")
    assert p1 == p2 == "registry" and s1.canonical_name == s2.canonical_name == "Crosslinked_RC"

    # P-089: SW30, LFC3, CPA2 are distinct specs (not silently collapsed into SW30XLE/LFC1/CPA3)
    assert lookup_membrane("SW30")[0].canonical_name == "SW30"
    assert lookup_membrane("LFC3")[0].canonical_name == "LFC3"
    assert lookup_membrane("CPA2")[0].canonical_name == "CPA2"

    # P-090: Unseen membrane rp_nm couples to MWCO & ignores +inf
    s_lo, _ = lookup_membrane("CustomLoose800", fallback_type="NF", fallback_mwco_da=800.0)
    s_ti, _ = lookup_membrane("CustomTight180", fallback_type="NF", fallback_mwco_da=180.0)
    assert s_lo.rp_nm > s_ti.rp_nm + 0.12
    s_inf, _ = lookup_membrane("CustomInf", fallback_mwco_da=float("inf"), fallback_pwp_lmh_bar=float("inf"))
    assert math.isfinite(s_inf.mwco_da) and math.isfinite(s_inf.a_pwp_lmh_bar)

    # P-091: TS80 rp_nm matches its own citation (0.42); None/NaN name does not become "nan"
    assert abs(lookup_membrane("TS80")[0].rp_nm - 0.42) < 1e-9
    s_nan, prov_nan = lookup_membrane(float("nan"))  # type: ignore[arg-type]
    assert prov_nan == "prior" and s_nan.canonical_name == "UNKNOWN"


def test_nature_dataset_loads_clean_and_passes_all_hygiene_gates():
    df = load_nature_dataset(validate=True)
    assert len(df) == 1501
    assert tuple(df.columns) == CANONICAL_COLUMNS
    assert df["acid_base_type"].notna().all()
    assert validate_canonical_frame(df, strict_chemistry=True) == []

    # All 44 commercial membranes in Nature should resolve from our curated registry
    assert (df["a_pwp_source"] == "registry").all()

    # Known corruptions were repaired cleanly
    assert int(df["smiles_repaired"].sum()) >= 55

    # Consistent size basis check: r_s / r_p should NO LONGER saturate 77.5% of rows > 1!
    lam = df["r_stokes_25_m"] / df["rp_registry_m"]
    frac_gt_1 = float((lam > 1.0).mean())
    assert frac_gt_1 < 0.65, f"Size basis still severely saturated: {frac_gt_1:.2%} have lambda > 1"

    # Abraham E/S/A/B/V and pKa2 are wired (previously completely ignored by V3)
    for col in ("abraham_E", "abraham_S", "abraham_A", "abraham_B", "abraham_V"):
        assert df[col].notna().all()
    assert df["pka2"].notna().mean() > 0.29

    # P-093: ChemAxon projection radii must NOT be halved (Formaldehyde ~0.208 nm, Carbamazepine ~0.448 nm)
    form = df[df["compound_name"] == "Formaldehyde"]
    assert len(form) > 0 and 0.19e-9 < float(form["r_min_proj_m"].iloc[0]) < 0.23e-9
    cbz = df[df["compound_name"] == "Carbamazepine"]
    assert len(cbz) > 0 and 0.42e-9 < float(cbz["r_min_proj_m"].iloc[0]) < 0.48e-9
    # P-070: Zero sub-atomic Stokes radii remain (min is Formaldehyde MW=30.03 at ~0.119 nm, vs 0.055 nm before!)
    assert float(df["r_stokes_25_m"].min()) > 0.115e-9


def test_pfas_external_dataset_loads_into_identical_schema():
    df = load_pfas_external_dataset(uncensored_only=True, verify_sha256=True, validate=True)
    assert len(df) == 2210
    assert tuple(df.columns) == CANONICAL_COLUMNS
    assert df["acid_base_type"].notna().all()
    assert validate_canonical_frame(df, strict_chemistry=False) == []

    # Verify real measured physics columns are preserved
    assert (df["a_pwp_source"] == "measured").mean() > 0.99
    assert (df["ionic_strength_source"] == "measured").mean() > 0.95
    assert (df["temperature_source"] == "measured").mean() > 0.80
    assert df["is_pfas"].all()

    # P-094: Formal ionic charge (NOT partial charge -0.516..-0.253!) & PFBSAm amphoteric pKa2
    pfoa = df[df["compound_name"] == "PFOA"]
    assert len(pfoa) > 0 and (pfoa["reported_charge"] == -1.0).all()
    pfbsam = df[df["compound_name"] == "PFBSAm"]
    assert len(pfbsam) > 0 and (pfbsam["reported_charge"] == 0.0).all() and pfbsam["pka2"].notna().all()

    # P-095 & P-099: Missing pH preserved as NaN (no silent 7.0), DI-water 0.0 mM preserved
    assert int(df["ph"].isna().sum()) > 300
    assert int((df["ionic_strength_mol_m3"] == 0.0).sum()) > 500

    # P-096 & P-100: PFMOPrA -> ether, OBS -> sulfonate, all 126 uncensored Pilot rows -> spacer_spiral
    assert (df.loc[df["compound_name"] == "PFMOPrA", "pfas_headgroup"] == "ether").all()
    assert (df.loc[df["compound_name"] == "OBS", "pfas_headgroup"] == "sulfonate").all()
    assert int((df["cell_type"] == "spacer_spiral").sum()) == 126


def test_pfas_free_cohort_excludes_connectivity_matches_and_unknown_identities():
    df = pd.DataFrame({
        "row_id": ["external_match", "known_pfas", "known_variant", "organic", "unknown"],
        "inchikey": [
            "AAAAAAAAAAAAAA-UHFFFAOYSA-N", "BBBBBBBBBBBBBB-UHFFFAOYSA-N",
            "BBBBBBBBBBBBBB-UHFFFAOYSA-M", "CCCCCCCCCCCCCC-UHFFFAOYSA-N", None,
        ],
        "is_pfas": [False, True, False, "False", False],
        "identity_valid": [True, True, True, True, False],
    })
    external_pfas = pd.DataFrame({"inchikey": ["AAAAAAAAAAAAAA-UHFFFAOYSA-M", "", None]})

    result = select_pfas_free_training_rows(df, external_pfas)

    assert result["row_id"].tolist() == ["organic"]
    assert len(df) == 5


def test_infer_cell_type_precedence_and_nan_safety():
    """Regression test for P-100: flat-sheet module, Pilot, and NaN inputs."""
    from heatdraft.data.loaders import _infer_cell_type

    assert _infer_cell_type("cross-flow", "flat-sheet module") == "crossflow_flat"
    assert _infer_cell_type(float("nan"), "Pilot") == "spacer_spiral"
    assert _infer_cell_type("Dead-end", "Stirred cell") == "dead_end"
    assert _infer_cell_type(None, float("nan")) == "unknown"


def test_schema_strict_identity_valid_and_nonempty_smiles_inchikey():
    """Regression test for P-059: NaN/'False'/empty SMILES must never pass strict_chemistry."""
    import pandas as pd

    parsed, n_bad = parse_strict_bool_series(
        pd.Series([True, False, np.nan, "False", "true", "0", None, [1, 2]])
    )
    assert list(parsed) == [True, False, False, False, True, False, False, False]
    assert n_bad == 4  # np.nan, "0", None, [1, 2]

    # Build a minimal valid 1-row canonical frame
    base = {c: np.nan for c in REQUIRED_COLUMNS}
    base.update(
        {
            "row_id": "t_1",
            "source_corpus": "unit_test",
            "reference": "Test 2026",
            "compound_name": "Acetone",
            "smiles": "CC(=O)C",
            "inchikey": "CSCPPACGZOOCGX-UHFFFAOYSA-N",
            "smiles_repaired": False,
            "identity_valid": True,
            "mw_g_mol": 58.08,
            "molar_volume_cm3_mol": 74.0,
            "d_bulk_25_m2_s": 1.1e-9,
            "d_bulk_source": "hayduk_laudie",
            "r_stokes_25_m": 2.2e-10,
            "r_min_proj_m": 2.1e-10,
            "r_max_proj_m": 2.8e-10,
            "asphericity": 1.33,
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
            "delta_m_prior_m": 4.0e-8,
            "iep_prior": 3.3,
            "ph": 7.0,
            "pressure_pa": 5.0e5,
            "temperature_k": 298.15,
            "temperature_source": "measured",
            "ionic_strength_mol_m3": 10.0,
            "ionic_strength_source": "measured",
            "cell_type": "crossflow_flat",
            "input_tier": "T1",
            "rejection_frac": 0.42,
            "is_censored": False,
        }
    )
    df_ok = pd.DataFrame([base])
    assert validate_canonical_frame(df_ok, strict_chemistry=True) == []

    # 1. NaN in identity_valid must fail
    df_nan = df_ok.copy()
    df_nan["identity_valid"] = [np.nan]
    errs_nan = validate_canonical_frame(df_nan, strict_chemistry=True)
    assert any("malformed/NaN" in e for e in errs_nan)
    assert any("identity_valid=False" in e for e in errs_nan)

    # 2. String "False" in identity_valid must fail (previously cast to True!)
    df_str = df_ok.copy()
    df_str["identity_valid"] = ["False"]
    errs_str = validate_canonical_frame(df_str, strict_chemistry=True)
    assert any("identity_valid=False" in e for e in errs_str)

    # 3. identity_valid=True with empty SMILES or InChIKey must fail
    df_empty = df_ok.copy()
    df_empty["smiles"] = [""]
    errs_empty = validate_canonical_frame(df_empty, strict_chemistry=True)
    assert any("empty/null smiles" in e for e in errs_empty)


def test_schema_validates_rejection_flux_and_all_si_bounds():
    """Regression test for P-060: catches % rejection, LMH flux, asphericity<1, r_min>r_max."""
    import pandas as pd

    base = {c: np.nan for c in REQUIRED_COLUMNS}
    base.update(
        {
            "row_id": "t_1",
            "source_corpus": "unit_test",
            "reference": "Test 2026",
            "compound_name": "Acetone",
            "smiles": "CC(=O)C",
            "inchikey": "CSCPPACGZOOCGX-UHFFFAOYSA-N",
            "smiles_repaired": False,
            "identity_valid": True,
            "mw_g_mol": 58.08,
            "molar_volume_cm3_mol": 74.0,
            "d_bulk_25_m2_s": 1.1e-9,
            "d_bulk_source": "hayduk_laudie",
            "r_stokes_25_m": 2.2e-10,
            "r_min_proj_m": 2.1e-10,
            "r_max_proj_m": 2.8e-10,
            "asphericity": 1.33,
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
            "delta_m_prior_m": 4.0e-8,
            "iep_prior": 3.3,
            "ph": 7.0,
            "pressure_pa": 5.0e5,
            "flux_measured_m_s": 1.0e-5,
            "temperature_k": 298.15,
            "temperature_source": "measured",
            "ionic_strength_mol_m3": 10.0,
            "ionic_strength_source": "measured",
            "cell_type": "crossflow_flat",
            "input_tier": "T1",
            "rejection_frac": 0.42,
            "is_censored": False,
        }
    )
    df = pd.DataFrame([base])
    assert validate_canonical_frame(df) == []

    # % rejection instead of fraction
    df_bad_r = df.copy()
    df_bad_r["rejection_frac"] = [95.0]
    assert any("rejection_frac" in e for e in validate_canonical_frame(df_bad_r))

    # LMH flux instead of m/s
    df_bad_f = df.copy()
    df_bad_f["flux_measured_m_s"] = [36.0]
    assert any("flux_measured_m_s" in e for e in validate_canonical_frame(df_bad_f))

    # asphericity < 1, sigma_star <= 1, r_min > r_max
    df_bad_g = df.copy()
    df_bad_g["asphericity"] = [0.8]
    df_bad_g["sigma_star_prior"] = [1.0]
    df_bad_g["r_min_proj_m"] = [4.0e-10]
    df_bad_g["r_max_proj_m"] = [2.0e-10]
    errs_g = validate_canonical_frame(df_bad_g)
    assert any("asphericity" in e for e in errs_g)
    assert any("sigma_star_prior" in e for e in errs_g)
    assert any("r_min_proj_m > r_max_proj_m" in e for e in errs_g)


def test_schema_rejects_non_numeric_garbage_inf_and_all_nan_core_cols():
    """Regression test for P-061: no silent coercion of garbage strings or 100%-NaN core cols."""
    import pandas as pd

    base = {c: np.nan for c in REQUIRED_COLUMNS}
    base.update(
        {
            "row_id": "t_1",
            "source_corpus": "unit_test",
            "reference": "Test 2026",
            "compound_name": "Acetone",
            "smiles": "CC(=O)C",
            "inchikey": "CSCPPACGZOOCGX-UHFFFAOYSA-N",
            "smiles_repaired": False,
            "identity_valid": True,
            "mw_g_mol": 58.08,
            "d_bulk_25_m2_s": 1.1e-9,
            "r_stokes_25_m": 2.2e-10,
            "a_pwp_25_m_pa_s": 3.0e-11,
            "rp_registry_m": 4.2e-10,
            "ph": 7.0,
            "pressure_pa": 5.0e5,
            "membrane_name": "NF270",
            "membrane_class": "loose-NF",
            "membrane_material": "pip_pa",
            "d_bulk_source": "hayduk_laudie",
            "a_pwp_source": "registry",
            "temperature_source": "measured",
            "ionic_strength_source": "measured",
            "cell_type": "crossflow_flat",
            "input_tier": "T1",
            "pfas_headgroup": "none",
            "is_pfas": False,
            "is_censored": False,
        }
    )
    df = pd.DataFrame([base])
    assert validate_canonical_frame(df) == []

    # Garbage string in pressure_pa must be flagged (not silently dropped!)
    df_garb = df.copy()
    df_garb["pressure_pa"] = ["10 bar"]
    assert any("Non-numeric garbage in pressure_pa" in e for e in validate_canonical_frame(df_garb))

    # +inf in ph must be flagged explicitly
    df_inf = df.copy()
    df_inf["ph"] = [float("inf")]
    assert any("Non-finite (+/-inf) values in ph" in e for e in validate_canonical_frame(df_inf))

    # 100%-NaN core physical column must be flagged
    df_nan_core = df.copy()
    df_nan_core["mw_g_mol"] = [np.nan]
    assert any("Core physical column mw_g_mol is 100% NaN/empty" in e for e in validate_canonical_frame(df_nan_core))


def test_schema_validates_categorical_nulls_materials_headgroups_and_provenance():
    """Regression test for P-063 & P-064: categorical NaNs, material/headgroup/provenance."""
    import pandas as pd

    base = {c: np.nan for c in REQUIRED_COLUMNS}
    base.update(
        {
            "row_id": "t_1",
            "source_corpus": "unit_test",
            "reference": "Test 2026",
            "compound_name": "Acetone",
            "smiles": "CC(=O)C",
            "inchikey": "CSCPPACGZOOCGX-UHFFFAOYSA-N",
            "smiles_repaired": False,
            "identity_valid": True,
            "mw_g_mol": 58.08,
            "d_bulk_25_m2_s": 1.1e-9,
            "d_bulk_source": "hayduk_laudie",
            "r_stokes_25_m": 2.2e-10,
            "a_pwp_25_m_pa_s": 3.0e-11,
            "a_pwp_source": "registry",
            "rp_registry_m": 4.2e-10,
            "ph": 7.0,
            "pressure_pa": 5.0e5,
            "temperature_source": "measured",
            "ionic_strength_source": "measured",
            "membrane_name": "NF270",
            "membrane_class": "loose-NF",
            "membrane_material": "pip_pa",
            "cell_type": "crossflow_flat",
            "input_tier": "T1",
            "pfas_headgroup": "none",
            "is_pfas": False,
            "is_censored": False,
        }
    )
    df = pd.DataFrame([base])
    assert validate_canonical_frame(df) == []

    # NaN in membrane_class must fail (previously silently ignored by dropna()!)
    df_nan_cls = df.copy()
    df_nan_cls["membrane_class"] = [np.nan]
    assert any("NaN/null values in categorical column membrane_class" in e for e in validate_canonical_frame(df_nan_cls))

    # Invalid membrane_material & pfas_headgroup & empty provenance must fail
    df_bad_cat = df.copy()
    df_bad_cat["membrane_material"] = ["bogus_polymer"]
    df_bad_cat["pfas_headgroup"] = ["bogus_head"]
    df_bad_cat["a_pwp_source"] = [""]
    errs = validate_canonical_frame(df_bad_cat)
    assert any("Invalid membrane_material" in e for e in errs)
    assert any("Invalid pfas_headgroup" in e for e in errs)
    assert any("empty/null provenance entries in a_pwp_source" in e for e in errs)


def test_schema_row_id_uniqueness_null_grouping_and_partial_column_reporting():
    """Regression test for P-065, P-067, P-068."""
    import pandas as pd

    base = {c: np.nan for c in REQUIRED_COLUMNS}
    base.update(
        {
            "row_id": "t_1",
            "source_corpus": "unit_test",
            "reference": "Test 2026",
            "compound_name": "Acetone",
            "smiles": "CC(=O)C",
            "inchikey": "CSCPPACGZOOCGX-UHFFFAOYSA-N",
            "smiles_repaired": False,
            "identity_valid": True,
            "mw_g_mol": 58.08,
            "d_bulk_25_m2_s": 1.1e-9,
            "d_bulk_source": "hayduk_laudie",
            "r_stokes_25_m": 2.2e-10,
            "a_pwp_25_m_pa_s": 3.0e-11,
            "a_pwp_source": "registry",
            "rp_registry_m": 4.2e-10,
            "ph": 7.0,
            "pressure_pa": 5.0e5,
            "temperature_source": "measured",
            "ionic_strength_source": "measured",
            "membrane_name": "NF270",
            "membrane_class": "loose-NF",
            "membrane_material": "pip_pa",
            "cell_type": "crossflow_flat",
            "input_tier": "T1",
            "pfas_headgroup": "none",
            "is_pfas": False,
            "is_censored": False,
        }
    )
    # Duplicate row_id + null reference must both be caught
    df_dup = pd.DataFrame([base, {**base, "reference": np.nan}])
    errs = validate_canonical_frame(df_dup)
    assert any("duplicate row_id" in e for e in errs)
    assert any("empty/null entries in required identifier column reference" in e for e in errs)

    # Missing column MUST NOT hide simultaneous SI bound violation on present columns (P-068)
    df_part = pd.DataFrame([base]).drop(columns=["doc_mg_l"])
    df_part["ph"] = [99.0]
    errs_part = validate_canonical_frame(df_part)
    assert any("Missing required canonical columns" in e for e in errs_part)
    assert any("SI bound violation in ph" in e for e in errs_part)

    # Optional crossflow_u_m_s is validated when present (catches cm/s or RPM!)
    df_u = pd.DataFrame([{**base, "crossflow_u_m_s": 250.0}])
    assert any("crossflow_u_m_s" in e for e in validate_canonical_frame(df_u))


def test_chemistry_salt_and_hydrate_prestrip_mw_validation():
    """Regression test for P-069: salts/hydrates must validate against pre-strip formula weight."""
    # Procaine hydrochloride: parent MW 236.31, HCl salt MW 272.77 (diff 36.46 > 27.3)
    rec_proc = resolve_chemistry(
        "Procaine hydrochloride",
        "CCN(CC)CCOC(=O)c1ccc(N)cc1.Cl",
        reported_mw=272.77,
    )
    assert rec_proc.identity_valid is True
    assert abs(rec_proc.mw_g_mol - 236.31) < 0.2

    # PFBS potassium salt: both with .[K+] in SMILES AND when cache stores neutral acid SMILES
    rec_pfbs = resolve_chemistry(
        "PFBS_K",
        "O=S(=O)([O-])C(F)(F)C(F)(F)C(F)(F)C(F)(F)F.[K+]",
        reported_mw=338.19,
    )
    assert rec_pfbs.identity_valid is True
    rec_pfbs_acid = resolve_chemistry(
        "PFBS_K",
        "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        reported_mw=338.19,
    )
    assert rec_pfbs_acid.identity_valid is True

    # Genuinely mismatched SMILES (wrong molecule, no salt/hydrate) must still fail!
    rec_bad = resolve_chemistry(
        "Bromoform",
        "CCC(CC)OC(=O)C(CC)CC",
        reported_mw=252.73,
        allow_repair=False,
    )
    assert rec_bad.identity_valid is False


def test_lebas_molar_volume_matches_textbook_benchmarks():
    """Regression test for P-071: exact LeBas (1915) / Poling-Prausnitz-O'Connell Table 11-3."""
    from rdkit import Chem
    from heatdraft.data.chemistry import estimate_lebas_molar_volume_cm3_mol

    benchmarks = [
        ("c1ccccc1", 96.0),          # Benzene: 6*14.8 + 6*3.7 - 15.0 = 96.0 (old gave 105.0!)
        ("c1ccc2ccccc2c1", 147.6),   # Naphthalene: 10*14.8 + 8*3.7 - 30.0 = 147.6
        ("CCO", 59.2),               # Ethanol: 2*14.8 + 6*3.7 + 7.4 = 59.2
        ("CC(=O)O", 63.8),           # Acetic acid: 2*14.8 + 4*3.7 + 7.4 + 12.0 = 63.8
        ("Nc1ccccc1", 110.2),        # Aniline: 6*14.8 + 7*3.7 + 10.5 - 15.0 = 110.2
        ("ClC(Cl)Cl", 92.3),         # Chloroform: 14.8 + 3.7 + 3*24.6 = 92.3
    ]
    for smi, expected in benchmarks:
        v = estimate_lebas_molar_volume_cm3_mol(Chem.MolFromSmiles(smi))
        assert abs(v - expected) < 0.2, f"{smi}: expected {expected}, got {v:.2f}"
    # 4-ring decrement (-8.5) check
    v_bl = estimate_lebas_molar_volume_cm3_mol(Chem.MolFromSmiles("C1CC(=O)N1"))
    assert abs(v_bl - (3 * 14.8 + 5 * 3.7 + 7.4 + 12.0 - 8.5)) < 0.2


def test_pfas_chain_handles_branched_ether_ultrashort_and_excludes_drugs():
    """Regression test for P-072: OBS, HFPO-DA, DONA, PFMOPrA, TFA vs Fluoxetine/Ofloxacin."""
    # Ether-PFAS: HFPO-DA (GenX, 5 F-C), DONA (6 F-C), PFMOPrA (3 F-C)
    genx = resolve_chemistry("HFPO-DA", "C(=O)(C(C(F)(F)F)(OC(C(C(F)(F)F)(F)F)(F)F)F)O")
    assert genx.is_pfas is True and genx.pfas_n_cf2 == 5
    dona = resolve_chemistry("DONA", "C(C(C(=O)O)(F)F)(OC(C(C(OC(F)(F)F)(F)F)(F)F)(F)F)F")
    assert dona.is_pfas is True and dona.pfas_n_cf2 == 6
    pfmopra = resolve_chemistry("PFMOPrA", "C(=O)(C(C(OC(F)(F)F)(F)F)(F)F)O")
    assert pfmopra.is_pfas is True and pfmopra.pfas_n_cf2 == 3

    # Branched -CF- PFAS: OBS
    obs = resolve_chemistry(
        "OBS",
        "C1=CC(=CC=C1OC(=C(C(C(F)(F)F)(C(F)(F)F)F)C(C(F)(F)F)(C(F)(F)F)F)F)S(=O)(=O)O",
    )
    assert obs.is_pfas is True and obs.pfas_n_cf2 >= 3

    # Ultrashort C1/C2 PFAS: TFA, TFMS, PFPrA
    tfa = resolve_chemistry("TFA", "O=C(O)C(F)(F)F")
    tfms = resolve_chemistry("TFMS", "O=S(=O)(O)C(F)(F)F")
    pfpra = resolve_chemistry("PFPrA", "O=C(O)C(F)(F)C(F)(F)F")
    assert tfa.is_pfas is True and tfa.pfas_n_cf2 == 1
    assert tfms.is_pfas is True and tfms.pfas_n_cf2 == 1
    assert pfpra.is_pfas is True and pfpra.pfas_n_cf2 == 2

    # Non-PFAS fluorinated drugs MUST remain is_pfas=False
    oflox = resolve_chemistry("Ofloxacin", "CC1COc2c(N3CCN(C)CC3)c(F)cc3c(=O)c(C(=O)O)cn1c23")
    fluox = resolve_chemistry("Fluoxetine", "CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1")
    assert oflox.is_pfas is False and oflox.pfas_n_cf2 == 0
    assert fluox.is_pfas is False and fluox.pfas_n_cf2 == 1


def test_strip_salts_neutralizes_charges_and_prefers_organic_over_heavy_counterion():
    """Regression test for P-073: neutralize [O-]/[NH3+], pick carbon analyte over heavy I-/PF6-."""
    # Deprotonated PFPrS [O-] must match neutral PFPrS OH identically
    r_anion = resolve_chemistry("PFPrS", "O=S(=O)([O-])C(F)(F)C(F)(F)C(F)(F)F")
    r_acid = resolve_chemistry("PFPrS", "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)F")
    assert r_anion.inchikey == r_acid.inchikey
    assert r_anion.canonical_smiles == r_acid.canonical_smiles
    assert abs(r_anion.crippen_logp - r_acid.crippen_logp) < 1e-6

    # Small organic amine + heavy inorganic counterion PF6- (7 heavy atoms vs 2!) must keep organic amine
    r_salt = resolve_chemistry("Methylamine PF6", "C[NH3+].F[P-](F)(F)(F)(F)F")
    assert r_salt.canonical_smiles == "CN"
    assert abs(r_salt.mw_g_mol - 31.057) < 0.1


def test_pfas_headgroup_smarts_precision():
    """Regression test for P-074: exact sulfonate/sulfonamide/phosphonate/ether/carboxylate SMARTS."""
    assert resolve_chemistry("PFOS", "O=S(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F").pfas_headgroup == "sulfonate"
    assert resolve_chemistry("PFBSAm", "CN(C)CCCNS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F").pfas_headgroup == "sulfonamide"
    assert resolve_chemistry("PFOPA", "O=P(O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F").pfas_headgroup == "phosphonate"
    assert resolve_chemistry("HFPO-DA", "C(=O)(C(C(F)(F)F)(OC(C(C(F)(F)F)(F)F)(F)F)F)O").pfas_headgroup == "ether"
    assert resolve_chemistry("PFOA", "O=C(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F").pfas_headgroup == "carboxylate"
    # Methyl perfluorobutanoate (an ESTER, not carboxylic acid!) must NOT match carboxylate
    ester = resolve_chemistry("Methyl PFBA", "COC(=O)C(F)(F)C(F)(F)C(F)(F)F")
    assert ester.is_pfas is True and ester.pfas_headgroup == "other_pfas"


def test_chemistry_edge_guards_inchikey14_and_normalization():
    """Regression test for P-075 through P-081."""
    from heatdraft.data.chemistry import normalize_compound_name

    # P-079: None/NaN normalization, internal whitespace collapse, corpus synonyms
    assert normalize_compound_name(None) == ""
    assert normalize_compound_name(float("nan")) == ""
    assert normalize_compound_name("  Benzyl   alcohol  ") == "Benzyl alcohol"
    assert normalize_compound_name("Propanolol") == "Propranolol"
    assert normalize_compound_name("per\ufb02uorooctane sulfonate") == "PFOS"

    # P-075: Small molecule tolerance catches >10% / >5 Da mismatch (Urea 60 Da vs Acetone 58 Da ok, vs 80 Da fails)
    bad_small = resolve_chemistry("Formaldehyde", "CC(=O)C", reported_mw=30.03, allow_repair=False)
    assert bad_small.identity_valid is False

    # P-076: 14-char connectivity InChIKey exposed on ChemRecord
    rec = resolve_chemistry("Acetone", "CC(=O)C", reported_mw=58.08)
    assert len(rec.inchikey_14) == 14 and rec.inchikey.startswith(rec.inchikey_14)

    # P-077 & P-078: NaN / non-numeric / <=0 guards never crash or return negative radii
    assert math.isnan(hayduk_laudie_d25_m2_s(float("nan")))
    assert math.isnan(stokes_einstein_radius_m(0.0))
    assert math.isnan(stokes_einstein_radius_m(-1e-9))
    rec_str_mw = resolve_chemistry("Acetone", "CC(=O)C", reported_mw="N/A")
    assert rec_str_mw.identity_valid is True
    rec_inf_mw = resolve_chemistry("Unknown", "", reported_mw=float("inf"))
    assert math.isnan(rec_inf_mw.mw_g_mol)
