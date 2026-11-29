"""Milestone 1 tests: data hygiene, SMILES repair, diffusivity units, membrane registry, and canonical loaders."""

import math

import numpy as np
import pytest

from heatdraft.data.chemistry import (
    harmonize_diffusivity_si,
    hayduk_laudie_d25_m2_s,
    resolve_chemistry,
    stokes_einstein_radius_m,
)
from heatdraft.data.loaders import load_nature_dataset, load_pfas_external_dataset
from heatdraft.data.membrane_registry import lookup_membrane
from heatdraft.data.schema import REQUIRED_COLUMNS, validate_canonical_frame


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


def test_membrane_registry_fixes_mislabeled_nf():
    spec_hl, prov = lookup_membrane("HL", fallback_type="RO", fallback_mwco_da=190.0)
    assert prov == "registry"
    assert spec_hl.membrane_class == "tight-NF"
    assert spec_hl.a_pwp_lmh_bar > 8.0

    spec_nf270, prov2 = lookup_membrane("NF270")
    assert prov2 == "registry"
    assert spec_nf270.membrane_class == "loose-NF"
    assert spec_nf270.iep < 3.6


def test_nature_dataset_loads_clean_and_passes_all_hygiene_gates():
    df = load_nature_dataset(validate=True)
    assert len(df) == 1501
    assert list(df.columns) == list(REQUIRED_COLUMNS)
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


def test_pfas_external_dataset_loads_into_identical_schema():
    df = load_pfas_external_dataset(uncensored_only=True, verify_sha256=True, validate=True)
    assert len(df) == 2210
    assert list(df.columns) == list(REQUIRED_COLUMNS)
    assert validate_canonical_frame(df, strict_chemistry=False) == []

    # Verify real measured physics columns are preserved
    assert (df["a_pwp_source"] == "measured").mean() > 0.99
    assert (df["ionic_strength_source"] == "measured").mean() > 0.95
    assert (df["temperature_source"] == "measured").mean() > 0.80
    assert df["is_pfas"].all()
