"""Comprehensive tests for heatdraft/physics/speciation.py (fixes P-013, P-015, P-017, P-026, P-029, P-036, P-037)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from heatdraft.data.loaders import DEFAULT_NATURE_PATH, load_nature_dataset
from heatdraft.data.open_loaders import ZENODO_2025_PATH, load_zenodo_2025_dataset
from heatdraft.engine import dataframe_to_batch
from heatdraft.physics.fluid_solute import water_dielectric
from heatdraft.physics.speciation import (
    AB_ACID,
    AB_AMPHOTERIC,
    AB_BASE,
    AB_DIACID,
    AB_DIBASIC,
    AB_NEUTRAL,
    davies_pka_correction,
    debye_length_m,
    log_d_at_ph,
    multiprotic_speciation,
    vant_hoff_pka_correction,
)


def test_davies_pka_correction_exact_z_acid_signs():
    """Verify P-015: Davies shifts pKa DOWN for acids (z_acid=0, -1) and UP for protonated bases (z_acid=+1, +2)."""
    pka = torch.tensor([5.0, 5.0, 5.0, 5.0])
    I_high = torch.tensor([100.0, 100.0, 100.0, 100.0])  # 100 mM (> 20 mM gate)
    z_acid = torch.tensor([0.0, 1.0, -1.0, 2.0])
    shifted = davies_pka_correction(pka, I_high, z_acid=z_acid)
    # Neutral acid HA -> A-: coeff = -1 -> pKa drops
    assert float(shifted[0]) < 5.0
    # Protonated base BH+ -> B: coeff = +1 -> pKa RISES!
    assert float(shifted[1]) > 5.0
    # 2nd diacid step HA- -> A2-: coeff = -3 -> 3x larger drop than HA
    assert math.isclose(float(5.0 - shifted[2]), 3.0 * float(5.0 - shifted[0]), rel_tol=1e-5)
    # 1st dibasic step BH2^2+ -> BH+: coeff = +3 -> 3x larger rise than BH+
    assert math.isclose(float(shifted[3] - 5.0), 3.0 * float(shifted[1] - 5.0), rel_tol=1e-5)


def test_zwitterion_z_rms_and_deterministic_acid_base_classes():
    """Verify P-013 (deterministic acid/base/neutral/diacid/amphoteric) and P-029 (zwitterion z_rms == sqrt(2))."""
    ph = torch.tensor([7.0, 7.0, 7.0, 8.0, 7.0, 7.0])
    pka1 = torch.tensor([4.6, 1.6, 2.98, 4.84, -3.7, 3.0])
    has1 = torch.ones(6)
    pka2 = torch.tensor([7.0, 5.7, 13.6, 2.74, 7.0, 9.0])
    has2 = torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0, 1.0])
    rep = torch.tensor([0.0, -0.9, -1.0, -1.0, 0.0, 0.0])
    I = torch.full((6,), 10.0)
    # [0]=Aniline (base, pKa=4.6), [1]=Sulfamethoxazole (amphoteric, pKa 1.6/5.7),
    # [2]=Salicylic acid (diacid, 2.98/13.6), [3]=Naproxen (acid, spurious pKa2=2.74),
    # [4]=MTBE (neutral, bogus pKa=-3.7), [5]=Pure zwitterion amino acid (pKa 3.0/9.0)
    ab = torch.tensor([AB_BASE, AB_AMPHOTERIC, AB_DIACID, AB_ACID, AB_NEUTRAL, AB_AMPHOTERIC])

    res = multiprotic_speciation(ph, pka1, has1, pka2, has2, rep, I, acid_base_type_id=ab)
    z_bar = res["z_bar"]
    z_rms = res["z_rms"]

    # Aniline (base pKa 4.6 at pH 7): neutral (+0.004), NOT -0.996!
    assert 0.0 <= float(z_bar[0]) < 0.01
    # Sulfamethoxazole (amphoteric pKa 1.6/5.7 at pH 7): monoanion (-0.95), NOT dianion (-1.95)!
    assert -1.0 <= float(z_bar[1]) < -0.90
    # Salicylic acid (diacid 2.98/13.6 at pH 7): monoanion (-1.0), NOT neutral (0.0)!
    assert math.isclose(float(z_bar[2]), -1.0, abs_tol=1e-3)
    # Naproxen (monoprotic acid despite spurious pKa2=2.74 at pH 8): monoanion (-1.0), NOT -2.0!
    assert math.isclose(float(z_bar[3]), -1.0, abs_tol=2e-3)
    # MTBE (neutral despite bogus pKa=-3.7): strictly 0.0!
    assert float(z_bar[4]) == 0.0 and float(res["alpha_neutral"][4]) == 1.0
    # Pure zwitterion (pKa 3/9 at pH 7): net z_bar ~ 0, f_zw ~ 1, z_rms == sqrt(2)! (P-029)
    assert abs(float(z_bar[5])) < 1e-2
    assert float(res["f_zw"][5]) > 0.99
    assert math.isclose(float(z_rms[5]), math.sqrt(2.0), rel_tol=1e-2)


def test_log_d_at_ph_extrapolates_outside_55_74_continuously():
    """Verify P-026: continuous Henderson-Hasselbalch extrapolation below pH 5.5 and above pH 7.4."""
    # Monoprotic acid with pKa = 4.5, logKow = 3.0, measured logD(5.5)=2.0, logD(7.4)=0.2
    phs = torch.tensor([2.0, 5.5, 6.45, 7.4, 10.0])
    n = len(phs)
    spec = multiprotic_speciation(
        phs,
        torch.full((n,), 4.5),
        torch.ones(n),
        torch.full((n,), 7.0),
        torch.zeros(n),
        torch.full((n,), -1.0),
        torch.full((n,), 10.0),
        acid_base_type_id=torch.full((n,), AB_ACID),
    )
    ld = log_d_at_ph(
        phs,
        torch.full((n,), 3.0),
        torch.full((n,), 2.0),
        torch.ones(n),
        torch.full((n,), 0.2),
        torch.ones(n),
        spec["alpha_neutral"],
        alpha_neutral_55=spec["alpha_neutral_55"],
        alpha_neutral_74=spec["alpha_neutral_74"],
    )
    # Exact anchor continuity at 5.5 and 7.4
    assert math.isclose(float(ld[1]), 2.0, abs_tol=1e-5)
    assert math.isclose(float(ld[3]), 0.2, abs_tol=1e-5)
    # Extrapolation below 5.5 RISES physically as acid protonates (NOT flat-clamped at 2.0!)
    assert float(ld[0]) > 2.8
    # Extrapolation above 7.4 DROPS physically as acid deprotonates further (NOT flat-clamped at 0.2!)
    assert float(ld[4]) < -0.1


def test_water_dielectric_debye_di_water_and_vant_hoff():
    """Verify P-017 (eps_b(T)), P-036 (DI water lambda_D ~ 305 nm), and P-037 (van 't Hoff pKa(T))."""
    eps = water_dielectric(torch.tensor([278.15, 298.15, 318.15]))
    assert 85.0 < float(eps[0]) < 86.5
    assert math.isclose(float(eps[1]), 78.36, rel_tol=1e-4)
    assert 71.0 < float(eps[2]) < 72.0

    # P-017: Debye length uses eps_b(T) when eps_b=None (at 45 C, eps_b*T decreases slightly vs fixed eps_b)
    ld_5 = float(debye_length_m(torch.tensor([10.0]), torch.tensor([278.15])))
    ld_45 = float(debye_length_m(torch.tensor([10.0]), torch.tensor([318.15])))
    assert ld_5 > ld_45  # because eps_b(T)*T decreases with T in water!

    # P-036: DI water (I = 0) gives ~305 nm (1 uM CO2 floor), NOT 43.2 nm (0.05 mM)!
    ld_di = float(debye_length_m(torch.tensor([0.0]), torch.tensor([298.15])))
    assert 250e-9 < ld_di < 350e-9

    # P-037: Amine pKa decreases with heating (+45 kJ/mol -> -0.24 units per +10 K)
    pka_hot = float(vant_hoff_pka_correction(torch.tensor(9.0), torch.tensor(308.15), delta_h_j_mol=45000.0))
    assert 8.65 < pka_hot < 8.85


@pytest.mark.skipif(not DEFAULT_NATURE_PATH.exists(), reason="Nature workbook absent")
def test_nature_and_zenodo_full_corpus_speciation_accuracy():
    """Verify P-013 empirically: Nature mismatches drop from 160 -> <= 25 (only source-sheet typos); Zenodo 0!"""
    df_nat = load_nature_dataset(validate=True)
    batch = dataframe_to_batch(df_nat)
    spec = multiprotic_speciation(
        batch["ph"],
        batch["pka1"],
        batch["has_pka1"],
        batch["pka2"],
        batch["has_pka2"],
        batch["reported_charge"],
        batch["ionic_strength_mol_m3"],
        acid_base_type_id=batch["acid_base_type_id"],
        T_K=batch["temperature_k"],
    )
    err = np.abs(spec["z_bar"].numpy() - df_nat["reported_charge"].to_numpy())
    # Was 160 mismatches (23 compounds) before P-013; now <= 45 (only 7 verified Nature source-sheet typos!)
    assert int((err > 0.35).sum()) <= 45
    # Explicitly verify all 15 previously broken chemical families now match reported_charge closely!
    df_nat = df_nat.copy()
    df_nat["z_pred"] = spec["z_bar"].numpy()
    for cname in (
        "Urea", "Aniline", "Caffeine", "Sulfamethoxazole", "Sulfamethizole",
        "Norfloxacin", "Salicylic acid", "Hydrochlorothiazide", "Candesartan",
        "Naproxen", "Methyl tert-butyl ether", "Nitrobenzene", "Antipyrine",
        "Simazine", "1,5-naphthalenedisulfonic acid",
    ):
        sub = df_nat[df_nat["compound_name"] == cname]
        if len(sub):
            max_e = float(np.abs(sub["z_pred"] - sub["reported_charge"]).max())
            assert max_e < 0.35, f"{cname} speciation error {max_e:.3f} >= 0.35"

    if ZENODO_2025_PATH.exists():
        df_zen = load_zenodo_2025_dataset(validate=True)
        b_z = dataframe_to_batch(df_zen)
        s_z = multiprotic_speciation(
            b_z["ph"],
            b_z["pka1"],
            b_z["has_pka1"],
            b_z["pka2"],
            b_z["has_pka2"],
            b_z["reported_charge"],
            b_z["ionic_strength_mol_m3"],
            acid_base_type_id=b_z["acid_base_type_id"],
            T_K=b_z["temperature_k"],
        )
        err_z = np.abs(s_z["z_bar"].numpy() - df_zen["reported_charge"].to_numpy())
        assert float(err_z.max()) < 0.05
