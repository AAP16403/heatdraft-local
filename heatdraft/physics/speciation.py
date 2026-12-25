"""Stage 2: Aqueous chemistry, multiprotic speciation, logD(pH), and Debye length (Hub 3).

Pure differentiable PyTorch implementations of EQUATION_SEQUENCE.md (Stage 2).
SI units throughout.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from heatdraft.constants import EPS_BULK_WATER_25, EPSILON_0, FARADAY, R_GAS, T_REF_K
from heatdraft.physics.fluid_solute import water_dielectric

# Deterministic acid/base class IDs produced by chemistry.classify_acid_base_type (fixes P-013)
AB_UNKNOWN: int = 0
AB_NEUTRAL: int = 1
AB_ACID: int = 2
AB_BASE: int = 3
AB_AMPHOTERIC: int = 4
AB_DIACID: int = 5
AB_DIBASIC: int = 6
AB_INORGANIC: int = 7
AB_AMPHOLYTE_NEUTRAL: int = 8  # weak base and weaker acid: uncharged between the two pKa values (sulfonamides)

ACID_BASE_TYPE_MAP: dict[str, int] = {
    "unknown": AB_UNKNOWN,
    "neutral": AB_NEUTRAL,
    "acid": AB_ACID,
    "base": AB_BASE,
    "amphoteric": AB_AMPHOTERIC,
    "diacid": AB_DIACID,
    "dibasic": AB_DIBASIC,
    "inorganic_ion": AB_INORGANIC,
    "ampholyte_neutral": AB_AMPHOLYTE_NEUTRAL,
}


def vant_hoff_pka_correction(
    pka_25: Tensor,
    T_K: Tensor | None,
    delta_h_j_mol: Tensor | float = 0.0,
) -> Tensor:
    """Van 't Hoff temperature correction to pKa (EQUATION_SEQUENCE.md Stage 2, P-037).

    pKa(T) = pKa(298.15) + (delta_H / (ln(10) * R)) * (1/T - 1/298.15).
    Carboxylic/sulfonic acids have |delta_H| < 5 kJ/mol (~0 shift); protonated amines
    typically have delta_H ~ +45 kJ/mol (-0.024 pKa units/K).
    """
    if T_K is None:
        return pka_25
    return pka_25 + (delta_h_j_mol / (math.log(10.0) * R_GAS)) * (1.0 / T_K - 1.0 / T_REF_K)


def davies_pka_correction(
    pka: Tensor,
    ionic_strength_mol_m3: Tensor,
    z_acid: Tensor | float = 0.0,
    T_K: Tensor | None = None,
) -> Tensor:
    """N20: Davies activity correction to pKa, gated on I > 20 mM (20 mol/m^3) (fixes P-015).

    pKa' = pKa + (2*z_acid - 1) * A_DH(T) * (sqrt(I_M)/(1 + sqrt(I_M)) - 0.3 * I_M),
    where z_acid is the formal charge of the protonated (acidic) species:
      - neutral acid HA -> A- + H+:     z_acid =  0  -> coeff = -1
      - protonated base BH+ -> B + H+:  z_acid = +1  -> coeff = +1
      - 2nd diacid step HA- -> A2- + H+: z_acid = -1 -> coeff = -3
      - 1st dibasic step BH2^2+ -> BH+: z_acid = +2  -> coeff = +3
    """
    I_M = torch.clamp(ionic_strength_mol_m3 * 1.0e-3, min=0.0, max=0.5)
    sqrt_I = torch.sqrt(I_M + 1e-12)
    if T_K is not None:
        eps_T = water_dielectric(T_K)
        a_dh = 0.509 * torch.pow((EPS_BULK_WATER_25 * T_REF_K) / (eps_T * T_K), 1.5)
    else:
        a_dh = 0.509
    davies = a_dh * (sqrt_I / (1.0 + sqrt_I) - 0.3 * I_M)
    active = (ionic_strength_mol_m3 > 20.0).to(pka.dtype)
    return pka + active * (2.0 * z_acid - 1.0) * davies


def _eval_speciation_at_ph(
    ph: Tensor,
    pka1: Tensor,
    has_pka1: Tensor,
    pka2: Tensor,
    has_pka2: Tensor,
    reported_charge: Tensor,
    ionic_strength_mol_m3: Tensor,
    acid_base_type_id: Tensor | None,
    T_K: Tensor | None,
) -> dict[str, Tensor]:
    """Internal multiprotic Henderson-Hasselbalch evaluator with exact Davies z_acid and RDKit class routing."""
    dtype = ph.dtype
    ln10 = math.log(10.0)
    both_pka = (has_pka1 > 0.5) & (has_pka2 > 0.5)
    has1 = has_pka1 > 0.5
    only1 = has1 & (~both_pka)

    # Resolve functional-group class (deterministic RDKit class when provided, legacy fallback when AB_UNKNOWN/None)
    if acid_base_type_id is not None:
        ab = acid_base_type_id.to(torch.long)
    else:
        ab = torch.full(ph.shape, AB_UNKNOWN, dtype=torch.long, device=ph.device)

    is_known = ab != AB_UNKNOWN
    is_neutral = ab == AB_NEUTRAL
    is_inorg = ab == AB_INORGANIC
    is_acid_cls = ab == AB_ACID
    is_base_cls = ab == AB_BASE
    is_ampho_cls = (ab == AB_AMPHOTERIC) | (ab == AB_AMPHOLYTE_NEUTRAL)
    is_diacid_cls = ab == AB_DIACID
    is_dibasic_cls = ab == AB_DIBASIC

    # Exact van 't Hoff enthalpy: protonated amines (~+45 kJ/mol), acids (~0 kJ/mol)
    dh_base = torch.full_like(ph, 45000.0)
    dh_zero = torch.zeros_like(ph)

    # --- Diprotic ordered pKa pairs with exact step-specific Davies z_acid (P-015) ---
    pka_lo_raw = torch.minimum(pka1, pka2)
    pka_hi_raw = torch.maximum(pka1, pka2)

    # Legacy fallback when acid_base_type_id is AB_UNKNOWN:
    legacy_ampho = (reported_charge > -0.5) | ((pka_lo_raw < 5.5) & (pka_hi_raw > 6.5))
    use_ampho_2 = torch.where(is_known, is_ampho_cls, legacy_ampho)
    use_diacid_2 = torch.where(is_known, is_diacid_cls, ~legacy_ampho)
    use_dibasic_2 = is_known & is_dibasic_cls

    # Step 1 (lo) & Step 2 (hi) z_acid for Davies (P-015):
    #   amphoteric: H2A+ -> HA(zw) [z_acid=+1], HA(zw) -> A- [z_acid=0]
    #   diacid:     H2A  -> HA-    [z_acid=0],  HA-    -> A2- [z_acid=-1]
    #   dibasic:    BH2^2+ -> BH+  [z_acid=+2], BH+    -> B   [z_acid=+1]
    z_acid_lo = torch.where(
        use_dibasic_2,
        torch.full_like(ph, 2.0),
        torch.where(use_ampho_2, torch.ones_like(ph), torch.zeros_like(ph)),
    )
    z_acid_hi = torch.where(
        use_dibasic_2,
        torch.ones_like(ph),
        torch.where(use_diacid_2, torch.full_like(ph, -1.0), torch.zeros_like(ph)),
    )
    dh_lo = torch.where(use_dibasic_2, dh_base, dh_zero)
    dh_hi = torch.where(use_dibasic_2 | use_ampho_2, dh_base, dh_zero)

    pka_lo = davies_pka_correction(
        vant_hoff_pka_correction(pka_lo_raw, T_K, dh_lo),
        ionic_strength_mol_m3,
        z_acid=z_acid_lo,
        T_K=T_K,
    )
    pka_hi = davies_pka_correction(
        vant_hoff_pka_correction(pka_hi_raw, T_K, dh_hi),
        ionic_strength_mol_m3,
        z_acid=z_acid_hi,
        T_K=T_K,
    )

    l0 = torch.zeros_like(ph)
    l1 = torch.clamp((ph - pka_lo) * ln10, -40.0, 40.0)
    l2 = torch.clamp((2.0 * ph - pka_lo - pka_hi) * ln10, -40.0, 40.0)
    lmax = torch.maximum(l0, torch.maximum(l1, l2))
    e0, e1, e2 = torch.exp(l0 - lmax), torch.exp(l1 - lmax), torch.exp(l2 - lmax)
    denom = e0 + e1 + e2 + 1e-30
    a0, a1, a2 = e0 / denom, e1 / denom, e2 / denom

    # Amphoteric (+1, 0/zw, -1) with exact zwitterion z_rms^2 = 2.0 (two unit poles, P-029!)
    is_zw_pair = use_ampho_2 & (pka_lo < 6.5) & (pka_hi > 5.5) & (ab != AB_AMPHOLYTE_NEUTRAL)
    f_zw_2 = torch.where(is_zw_pair, a1, torch.zeros_like(a1))
    z_bar_ampho = a0 - a2
    z2_ampho = a0 * 1.0 + a1 * torch.where(is_zw_pair, torch.full_like(a1, 2.0), torch.zeros_like(a1)) + a2 * 1.0

    # Diacid (0, -1, -2)
    z_bar_diacid = -a1 - 2.0 * a2
    z2_diacid = a1 * 1.0 + a2 * 4.0

    # Dibasic (+2, +1, 0)
    z_bar_dibasic = 2.0 * a0 + a1
    z2_dibasic = a0 * 4.0 + a1 * 1.0

    z_bar_2 = torch.where(use_dibasic_2, z_bar_dibasic, torch.where(use_ampho_2, z_bar_ampho, z_bar_diacid))
    z_rms_2 = torch.sqrt(
        torch.where(use_dibasic_2, z2_dibasic, torch.where(use_ampho_2, z2_ampho, z2_diacid)) + 1e-12
    )
    alpha_neut_2 = torch.where(use_dibasic_2, a2, torch.where(use_ampho_2, a1, a0))

    # --- Monoprotic acid (HA <-> A-) or base (BH+ <-> B) with exact Davies z_acid (P-013, P-015) ---
    # Deterministic class overrides legacy `reported_charge > 0.05` heuristic!
    # Also for known single-site acid (e.g. Naproxen with spurious pka2), force monoprotic even if both_pka!
    is_mono_base = torch.where(
        is_base_cls | is_dibasic_cls,
        torch.ones_like(ph, dtype=torch.bool),
        torch.where(
            is_acid_cls | is_diacid_cls,
            torch.zeros_like(ph, dtype=torch.bool),
            reported_charge > 0.05,
        ),
    )
    z_acid_mono = torch.where(is_mono_base, torch.ones_like(ph), torch.zeros_like(ph))
    dh_mono = torch.where(is_mono_base, dh_base, dh_zero)
    pka1_mono = davies_pka_correction(
        vant_hoff_pka_correction(pka1, T_K, dh_mono),
        ionic_strength_mol_m3,
        z_acid=z_acid_mono,
        T_K=T_K,
    )
    expo = torch.clamp((pka1_mono - ph) * ln10, -40.0, 40.0)
    f_prot = torch.sigmoid(expo)
    f_deprot = 1.0 - f_prot

    # Symmetric disulfonic diacids with only 1 listed pKa (e.g. 1,5-naphthalenedisulfonic acid, reported_charge <= -1.5)
    sym_diacid_mult = torch.where(
        is_diacid_cls & (~both_pka) & (reported_charge < -1.5),
        torch.full_like(ph, 2.0),
        torch.ones_like(ph),
    )
    z_bar_1 = torch.where(is_mono_base, f_prot, -sym_diacid_mult * f_deprot)
    z_rms_1 = torch.sqrt(
        torch.where(is_mono_base, f_prot, (sym_diacid_mult ** 2) * f_deprot) + 1e-12
    )
    alpha_neut_1 = torch.where(is_mono_base, f_deprot, f_prot)

    # --- Fallback (no pKa or inorganic ion): use reported_charge safely ---
    z_rep = torch.clamp(reported_charge, -3.0, 3.0)
    z_bar_0 = z_rep
    z_rms_0 = torch.abs(z_rep)
    alpha_neut_0 = torch.clamp(1.0 - torch.abs(z_rep), 0.0, 1.0)

    # Combine branches:
    #   1) Known neutral -> strictly uncharged (0, 0, 0, 1.0), immune to bogus oxonium/ester sheet pKas!
    #   2) Known inorganic ion -> reported_charge directly
    #   3) Known single-site acid or base -> monoprotic using pka1 (immune to spurious pka2 like Naproxen!)
    #   4) Diprotic (both_pka) for amphoteric / diacid / dibasic / unknown -> 3-species partition
    #   5) Monoprotic (only1) -> 2-species partition
    #   6) No pKa -> reported_charge fallback
    use_diprotic = both_pka & (~is_acid_cls) & (~is_base_cls)
    use_monoprotic = has1 & (~use_diprotic)

    z_bar = torch.where(use_diprotic, z_bar_2, torch.where(use_monoprotic, z_bar_1, z_bar_0))
    z_rms = torch.where(use_diprotic, z_rms_2, torch.where(use_monoprotic, z_rms_1, z_rms_0))
    f_zw = torch.where(use_diprotic, f_zw_2, torch.zeros_like(ph))
    alpha_neutral = torch.where(use_diprotic, alpha_neut_2, torch.where(use_monoprotic, alpha_neut_1, alpha_neut_0))

    # Override for deterministic neutral and inorganic classes
    z_bar = torch.where(is_neutral, torch.zeros_like(ph), torch.where(is_inorg, z_bar_0, z_bar))
    z_rms = torch.where(is_neutral, torch.zeros_like(ph), torch.where(is_inorg, z_rms_0, z_rms))
    f_zw = torch.where(is_neutral | is_inorg, torch.zeros_like(ph), f_zw)
    alpha_neutral = torch.where(is_neutral, torch.ones_like(ph), torch.where(is_inorg, alpha_neut_0, alpha_neutral))

    return {
        "z_bar": z_bar.to(dtype),
        "z_rms": z_rms.to(dtype),
        "f_zw": f_zw.to(dtype),
        "alpha_neutral": alpha_neutral.to(dtype),
    }


def multiprotic_speciation(
    ph: Tensor,
    pka1: Tensor,
    has_pka1: Tensor,
    pka2: Tensor,
    has_pka2: Tensor,
    reported_charge: Tensor,
    ionic_strength_mol_m3: Tensor,
    acid_base_type_id: Tensor | None = None,
    T_K: Tensor | None = None,
) -> dict[str, Tensor]:
    """Handbook #36 / N18-N19: Exact multiprotic Henderson-Hasselbalch speciation (P-013, P-015, P-029, P-037).

    Uses deterministic RDKit acid/base classification (`acid_base_type_id`) when provided,
    exact species-dependent Davies `z_acid` corrections, optional van 't Hoff `pKa(T)` shifts,
    and exact zwitterion `z_rms = sqrt(2)` for dipole Born solvation.

    Returns dict with keys: z_bar, z_rms, f_zw, alpha_neutral, alpha_neutral_55, alpha_neutral_74.
    """
    out = _eval_speciation_at_ph(
        ph, pka1, has_pka1, pka2, has_pka2, reported_charge, ionic_strength_mol_m3, acid_base_type_id, T_K
    )
    # Also evaluate neutral fractions at reference pH 5.5 and 7.4 for exact logD(pH) extrapolation (P-026)
    out_55 = _eval_speciation_at_ph(
        torch.full_like(ph, 5.5),
        pka1, has_pka1, pka2, has_pka2, reported_charge, ionic_strength_mol_m3, acid_base_type_id, T_K,
    )
    out_74 = _eval_speciation_at_ph(
        torch.full_like(ph, 7.4),
        pka1, has_pka1, pka2, has_pka2, reported_charge, ionic_strength_mol_m3, acid_base_type_id, T_K,
    )
    out["alpha_neutral_55"] = out_55["alpha_neutral"]
    out["alpha_neutral_74"] = out_74["alpha_neutral"]
    return out


def log_d_at_ph(
    ph: Tensor,
    log_kow: Tensor,
    log_d_55: Tensor,
    has_log_d_55: Tensor,
    log_d_74: Tensor,
    has_log_d_74: Tensor,
    alpha_neutral: Tensor,
    alpha_neutral_55: Tensor | None = None,
    alpha_neutral_74: Tensor | None = None,
) -> Tensor:
    """pH-dependent octanol-water distribution coefficient logD(pH) (fixes P-026).

    When both logD(5.5) and logD(7.4) are present:
      - Inside [5.5, 7.4]: linear interpolation between measured anchor points.
      - Outside [5.5, 7.4]: continuous Henderson-Hasselbalch shift relative to the nearest
        anchor (using alpha_neutral at pH vs pH 5.5/7.4) instead of flat clamping!
    Otherwise computes logD(pH) = logKow + log10(alpha_neutral + 1e-3 * (1 - alpha_neutral)).
    """
    both_d = (has_log_d_55 > 0.5) & (has_log_d_74 > 0.5)
    t = torch.clamp((ph - 5.5) / (7.4 - 5.5), 0.0, 1.0)
    logd_interp = log_d_55 + t * (log_d_74 - log_d_55)

    # Ionized species partition ~10^-3 less into octanol than neutral species
    def _hh_shift(alpha: Tensor) -> Tensor:
        return torch.log10(torch.clamp(alpha + 1.0e-3 * (1.0 - alpha), min=1e-4))

    hh_cur = _hh_shift(alpha_neutral)
    if alpha_neutral_55 is not None and alpha_neutral_74 is not None:
        extrap_lo = log_d_55 + (hh_cur - _hh_shift(alpha_neutral_55))
        extrap_hi = log_d_74 + (hh_cur - _hh_shift(alpha_neutral_74))
        logd_anchored = torch.where(
            ph < 5.5,
            extrap_lo,
            torch.where(ph > 7.4, extrap_hi, logd_interp),
        )
    else:
        logd_anchored = logd_interp

    logd_hh = log_kow + hh_cur
    return torch.where(both_d, logd_anchored, logd_hh)


def debye_length_m(
    ionic_strength_mol_m3: Tensor,
    T_K: Tensor,
    eps_b: Tensor | float | None = None,
) -> Tensor:
    """Handbook #35 / N17: Debye screening length lambda_D = sqrt(eps_b(T) * eps_0 * R * T / (2 F^2 I)) [m].

    Fixes P-017 (uses temperature-dependent water_dielectric(T_K) when eps_b is None)
    and P-036 (lowers DI-water CO2 floor from 0.05 to 1e-3 mol/m^3 -> lambda_D ~ 305 nm).
    CRITICAL: Always evaluated on background ionic strength I [mol/m^3], NEVER trace solute C_feed.
    """
    eps_eff = water_dielectric(T_K) if eps_b is None else eps_b
    I_safe = torch.clamp(ionic_strength_mol_m3, min=1.0e-3)  # floor 1 uM (CO2-equilibrated DI water ~2 uM)
    return torch.sqrt((eps_eff * EPSILON_0 * R_GAS * T_K) / (2.0 * (FARADAY ** 2) * I_safe))
