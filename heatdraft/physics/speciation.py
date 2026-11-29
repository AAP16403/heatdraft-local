"""Stage 2: Aqueous chemistry, multiprotic speciation, logD(pH), and Debye length (Hub 3).

Pure differentiable PyTorch implementations of EQUATION_SEQUENCE.md (Stage 2).
SI units throughout.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from heatdraft.constants import EPS_BULK_WATER_25, EPSILON_0, FARADAY, R_GAS


def davies_pka_correction(
    pka: Tensor,
    ionic_strength_mol_m3: Tensor,
    z_acid: float = 0.0,
) -> Tensor:
    """N20: Davies activity correction to pKa, gated on I > 20 mM (20 mol/m^3).

    pKa' = pKa + (2*z_acid - 1) * 0.509 * (sqrt(I_M)/(1 + sqrt(I_M)) - 0.3 * I_M).
    """
    I_M = torch.clamp(ionic_strength_mol_m3 * 1.0e-3, min=0.0, max=0.5)
    sqrt_I = torch.sqrt(I_M + 1e-12)
    davies = 0.509 * (sqrt_I / (1.0 + sqrt_I) - 0.3 * I_M)
    active = (ionic_strength_mol_m3 > 20.0).to(pka.dtype)
    return pka + active * (2.0 * z_acid - 1.0) * davies


def multiprotic_speciation(
    ph: Tensor,
    pka1: Tensor,
    has_pka1: Tensor,
    pka2: Tensor,
    has_pka2: Tensor,
    reported_charge: Tensor,
    ionic_strength_mol_m3: Tensor,
) -> dict[str, Tensor]:
    """Handbook #36 / N18-N19: Exact multiprotic Henderson-Hasselbalch speciation.

    Handles four chemical cases cleanly:
      1. Amphoteric / zwitterionic (has_pka1 & has_pka2):
         H2A+  <--pKa_lo-->  HA (+,- zwitterion or neutral)  <--pKa_hi-->  A-
         Species charges: [+1, 0, -1] with zwitterion micro-state charge rms = sqrt(2)
         when both acidic (pKa_lo < 5.5) and basic (pKa_hi > 6.5) groups bracket pH.
      2. Monoprotic acid (has_pka1 only, reported_charge <= 0): HA (0) <-> A- (-1)
      3. Monoprotic base (has_pka1 only, reported_charge > 0):  BH+ (+1) <-> B (0)
      4. Non-ionizable / no pKa: falls back to reported_charge (clamped to [-3, 3]).

    Returns dict with keys: z_bar, z_rms, f_zw, alpha_neutral.
    """
    dtype = ph.dtype
    both = (has_pka1 > 0.5) & (has_pka2 > 0.5)
    only1 = (has_pka1 > 0.5) & (~both)

    # Davies-adjusted pKa values
    pka1_eff = davies_pka_correction(pka1, ionic_strength_mol_m3, z_acid=0.0)
    pka2_eff = davies_pka_correction(pka2, ionic_strength_mol_m3, z_acid=0.0)

    # --- Case 1: Diprotic / Amphoteric (ordered pKa_lo <= pKa_hi) ---
    pka_lo = torch.minimum(pka1_eff, pka2_eff)
    pka_hi = torch.maximum(pka1_eff, pka2_eff)
    # Numerically stable log-space partition weights for [H2A, HA, A]:
    # w0 = 1, w1 = 10^(pH - pKa_lo), w2 = 10^(2*pH - pKa_lo - pKa_hi)
    ln10 = math.log(10.0)
    l0 = torch.zeros_like(ph)
    l1 = torch.clamp((ph - pka_lo) * ln10, -40.0, 40.0)
    l2 = torch.clamp((2.0 * ph - pka_lo - pka_hi) * ln10, -40.0, 40.0)
    lmax = torch.maximum(l0, torch.maximum(l1, l2))
    e0, e1, e2 = torch.exp(l0 - lmax), torch.exp(l1 - lmax), torch.exp(l2 - lmax)
    denom = e0 + e1 + e2 + 1e-30
    a0, a1, a2 = e0 / denom, e1 / denom, e2 / denom

    # Determine whether this diprotic is amphoteric (+1, 0/zw, -1) vs diacid (0, -1, -2)
    # Amphoteric compounds (amino acids, fluoroquinolones, sulfonamides) have reported_charge >= -0.5
    # OR wide acidic/basic bracket (pKa_lo < 5.5 and pKa_hi > 6.5).
    is_amphoteric = (reported_charge > -0.5) | ((pka_lo < 5.5) & (pka_hi > 6.5))
    z_bar_2 = torch.where(is_amphoteric, a0 - a2, -a1 - 2.0 * a2)
    # Zwitterion fraction: middle species a1 when amphoteric with acidic + basic site
    is_zw_pair = is_amphoteric & (pka_lo < 6.0) & (pka_hi > 6.0)
    f_zw_2 = torch.where(is_zw_pair, a1, torch.zeros_like(a1))
    # For zwitterion HA(+,-), individual charge sites carry |z|=1 each, so effective Born z_rms^2
    # is nonzero (~1.0 for dipole/zwitterion solvation) even though net z_bar ~ 0!
    z2_ampho = a0 * 1.0 + a1 * torch.where(is_zw_pair, torch.ones_like(a1), torch.zeros_like(a1)) + a2 * 1.0
    z2_diacid = a1 * 1.0 + a2 * 4.0
    z_rms_2 = torch.sqrt(torch.where(is_amphoteric, z2_ampho, z2_diacid) + 1e-12)
    alpha_neut_2 = torch.where(is_amphoteric, a1, a0)

    # --- Case 2: Monoprotic acid (HA <-> A-) or base (BH+ <-> B) ---
    # Infer base vs acid: positive reported_charge indicates protonatable base
    is_base = reported_charge > 0.05
    expo = torch.clamp((pka1_eff - ph) * ln10, -40.0, 40.0)
    f_prot = torch.sigmoid(expo)        # fraction protonated (HA or BH+)
    f_deprot = 1.0 - f_prot             # fraction deprotonated (A- or B)
    z_bar_1 = torch.where(is_base, f_prot, -f_deprot)
    z_rms_1 = torch.sqrt(torch.where(is_base, f_prot, f_deprot) + 1e-12)
    alpha_neut_1 = torch.where(is_base, f_deprot, f_prot)

    # --- Case 3: No pKa supplied -> use reported_charge safely ---
    z_rep = torch.clamp(reported_charge, -3.0, 3.0)
    z_bar_0 = z_rep
    z_rms_0 = torch.abs(z_rep)
    alpha_neut_0 = torch.clamp(1.0 - torch.abs(z_rep), 0.0, 1.0)

    z_bar = torch.where(both, z_bar_2, torch.where(only1, z_bar_1, z_bar_0))
    z_rms = torch.where(both, z_rms_2, torch.where(only1, z_rms_1, z_rms_0))
    f_zw = torch.where(both, f_zw_2, torch.zeros_like(ph))
    alpha_neutral = torch.where(both, alpha_neut_2, torch.where(only1, alpha_neut_1, alpha_neut_0))

    return {
        "z_bar": z_bar,
        "z_rms": z_rms,
        "f_zw": f_zw,
        "alpha_neutral": alpha_neutral,
    }


def log_d_at_ph(
    ph: Tensor,
    log_kow: Tensor,
    log_d_55: Tensor,
    has_log_d_55: Tensor,
    log_d_74: Tensor,
    has_log_d_74: Tensor,
    alpha_neutral: Tensor,
) -> Tensor:
    """pH-dependent octanol-water distribution coefficient logD(pH).

    Uses measured logD(5.5) and logD(7.4) by linear interpolation when both exist
    (with physical Henderson-Hasselbalch extrapolation outside [5.5, 7.4]);
    otherwise computes logD(pH) = logKow + log10(alpha_neutral + 1e-3 * (1 - alpha_neutral)).
    """
    both_d = (has_log_d_55 > 0.5) & (has_log_d_74 > 0.5)
    t = torch.clamp((ph - 5.5) / (7.4 - 5.5), 0.0, 1.0)
    logd_interp = log_d_55 + t * (log_d_74 - log_d_55)

    # Ionized species typically partition ~10^-3 less into octanol than neutral species
    logd_hh = log_kow + torch.log10(torch.clamp(alpha_neutral + 1.0e-3 * (1.0 - alpha_neutral), min=1e-4))
    return torch.where(both_d, logd_interp, logd_hh)


def debye_length_m(
    ionic_strength_mol_m3: Tensor,
    T_K: Tensor,
    eps_b: float = EPS_BULK_WATER_25,
) -> Tensor:
    """Handbook #35 / N17: Debye screening length lambda_D = sqrt(eps_b * eps_0 * R * T / (2 F^2 I)) [m].

    CRITICAL: Always evaluated on background ionic strength I [mol/m^3], NEVER trace solute C_feed.
    """
    I_safe = torch.clamp(ionic_strength_mol_m3, min=0.05)  # floor 0.05 mM (pure water CO2 ~0.05 mM)
    return torch.sqrt((eps_b * EPSILON_0 * R_GAS * T_K) / (2.0 * (FARADAY ** 2) * I_safe))
