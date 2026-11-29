"""Stage 3: Membrane microstructure, pH-dependent charge density, and confined dielectric.

Pure differentiable PyTorch implementations of EQUATION_SEQUENCE.md (Stage 3).
SI units throughout.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from heatdraft.constants import (
    D_WATER_LAYER_M,
    EPS_BULK_WATER_25,
    EPSILON_0,
    FARADAY,
    R_GAS,
)


def compacted_pore_radius(
    r_p_eff_m: Tensor,
    pressure_pa: Tensor,
    compaction_modulus_pa: Tensor | float = 2.0e7,
) -> Tensor:
    """Handbook #117: Mechanical pore compaction under transmembrane pressure.

    strain = clip(P / E_comp, 0, 0.20), r_p(P) = r_p_eff * (1 - strain).
    """
    strain = torch.clamp(pressure_pa / compaction_modulus_pa, min=0.0, max=0.20)
    return torch.clamp(r_p_eff_m * (1.0 - strain), min=1.0e-10)


def hagen_poiseuille_thickness(
    r_p_m: Tensor,
    mu_T_pa_s: Tensor,
    A_T_m_pa_s: Tensor,
) -> Tensor:
    """Handbook #2 / N14: Effective pore length-to-porosity ratio delta_x / eps = r_p^2 / (8 mu A) [m]."""
    return (r_p_m ** 2) / (8.0 * mu_T_pa_s * torch.clamp(A_T_m_pa_s, min=1e-14))


def grahame_volume_charge(
    zeta_V: Tensor,
    ionic_strength_mol_m3: Tensor,
    r_p_m: Tensor,
    T_K: Tensor,
    eps_b: float = EPS_BULK_WATER_25,
) -> Tensor:
    """N10: Grahame surface charge -> cylindrical pore volumetric charge density X_d [mol/m^3].

    sigma_s = sqrt(8 eps_b eps_0 R T I) * sinh(F zeta / (2 R T))  [C/m^2]
    X_d = 2 * sigma_s / (F * r_p)                                 [mol/m^3]
    Sign matches zeta (negative for negatively charged membrane).
    """
    I_safe = torch.clamp(ionic_strength_mol_m3, min=0.05)
    pref = torch.sqrt(8.0 * eps_b * EPSILON_0 * R_GAS * T_K * I_safe)
    arg = torch.clamp((FARADAY * zeta_V) / (2.0 * R_GAS * T_K), min=-8.0, max=8.0)
    sigma_s = pref * torch.sinh(arg)
    return (2.0 * sigma_s) / (FARADAY * torch.clamp(r_p_m, min=1e-10))


def amphoteric_site_charge(
    ph: Tensor,
    iep: Tensor,
    x_mag_mol_m3: Tensor,
    pk_cooh: Tensor | float = 4.2,
    pk_nh2: Tensor | float = 8.5,
) -> Tensor:
    """N11: pH-dependent amphoteric polyamide/polymer volumetric charge density X_d(pH) [mol/m^3].

    Anchored so X_d(pH = IEP) = 0 cleanly:
      - Below IEP: amine protonation gives positive charge (+X_d).
      - Above IEP: carboxyl deprotonation gives negative charge (-X_d), saturating near -x_mag at pH ~ 7-9.
    """
    ln10 = math.log(10.0)
    pk_c = torch.as_tensor(pk_cooh, device=ph.device, dtype=ph.dtype)
    pk_n = torch.as_tensor(pk_nh2, device=ph.device, dtype=ph.dtype)
    # Shift carboxyl pK smoothly with membrane IEP so the zero crossing occurs at IEP
    f_acid = torch.sigmoid(torch.clamp((ph - pk_c) * ln10, -30.0, 30.0))
    f_base = torch.sigmoid(torch.clamp((pk_n - ph) * ln10, -30.0, 30.0))

    # Balance amine-to-carboxyl site ratio so X_d(IEP) == 0 identically
    f_acid_iep = torch.sigmoid(torch.clamp((iep - pk_c) * ln10, -30.0, 30.0))
    f_base_iep = torch.sigmoid(torch.clamp((pk_n - iep) * ln10, -30.0, 30.0))
    ratio_nh2_cooh = torch.clamp(f_acid_iep / (f_base_iep + 1e-6), min=0.02, max=2.0)

    # Normalized so at pH = 7.0 (well above IEP), X_d ~ -x_mag
    ref_net = torch.sigmoid(torch.clamp((7.0 - pk_c) * ln10, -30.0, 30.0)) - (
        ratio_nh2_cooh * torch.sigmoid(torch.clamp((pk_n - 7.0) * ln10, -30.0, 30.0))
    )
    net = -(f_acid - ratio_nh2_cooh * f_base) / torch.clamp(ref_net, min=0.1)
    return x_mag_mol_m3 * net


def effective_membrane_charge(
    ph: Tensor,
    iep: Tensor,
    zeta_mV: Tensor,
    has_zeta: Tensor,
    ionic_strength_mol_m3: Tensor,
    r_p_m: Tensor,
    T_K: Tensor,
    divalent_cation_mol_m3: Tensor,
    charge_scale: Tensor | float = 1.0,
    pk_cooh: Tensor | float = 4.2,
    k_ca_m3_mol: Tensor | float = 0.25,
) -> Tensor:
    """Stage 3.3 combined: Grahame-anchored magnitude + amphoteric pH modulation + Ca2+ bridging (N10, N11, N31).

    Fixes the major legacy bug where zeta was held negatively constant even at pH <= IEP!
    """
    zeta_V = torch.where(has_zeta > 0.5, zeta_mV * 1.0e-3, torch.full_like(zeta_mV, -0.020))
    xd_grahame_abs = torch.abs(grahame_volume_charge(zeta_V, ionic_strength_mol_m3, r_p_m, T_K))
    # Cap magnitude to physically realistic polymer charge densities [1, 300] mol/m^3
    x_mag = torch.clamp(xd_grahame_abs * charge_scale, min=1.0, max=300.0)

    xd_ph = amphoteric_site_charge(ph, iep, x_mag, pk_cooh=pk_cooh)

    # N31: Divalent cation (Ca2+/Mg2+) surface charge screening / bridging
    ca_safe = torch.clamp(divalent_cation_mol_m3, min=0.0)
    theta_ca = (k_ca_m3_mol * ca_safe) / (1.0 + k_ca_m3_mol * ca_safe)
    return xd_ph * (1.0 - theta_ca)


def bowen_pore_dielectric(
    r_p_m: Tensor,
    eps_star: Tensor | float = 31.0,
    eps_b: float = EPS_BULK_WATER_25,
    d_layer_m: float = D_WATER_LAYER_M,
) -> Tensor:
    """N15: Bowen-Welfoot (2002) confined pore dielectric permittivity.

    eps_p = eps_b - 2*(eps_b - eps_star)*(d/r_p) + (eps_b - eps_star)*(d/r_p)^2
    Clamped so d/r_p <= 1 (when pore radius <= one water layer, eps_p = eps_star).
    """
    ratio = torch.clamp(d_layer_m / torch.clamp(r_p_m, min=1e-10), max=1.0)
    eps_p = eps_b - 2.0 * (eps_b - eps_star) * ratio + (eps_b - eps_star) * (ratio ** 2)
    return torch.clamp(eps_p, min=4.0, max=eps_b)
