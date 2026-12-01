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
from heatdraft.physics.fluid_solute import water_dielectric


def default_compaction_modulus_pa(mem_class_id: Tensor, dtype: torch.dtype = torch.float32) -> Tensor:
    """Class-specific active-layer elastic compaction modulus E_comp [Pa] (fixes P-038).

    RO (0):       8.0e7 Pa (stiff crosslinked aromatic MPD polyamide, 15-80 bar)
    tight-NF (1): 3.5e7 Pa (moderate crosslinked PA)
    loose-NF (2): 1.5e7 Pa (compliant semi-aromatic PIP polyamide)
    """
    return torch.where(
        mem_class_id == 0,
        torch.full(mem_class_id.shape, 8.0e7, device=mem_class_id.device, dtype=dtype),
        torch.where(
            mem_class_id == 1,
            torch.full(mem_class_id.shape, 3.5e7, device=mem_class_id.device, dtype=dtype),
            torch.full(mem_class_id.shape, 1.5e7, device=mem_class_id.device, dtype=dtype),
        ),
    )


def compacted_pore_radius(
    r_p_eff_m: Tensor,
    pressure_pa: Tensor,
    compaction_modulus_pa: Tensor | float = 3.5e7,
) -> Tensor:
    """Handbook #117: Mechanical pore compaction under transmembrane pressure.

    strain = clip(P / E_comp, 0, 0.20), r_p(P) = r_p_eff * (1 - strain).
    """
    strain = torch.clamp(pressure_pa / compaction_modulus_pa, min=0.0, max=0.20)
    return torch.clamp(r_p_eff_m * (1.0 - strain), min=1.0e-10)


def hagen_poiseuille_thickness(
    r_p0_m: Tensor,
    mu_T_pa_s: Tensor,
    A_T_m_pa_s: Tensor,
) -> Tensor:
    """Handbook #2 / N14: Effective pore length-to-porosity ratio delta_x / eps = r_p0^2 / (8 mu A) [m] (P-021).

    IMPORTANT: Must be evaluated on uncompacted pore radius `r_p0_m` consistent with the
    low-pressure pure-water permeance `A_T_m_pa_s` (mixing compacted r_p(P) with uncompacted A(T)
    falsely makes the active layer look thinner under pressure!).
    """
    return (r_p0_m ** 2) / (8.0 * mu_T_pa_s * torch.clamp(A_T_m_pa_s, min=1e-14))


def grahame_volume_charge(
    zeta_V: Tensor,
    ionic_strength_mol_m3: Tensor,
    r_p_m: Tensor,
    T_K: Tensor,
    eps_b: Tensor | float | None = None,
) -> Tensor:
    """N10: Grahame surface charge -> cylindrical pore volumetric charge density X_d [mol/m^3] (P-017).

    sigma_s = sqrt(8 eps_b(T) eps_0 R T I) * sinh(F zeta / (2 R T))  [C/m^2]
    X_d = 2 * sigma_s / (F * r_p)                                    [mol/m^3]
    Sign matches zeta (negative for negatively charged membrane, positive for positive membrane).
    """
    eps_eff = water_dielectric(T_K) if eps_b is None else eps_b
    I_safe = torch.clamp(ionic_strength_mol_m3, min=0.05)
    pref = torch.sqrt(8.0 * eps_eff * EPSILON_0 * R_GAS * T_K * I_safe)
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
    """N11: pH-dependent amphoteric polymer volumetric charge density X_d(pH) [mol/m^3] (fixes P-019).

    Uses the exact balanced site-dissociation identity:
      net(pH) = [f_acid(IEP) * f_base(pH) - f_base(IEP) * f_acid(pH)] / max(f_acid(IEP), f_base(IEP))

    Guaranteed mathematically for EVERY IEP in [0, 14]:
      - X_d(pH == IEP) == 0.0 identically (even for positively charged membranes IEP >= 8.5!)
      - net(pH) strictly bounded in [-1, +1] (zero 10x blow-up for IEP >= 7.0!)
      - Monotonically decreasing with pH (+ below IEP, - above IEP).
    """
    ln10 = math.log(10.0)
    pk_c = torch.as_tensor(pk_cooh, device=ph.device, dtype=ph.dtype)
    pk_n = torch.as_tensor(pk_nh2, device=ph.device, dtype=ph.dtype)

    f_acid = torch.sigmoid(torch.clamp((ph - pk_c) * ln10, -30.0, 30.0))
    f_base = torch.sigmoid(torch.clamp((pk_n - ph) * ln10, -30.0, 30.0))

    f_acid_iep = torch.sigmoid(torch.clamp((iep - pk_c) * ln10, -30.0, 30.0))
    f_base_iep = torch.sigmoid(torch.clamp((pk_n - iep) * ln10, -30.0, 30.0))

    raw_net = f_acid_iep * f_base - f_base_iep * f_acid
    # Anchor to reference pH 7 streaming potential when |raw_net(7)| is sizable, floored at 0.60*scale
    # so IEP near 7.0 NEVER blows up, and clamp cleanly to [-1, +1] (exact 0 at pH == IEP!).
    f_acid_7 = torch.sigmoid(torch.clamp((7.0 - pk_c) * ln10, -30.0, 30.0))
    f_base_7 = torch.sigmoid(torch.clamp((pk_n - 7.0) * ln10, -30.0, 30.0))
    raw_7 = f_acid_iep * f_base_7 - f_base_iep * f_acid_7
    scale = torch.maximum(f_acid_iep, f_base_iep) + 1.0e-6
    denom = torch.maximum(torch.abs(raw_7), 0.60 * scale)
    return x_mag_mol_m3 * torch.clamp(raw_net / denom, min=-1.0, max=1.0)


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
    zeta_ref_i_mol_m3: float = 10.0,
) -> Tensor:
    """Stage 3.3 combined: Grahame-anchored magnitude + amphoteric pH modulation + Ca2+ bridging (fixes P-020).

    - Anchors catalog/prior zeta magnitude at fixed electrolyte reference `zeta_ref_i_mol_m3` (10 mM)
      so fixed polymer site density X_d does NOT grow spuriously as sqrt(I) with feed salinity!
    - Preserves measured POSITIVE `zeta_mV > 0` sign cleanly (instead of flipping positive membranes
      negative via torch.abs + negative amphoteric curve!).
    - For negative catalog zeta (or absent zeta), applies exact `amphoteric_site_charge(pH, IEP)` so
      low-pH experiments (pH < IEP) smoothly invert to positive charge.
    - Gates divalent cation (Ca2+/Mg2+) bridging onto negatively charged sites (X_d < 0).
    """
    has_z = has_zeta > 0.5
    zeta_V = torch.where(has_z, zeta_mV * 1.0e-3, torch.full_like(zeta_mV, -0.020))
    i_ref = torch.full_like(ionic_strength_mol_m3, zeta_ref_i_mol_m3)
    xd_grahame_signed = grahame_volume_charge(zeta_V, i_ref, r_p_m, T_K)
    x_mag = torch.clamp(torch.abs(xd_grahame_signed) * charge_scale, min=1.0, max=300.0)

    xd_ampho = amphoteric_site_charge(ph, iep, x_mag, pk_cooh=pk_cooh)
    # Preserve measured positive zeta potential sign directly (e.g. PEI / positively modified NF/RO)
    is_measured_pos = has_z & (zeta_mV > 0.0)
    xd_pos_meas = torch.clamp(xd_grahame_signed * charge_scale, min=1.0, max=300.0)
    xd_ph = torch.where(is_measured_pos, xd_pos_meas, xd_ampho)

    # N31: Divalent cation (Ca2+/Mg2+) surface charge screening / bridging on negatively charged sites
    ca_safe = torch.clamp(divalent_cation_mol_m3, min=0.0)
    theta_ca = (k_ca_m3_mol * ca_safe) / (1.0 + k_ca_m3_mol * ca_safe)
    neg_mask = (xd_ph < 0.0).to(xd_ph.dtype)
    return xd_ph * (1.0 - neg_mask * theta_ca)


def bowen_pore_dielectric(
    r_p_m: Tensor,
    eps_star: Tensor | float = 31.0,
    eps_b: Tensor | float | None = None,
    d_layer_m: float = D_WATER_LAYER_M,
    T_K: Tensor | None = None,
) -> Tensor:
    """N15: Bowen-Welfoot (2002) confined pore dielectric permittivity (fixes P-017).

    eps_p = eps_b(T) - 2*(eps_b(T) - eps_star)*(d/r_p) + (eps_b(T) - eps_star)*(d/r_p)^2
    Clamped so d/r_p <= 1 (when pore radius <= one water layer, eps_p = eps_star).
    """
    if eps_b is not None:
        eps_eff = torch.as_tensor(eps_b, device=r_p_m.device, dtype=r_p_m.dtype)
    elif T_K is not None:
        eps_eff = water_dielectric(T_K)
    else:
        eps_eff = torch.full_like(r_p_m, EPS_BULK_WATER_25)
    ratio = torch.clamp(d_layer_m / torch.clamp(r_p_m, min=1e-10), max=1.0)
    eps_p = eps_eff - 2.0 * (eps_eff - eps_star) * ratio + (eps_eff - eps_star) * (ratio ** 2)
    return torch.minimum(torch.clamp(eps_p, min=4.0), eps_eff)
