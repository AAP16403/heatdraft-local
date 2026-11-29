"""Stage 1: Temperature-dependent fluid & solute bulk properties (Hub 1: T).

Every function is a pure, differentiable PyTorch implementation of an exact physical law
from EQUATION_SEQUENCE.md (Stage 1). SI units throughout.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from heatdraft.constants import (
    BOLTZMANN,
    E_MU_WATER,
    MU_WATER_25,
    R_GAS,
    RHO_WATER_25,
    T_REF_K,
)


def water_viscosity(T_K: Tensor) -> Tensor:
    """Handbook #103 / N32: mu(T) = mu_25 * exp((E_mu / R) * (1/T - 1/298.15)) [Pa s]."""
    return MU_WATER_25 * torch.exp((E_MU_WATER / R_GAS) * (1.0 / T_K - 1.0 / T_REF_K))


def water_density(T_K: Tensor, ionic_strength_mol_m3: Tensor) -> Tensor:
    """Handbook #104: rho(T, S) = rho_0 * [1 - beta_T*(T - 298.15) + gamma_S*S] [kg/m^3].

    Approximate salinity mass fraction S ~ 0.05844 * I [mol/m^3] / 1000.
    """
    beta_T = 2.57e-4  # 1/K thermal expansion of water near 25 C
    gamma_S = 0.75    # dimensionless salinity density slope
    salinity_mass_frac = ionic_strength_mol_m3 * 5.844e-5
    return RHO_WATER_25 * (1.0 - beta_T * (T_K - T_REF_K) + gamma_S * salinity_mass_frac)


def bulk_diffusivity_at_T(D_25_m2_s: Tensor, T_K: Tensor, mu_T_pa_s: Tensor) -> Tensor:
    """N32: Stokes-Einstein temperature scaling D(T) = D_25 * (T / 298.15) * (mu_25 / mu(T)) [m^2/s]."""
    return D_25_m2_s * (T_K / T_REF_K) * (MU_WATER_25 / mu_T_pa_s)


def stokes_radius_at_T(D_T_m2_s: Tensor, T_K: Tensor, mu_T_pa_s: Tensor) -> Tensor:
    """Stokes-Einstein hydrated radius r_s = k_B T / (6 pi mu(T) D(T)) [m]."""
    return (BOLTZMANN * T_K) / (6.0 * math.pi * mu_T_pa_s * D_T_m2_s)


def effective_entry_radius(
    r_stokes_m: Tensor,
    r_min_proj_m: Tensor,
    has_min_proj: Tensor,
    asphericity: Tensor,
    orientation_weight: Tensor | float = 0.35,
) -> Tensor:
    """N8: Orientation-adjusted steric entry radius for elongated molecules (asphericity > 1.5).

    Spherical solutes (asphericity <= 1.5) use Stokes radius r_s directly.
    Elongated solutes smoothly blend toward min-projection width radius r_min_proj
    (smoothly gated around asphericity = 1.5 so autograd stays well-behaved).
    """
    elong_gate = torch.sigmoid((asphericity - 1.5) / 0.25) * has_min_proj.to(r_stokes_m.dtype)
    # Only shrink toward width when min projection is smaller than Stokes radius
    r_width_safe = torch.where(has_min_proj > 0.5, torch.minimum(r_min_proj_m, r_stokes_m), r_stokes_m)
    w = elong_gate * orientation_weight
    return (1.0 - w) * r_stokes_m + w * r_width_safe


def water_permeability_at_T(A_25_m_pa_s: Tensor, T_K: Tensor) -> Tensor:
    """Handbook #51 / Part 5.1: Piecewise ASTM Temperature Correction Factor (TCF).

    TCF = exp(k * (1/298.15 - 1/T)), k = 2640 for T >= 298.15 K, k = 3020 for T < 298.15 K.
    """
    k_tcf = torch.where(T_K >= T_REF_K, torch.full_like(T_K, 2640.0), torch.full_like(T_K, 3020.0))
    tcf = torch.exp(k_tcf * (1.0 / T_REF_K - 1.0 / T_K))
    return A_25_m_pa_s * tcf


def pfas_micelle_adjusted_radius(
    r_eff_m: Tensor,
    n_cf2: Tensor,
    feed_conc_mol_m3: Tensor,
    is_pfas: Tensor,
) -> tuple[Tensor, Tensor]:
    """N29-N30: PFAS micellisation check (Tanford tail length & Klevens log-CMC scaling).

    log10(CMC [mol/m^3]) ~ 4.5 - 0.45 * n_CF2  (e.g. PFOA n_CF2=7 -> ~22 mol/m^3; PFOS n_CF2=8 -> ~8 mol/m^3).
    For drinking-water trace concentrations c_f << 0.1 CMC, f_mono = 1.0 and r_eff is unchanged.
    Above 0.1 CMC, micelle fraction blends toward r_mic = 1.5 * l_tail.
    """
    log10_cmc_mol_m3 = 4.5 - 0.45 * n_cf2.to(r_eff_m.dtype)
    cmc_mol_m3 = torch.pow(10.0, log10_cmc_mol_m3)
    c_safe = torch.clamp(feed_conc_mol_m3, min=1e-12)
    f_mono = torch.clamp(cmc_mol_m3 / c_safe, max=1.0)

    # Tanford tail length l_tail = (0.154 + 0.1265 * (n_CF2 + 1)) nm
    l_tail_m = (0.154 + 0.1265 * (n_cf2.to(r_eff_m.dtype) + 1.0)) * 1.0e-9
    r_mic_m = 1.5 * l_tail_m

    mic_active = is_pfas.to(r_eff_m.dtype) * (c_safe > 0.1 * cmc_mol_m3).to(r_eff_m.dtype)
    r_out = torch.where(mic_active > 0.5, f_mono * r_eff_m + (1.0 - f_mono) * r_mic_m, r_eff_m)
    return r_out, f_mono
