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
    EPS_BULK_WATER_25,
    MU_WATER_25,
    R_GAS,
    RHO_WATER_25,
    T_REF_K,
)


def water_dielectric(T_K: Tensor) -> Tensor:
    """Malmberg-Maryott (1956) temperature-dependent bulk water dielectric permittivity (P-017).

    eps_b(T) = 78.36 * exp(-4.58e-3 * (T - 298.15)) [dimensionless].
    Exact at 25 C (78.36); < 0.1% error across 0-80 C (85.9 at 5 C, 71.5 at 45 C).
    """
    return EPS_BULK_WATER_25 * torch.exp(-4.58e-3 * (T_K - T_REF_K))


def water_viscosity(T_K: Tensor) -> Tensor:
    """Handbook #103 / N32: mu(T) = mu_25 * exp((E_mu / R) * (1/T - 1/298.15)) [Pa s]."""
    return MU_WATER_25 * torch.exp((E_MU_WATER / R_GAS) * (1.0 / T_K - 1.0 / T_REF_K))


def water_density(
    T_K: Tensor,
    ionic_strength_mol_m3: Tensor,
    divalent_cation_mol_m3: Tensor | None = None,
    molar_mass_salt_g_mol: float = 58.44,
) -> Tensor:
    """Handbook #104: rho(T, S) = rho_0 * [1 - beta_T*(T - 298.15) + gamma_S*S] [kg/m^3] (P-028).

    Converts ionic strength I [mol/m^3] to salinity mass fraction S using exact NaCl
    (58.44 g/mol) plus 2:1 divalent salt decomposition (CaCl2 ~ 111 g/mol at c = I_div/3)
    when `divalent_cation_mol_m3` is provided.
    """
    beta_T = 2.57e-4  # 1/K thermal expansion of water near 25 C
    gamma_S = 0.75    # dimensionless salinity density slope
    I_pos = torch.clamp(ionic_strength_mol_m3, min=0.0)
    if divalent_cation_mol_m3 is not None:
        c_div = torch.clamp(divalent_cation_mol_m3, min=0.0)
        i_div = torch.minimum(I_pos, 3.0 * c_div)
        i_11 = torch.clamp(I_pos - i_div, min=0.0)
        # mass [kg/m^3] = (i_11 * 58.44 + (i_div / 3) * 111.0) * 1e-3 -> mass fraction / 1000
        salinity_mass_frac = (i_11 * molar_mass_salt_g_mol + (i_div / 3.0) * 111.0) * 1.0e-6
    else:
        salinity_mass_frac = I_pos * (molar_mass_salt_g_mol * 1.0e-6)
    return RHO_WATER_25 * (1.0 - beta_T * (T_K - T_REF_K) + gamma_S * salinity_mass_frac)


def bulk_diffusivity_at_T(D_25_m2_s: Tensor, T_K: Tensor, mu_T_pa_s: Tensor) -> Tensor:
    """N32: Stokes-Einstein temperature scaling D(T) = D_25 * (T / 298.15) * (mu_25 / mu(T)) [m^2/s]."""
    return D_25_m2_s * (T_K / T_REF_K) * (MU_WATER_25 / mu_T_pa_s)


def stokes_radius_at_T(
    D_T_m2_s: Tensor,
    T_K: Tensor,
    mu_T_pa_s: Tensor,
    thermal_hydration_coeff_per_k: float = 0.0,
) -> Tensor:
    """Stokes-Einstein hydrated radius r_s = k_B T / (6 pi mu(T) D(T)) [m] (P-027).

    Note: Under pure Stokes-Einstein scaling of D(T), T and mu(T) cancel identically
    (constant hydration shell). Setting `thermal_hydration_coeff_per_k > 0` (typically
    ~1.0e-3 K^-1 for hydrated ions/organics) adds weak thermal dehydration contraction.
    """
    r_se = (BOLTZMANN * T_K) / (6.0 * math.pi * mu_T_pa_s * D_T_m2_s)
    if thermal_hydration_coeff_per_k != 0.0:
        r_se = r_se * torch.exp(-thermal_hydration_coeff_per_k * (T_K - T_REF_K))
    return r_se


def effective_entry_radius(
    r_stokes_m: Tensor,
    r_min_proj_m: Tensor,
    has_min_proj: Tensor,
    asphericity: Tensor,
    orientation_weight: Tensor | float = 0.35,
) -> Tensor:
    """N8: Orientation-adjusted steric entry radius for elongated molecules (fixes P-016).

    Uses a C^1 cubic Hermite ramp that is IDENTICALLY ZERO for spherical and near-spherical
    solutes (asphericity <= 1.25 — zero 4.2% leakage on spheres or hydrated inorganic ions!),
    smoothly activating toward `r_min_proj_m` between asphericity = 1.25 and 2.50.
    """
    u = torch.clamp((asphericity - 1.25) / 1.25, min=0.0, max=1.0)
    elong_gate = (u * u * (3.0 - 2.0 * u)) * has_min_proj.to(r_stokes_m.dtype)
    # Only shrink toward width when min projection is smaller than Stokes radius
    r_width_safe = torch.where(has_min_proj > 0.5, torch.minimum(r_min_proj_m, r_stokes_m), r_stokes_m)
    w = elong_gate * orientation_weight
    return (1.0 - w) * r_stokes_m + w * r_width_safe


def water_permeability_at_T(
    A_25_m_pa_s: Tensor,
    T_K: Tensor,
    mem_material_id: Tensor | None = None,
) -> Tensor:
    """Handbook #51 / Part 5.1: Smooth ASTM Temperature Correction Factor (TCF) (fixes P-032).

    Removes the derivative kink at 298.15 K via a smooth transition between k_cold and k_warm,
    and uses polymer-specific activation temperatures when `mem_material_id` is supplied:
      - Polyamide (pip_pa=0, mpd_pa=1, unknown=5): FilmTec k_warm=2640 K, k_cold=3020 K
      - SPES (2): k ~ 2400 K (warm) / 2700 K (cold)
      - Cellulose acetate (3): k ~ 2200 K (warm) / 2500 K (cold)
      - Regenerated cellulose (4): k ~ 2100 K (warm) / 2400 K (cold)
    Exact TCF(298.15 K) == 1.0 for every polymer!
    """
    warm_w = torch.sigmoid((T_K - T_REF_K) / 2.0)
    k_pa = (1.0 - warm_w) * 3020.0 + warm_w * 2640.0
    if mem_material_id is not None:
        k_spes = (1.0 - warm_w) * 2700.0 + warm_w * 2400.0
        k_ca = (1.0 - warm_w) * 2500.0 + warm_w * 2200.0
        k_rc = (1.0 - warm_w) * 2400.0 + warm_w * 2100.0
        k_tcf = torch.where(
            mem_material_id == 2,
            k_spes,
            torch.where(
                mem_material_id == 3,
                k_ca,
                torch.where(mem_material_id == 4, k_rc, k_pa),
            ),
        )
    else:
        k_tcf = k_pa
    tcf = torch.exp(k_tcf * (1.0 / T_REF_K - 1.0 / T_K))
    return A_25_m_pa_s * tcf


def pfas_micelle_adjusted_radius(
    r_eff_m: Tensor,
    n_cf2: Tensor,
    feed_conc_mol_m3: Tensor,
    is_pfas: Tensor,
) -> tuple[Tensor, Tensor]:
    """N29-N30: PFAS micellisation check (Tanford tail length & Klevens log-CMC scaling, fixes P-018).

    log10(CMC [mol/m^3]) ~ 4.5 - 0.45 * n_CF2  (PFOA n_CF2=7 -> ~22 mol/m^3; PFOS n_CF2=8 -> ~8 mol/m^3).
    Eliminates the (0.1*CMC, 1.0*CMC] dead zone via continuous pre-micellar / hemimicelle onset:
      - c <= 0.1 * CMC (drinking-water trace): f_mono = 1.0 (pure monomer, r_eff unchanged)
      - 0.1 * CMC < c <= CMC: smooth pre-micellar association ramping f_mono from 1.0 -> 0.85
      - c > CMC: mass-action micellisation f_mono = 0.85 * (CMC / c) -> r_mic = 1.5 * l_tail
    """
    log10_cmc_mol_m3 = 4.5 - 0.45 * n_cf2.to(r_eff_m.dtype)
    cmc_mol_m3 = torch.pow(10.0, log10_cmc_mol_m3)
    c_safe = torch.clamp(feed_conc_mol_m3, min=1e-12)
    x = c_safe / cmc_mol_m3

    # Continuous monomer fraction across (0, 0.1], (0.1, 1.0], and (1.0, inf) — zero dead zone!
    pre_u = torch.clamp((x - 0.1) / 0.9, min=0.0, max=1.0)
    f_pre = 1.0 - 0.15 * (pre_u * pre_u * (3.0 - 2.0 * pre_u))
    f_above = 0.85 / torch.clamp(x, min=1.0)
    f_mono_pfas = torch.where(x <= 1.0, f_pre, f_above)
    pfas_mask = is_pfas.to(r_eff_m.dtype) > 0.5
    f_mono = torch.where(pfas_mask, f_mono_pfas, torch.ones_like(r_eff_m))

    # Tanford tail length l_tail = (0.154 + 0.1265 * (n_CF2 + 1)) nm
    l_tail_m = (0.154 + 0.1265 * (n_cf2.to(r_eff_m.dtype) + 1.0)) * 1.0e-9
    r_mic_m = torch.maximum(1.5 * l_tail_m, r_eff_m)

    r_out = f_mono * r_eff_m + (1.0 - f_mono) * r_mic_m
    return r_out, f_mono
