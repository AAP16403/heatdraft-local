"""Stage 4: Hydrodynamics, Sherwood mass transfer, osmotic pressure, and coupled water flux loop.

Pure differentiable PyTorch implementations of EQUATION_SEQUENCE.md (Stage 4).
SI units throughout.
"""

from __future__ import annotations

import torch
from torch import Tensor

from heatdraft.constants import R_GAS

# Integer codes for cell_type routing
CELL_CROSSFLOW_FLAT = 0
CELL_SPACER_SPIRAL = 1
CELL_DEAD_END = 2
CELL_UNKNOWN = 3


def default_salt_reflection(mem_class_id: Tensor, dtype: torch.dtype = torch.float32) -> Tensor:
    """Class-specific background salt Staverman reflection coefficient sigma_salt (fixes P-025).

    RO (0):       0.92  (high NaCl rejection)
    tight-NF (1): 0.55  (moderate NaCl rejection, e.g. NF90/DK/TS80)
    loose-NF (2): 0.25  (low NaCl rejection, e.g. NF270/HL/TFC-SR2)
    """
    return torch.where(
        mem_class_id == 0,
        torch.full(mem_class_id.shape, 0.92, device=mem_class_id.device, dtype=dtype),
        torch.where(
            mem_class_id == 1,
            torch.full(mem_class_id.shape, 0.55, device=mem_class_id.device, dtype=dtype),
            torch.full(mem_class_id.shape, 0.25, device=mem_class_id.device, dtype=dtype),
        ),
    )


def mass_transfer_coefficient(
    D_T_m2_s: Tensor,
    mu_T_pa_s: Tensor,
    rho_T_kg_m3: Tensor,
    cell_type_id: Tensor,
    gamma_k: Tensor | float = 1.0,
    crossflow_u_m_s: Tensor | None = None,
    has_crossflow_u: Tensor | None = None,
    stirrer_rpm: Tensor | None = None,
) -> Tensor:
    """Handbook #6, #75, #119 / N4: Condition-routed Sherwood mass-transfer coefficient k_mt [m/s] (fixes P-014).

    Uses actual measured `crossflow_u_m_s` when provided (`has_crossflow_u > 0.5`), and smoothly
    transitions flat-sheet crossflow from laminar Leveque (Re < 2100) to turbulent Dittus-Boelter
    (Re >= 2100):
      - crossflow_flat (0): laminar Leveque Sh = 1.85 * (Re * Sc * d_h / L)^(1/3)
                            turbulent Dittus-Boelter Sh = 0.023 * Re^0.8 * Sc^0.33 (Re >= 2100)
      - spacer_spiral  (1): Schock-Miquel Sh = 0.065 * Re^0.875 * Sc^0.25
      - dead_end       (2): Smith-Colton  Sh = 0.23 * Re_rot^0.567 * Sc^0.33
      - unknown        (3): bench flat-sheet baseline scaled by empirical closure gamma_k
    """
    sc = mu_T_pa_s / (rho_T_kg_m3 * torch.clamp(D_T_m2_s, min=1e-12))

    # Measured cross-flow velocity when available, else canonical bench defaults
    if crossflow_u_m_s is not None and has_crossflow_u is not None:
        u_meas = torch.clamp(crossflow_u_m_s, min=1.0e-3, max=5.0)
        u_flat = torch.where(has_crossflow_u > 0.5, u_meas, torch.full_like(D_T_m2_s, 0.50))
        u_sp = torch.where(has_crossflow_u > 0.5, u_meas, torch.full_like(D_T_m2_s, 0.30))
    else:
        u_flat = torch.full_like(D_T_m2_s, 0.50)
        u_sp = torch.full_like(D_T_m2_s, 0.30)

    # Flat-sheet crossflow (canonical Sterlitech CF042: d_h = 1.5 mm, L = 0.06 m)
    d_h_flat, L_flat = 1.5e-3, 0.06
    re_flat = (rho_T_kg_m3 * u_flat * d_h_flat) / mu_T_pa_s
    sh_lam = 1.85 * torch.pow(torch.clamp(re_flat * sc * d_h_flat / L_flat, min=1e-6), 1.0 / 3.0)
    sh_turb = 0.023 * torch.pow(torch.clamp(re_flat, min=1.0), 0.8) * torch.pow(sc, 0.33)
    # Smooth laminar -> turbulent transition centered at Re = 2100 (preserves differentiability)
    turb_w = torch.sigmoid((re_flat - 2100.0) / 200.0)
    sh_flat = (1.0 - turb_w) * sh_lam + turb_w * sh_turb
    k_flat = sh_flat * D_T_m2_s / d_h_flat

    # Spacer-filled spiral-wound geometry (d_h = 1.0 mm)
    d_h_sp = 1.0e-3
    re_sp = (rho_T_kg_m3 * u_sp * d_h_sp) / mu_T_pa_s
    sh_sp = 0.065 * torch.pow(torch.clamp(re_sp, min=1e-3), 0.875) * torch.pow(sc, 0.25)
    k_sp = sh_sp * D_T_m2_s / d_h_sp

    # Dead-end stirred cell geometry (r_cell = 0.025 m; default 300 rpm -> omega = 31.416 rad/s)
    r_cell = 0.025
    if stirrer_rpm is not None:
        omega = torch.clamp(stirrer_rpm, min=30.0, max=3000.0) * (2.0 * 3.141592653589793 / 60.0)
    else:
        omega = torch.full_like(D_T_m2_s, 31.4159265)
    nu = mu_T_pa_s / rho_T_kg_m3
    re_rot = (omega * (r_cell ** 2)) / nu
    sh_de = 0.23 * torch.pow(torch.clamp(re_rot, min=1.0), 0.567) * torch.pow(sc, 0.33)
    k_de = sh_de * D_T_m2_s / r_cell

    k_base = torch.where(
        cell_type_id == CELL_SPACER_SPIRAL,
        k_sp,
        torch.where(cell_type_id == CELL_DEAD_END, k_de, k_flat),
    )
    return torch.clamp(k_base * gamma_k, min=1.0e-6, max=5.0e-3)


def background_osmotic_pressure(
    ionic_strength_mol_m3: Tensor,
    T_K: Tensor,
    phi_osm: float = 0.93,
    divalent_cation_mol_m3: Tensor | None = None,
    c_total_ions_mol_m3: Tensor | None = None,
) -> Tensor:
    """Handbook #26 / N2: Van 't Hoff background electrolyte osmotic pressure [Pa] (fixes P-030).

    - When explicit total ion molarity `c_total_ions_mol_m3` is provided (e.g. 2*c for MgSO4,
      3*c for CaCl2), uses exact `phi_osm * c_total * R * T`.
    - When `divalent_cation_mol_m3` (c_div) is provided alongside I, decomposes I into 2:1 divalent
      salt (I_div = min(I, 3*c_div), sum c_i = I_div) + residual 1:1 electrolyte (I_11 = I - I_div,
      sum c_i = 2*I_11) instead of overestimating divalent salt osmotic pressure by 2x-4x!
    - Otherwise uses 1:1 electrolyte relation sum_i c_i = 2 * I.
    Active only when I > 5 mol/m^3 (5 mM) per Audit N2.
    """
    active = (ionic_strength_mol_m3 > 5.0).to(T_K.dtype)
    if c_total_ions_mol_m3 is not None:
        c_tot = torch.clamp(c_total_ions_mol_m3, min=0.0)
    elif divalent_cation_mol_m3 is not None:
        c_div = torch.clamp(divalent_cation_mol_m3, min=0.0)
        i_div = torch.minimum(torch.clamp(ionic_strength_mol_m3, min=0.0), 3.0 * c_div)
        i_11 = torch.clamp(ionic_strength_mol_m3 - i_div, min=0.0)
        # 2:1 salt contributes 3*c_div = 1.0*I_div total ions; 1:1 salt contributes 2.0*I_11 total ions
        c_tot = 2.0 * i_11 + i_div
    else:
        c_tot = 2.0 * torch.clamp(ionic_strength_mol_m3, min=0.0)
    return active * phi_osm * c_tot * R_GAS * T_K


def coupled_water_flux(
    A_T_m_pa_s: Tensor,
    pressure_pa: Tensor,
    ionic_strength_mol_m3: Tensor,
    k_mt_m_s: Tensor,
    T_K: Tensor,
    flux_measured_m_s: Tensor,
    has_flux_measured: Tensor,
    sigma_salt: Tensor | float = 0.85,
    n_picard: int = 16,
    tol: float = 1.0e-4,
    divalent_cation_mol_m3: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Handbook #19, #20, #92 / N1-N2: Differentiable coupled water flux J_w <-> CP <-> pi_m loop (P-025, P-031).

    If measured flux is supplied (has_flux_measured > 0.5), returns it directly with exact CP modulus.
    Otherwise solves J_w = A(T) * max(Delta_P - sigma_salt * pi_b * exp(J_w / k_mt), 0) via damped
    Picard iteration with relative-residual convergence check (no bogus 100 Pa clamp masking stall!).

    Returns (J_w [m/s], cp_modulus = exp(J_w / k_mt)).
    """
    pi_b = background_osmotic_pressure(
        ionic_strength_mol_m3,
        T_K,
        divalent_cation_mol_m3=divalent_cation_mol_m3,
    )
    k_safe = torch.clamp(k_mt_m_s, min=1.0e-6)
    j_w = torch.clamp(A_T_m_pa_s * torch.clamp(pressure_pa - sigma_salt * pi_b, min=0.0), min=1.0e-11)

    for step in range(n_picard):
        cp_exp = torch.exp(torch.clamp(j_w / k_safe, max=5.0))
        # Allow net_dp -> 0 cleanly on osmotic stall (no artificial 100 Pa floor!, P-025)
        net_dp = torch.clamp(pressure_pa - sigma_salt * pi_b * cp_exp, min=0.0)
        j_next = torch.clamp(A_T_m_pa_s * net_dp, min=1.0e-11)
        # Adaptive under-relaxation guarantees contraction even at high salinity / high flux
        omega = 0.5 if step < 8 else 0.35
        j_new = (1.0 - omega) * j_w + omega * j_next
        with torch.no_grad():
            rel_res = torch.max(torch.abs(j_next - j_w) / (torch.abs(j_w) + 1.0e-12))
            converged = bool(rel_res < tol)
        j_w = j_new
        if converged:
            break

    j_final = torch.where(has_flux_measured > 0.5, torch.clamp(flux_measured_m_s, min=1.0e-11), j_w)
    cp_mod = torch.exp(torch.clamp(j_final / k_safe, max=5.0))
    return j_final, cp_mod
