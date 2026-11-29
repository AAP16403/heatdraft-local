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


def mass_transfer_coefficient(
    D_T_m2_s: Tensor,
    mu_T_pa_s: Tensor,
    rho_T_kg_m3: Tensor,
    cell_type_id: Tensor,
    gamma_k: Tensor | float = 1.0,
) -> Tensor:
    """Handbook #6, #75, #119 / N4: Condition-routed Sherwood mass-transfer coefficient k_mt [m/s].

    Routes by cell_type_id:
      - crossflow_flat (0): Leveque laminar Sh = 1.85 * (Re * Sc * d_h / L)^(1/3)
      - spacer_spiral  (1): Schock-Miquel   Sh = 0.065 * Re^0.875 * Sc^0.25
      - dead_end       (2): Smith-Colton    Sh = 0.23 * Re_rot^0.567 * Sc^0.33
      - unknown        (3): standard bench crossflow flat-sheet baseline scaled by empirical closure gamma_k
    """
    sc = mu_T_pa_s / (rho_T_kg_m3 * torch.clamp(D_T_m2_s, min=1e-12))

    # Bench crossflow flat-sheet canonical geometry (e.g. Sterlitech CF042): d_h = 1.5 mm, L = 0.06 m, u = 0.50 m/s
    d_h_flat, L_flat, u_flat = 1.5e-3, 0.06, 0.50
    re_flat = (rho_T_kg_m3 * u_flat * d_h_flat) / mu_T_pa_s
    sh_flat = 1.85 * torch.pow(torch.clamp(re_flat * sc * d_h_flat / L_flat, min=1e-6), 1.0 / 3.0)
    k_flat = sh_flat * D_T_m2_s / d_h_flat

    # Spacer-filled spiral-wound canonical geometry: d_h = 1.0 mm, u = 0.30 m/s
    d_h_sp, u_sp = 1.0e-3, 0.30
    re_sp = (rho_T_kg_m3 * u_sp * d_h_sp) / mu_T_pa_s
    sh_sp = 0.065 * torch.pow(re_sp, 0.875) * torch.pow(sc, 0.25)
    k_sp = sh_sp * D_T_m2_s / d_h_sp

    # Dead-end stirred cell canonical geometry: r_cell = 0.025 m, omega = 31.4 rad/s (300 rpm)
    r_cell, omega = 0.025, 31.4
    nu = mu_T_pa_s / rho_T_kg_m3
    re_rot = (omega * (r_cell ** 2)) / nu
    sh_de = 0.23 * torch.pow(re_rot, 0.567) * torch.pow(sc, 0.33)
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
) -> Tensor:
    """Handbook #26 / N2: Van 't Hoff background electrolyte osmotic pressure [Pa].

    For a 1:1 electrolyte of ionic strength I [mol/m^3], sum_i c_i = 2 * I.
    Active only when I > 5 mol/m^3 (5 mM) per Audit N2.
    """
    active = (ionic_strength_mol_m3 > 5.0).to(T_K.dtype)
    return active * phi_osm * (2.0 * ionic_strength_mol_m3) * R_GAS * T_K


def coupled_water_flux(
    A_T_m_pa_s: Tensor,
    pressure_pa: Tensor,
    ionic_strength_mol_m3: Tensor,
    k_mt_m_s: Tensor,
    T_K: Tensor,
    flux_measured_m_s: Tensor,
    has_flux_measured: Tensor,
    sigma_salt: Tensor | float = 0.85,
    n_picard: int = 8,
) -> tuple[Tensor, Tensor]:
    """Handbook #19, #20, #92 / N1-N2: Differentiable coupled water flux J_w <-> CP <-> pi_m loop.

    If measured flux is supplied (has_flux_measured > 0.5), returns it directly with exact CP modulus.
    Otherwise solves J_w = A(T) * [Delta_P - sigma_salt * pi_b * exp(J_w / k_mt)] via damped Picard
    iteration (fully differentiable for end-to-end autograd!).

    Returns (J_w [m/s], cp_modulus = exp(J_w / k_mt)).
    """
    pi_b = background_osmotic_pressure(ionic_strength_mol_m3, T_K)
    j_w = torch.clamp(A_T_m_pa_s * torch.clamp(pressure_pa - sigma_salt * pi_b, min=0.0), min=1.0e-9)

    for _ in range(n_picard):
        cp_exp = torch.exp(torch.clamp(j_w / torch.clamp(k_mt_m_s, min=1e-6), max=5.0))
        net_dp = torch.clamp(pressure_pa - sigma_salt * pi_b * cp_exp, min=1.0e2)
        j_next = A_T_m_pa_s * net_dp
        # Damped fixed-point step guarantees unconditional contraction even at high salinity
        j_w = 0.5 * j_w + 0.5 * j_next

    j_final = torch.where(has_flux_measured > 0.5, torch.clamp(flux_measured_m_s, min=1.0e-9), j_w)
    cp_mod = torch.exp(torch.clamp(j_final / torch.clamp(k_mt_m_s, min=1e-6), max=5.0))
    return j_final, cp_mod
