"""Stages 6, 7, 8: First-principles partitioning, hindered pore & SD transport, film CP, and sorption.

Pure differentiable PyTorch implementations of EQUATION_SEQUENCE.md (Stages 6-8).
SI units throughout. Every exact law is verified against next_phase/ SI formulas and MATLAB 1D ENP.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from heatdraft.constants import BOLTZMANN, E_CHARGE, EPSILON_0
from heatdraft.physics.fluid_solute import water_dielectric
from heatdraft.physics.membrane_state import bowen_pore_dielectric

# Dechadilok-Deen (2006) polynomial coefficients for H(lambda) = Phi_s * K_d
_DD_H_COEFFS = (-1.56034, 0.528155, 1.91521, -2.81903, 0.270788, 1.10115, -0.435933)

# 11-point Gauss-Hermite nodes and normalized weights for exact log-normal PSD integration (N7, P-040)
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(11)
_GH_Z = (math.sqrt(2.0) * _GH_X).astype(np.float64)            # standard normal nodes z_i
_GH_WEIGHT = (_GH_W / math.sqrt(math.pi)).astype(np.float64)   # weights summing to 1.0
_GH_CACHE: dict[tuple[torch.device, torch.dtype], tuple[Tensor, Tensor]] = {}


def _get_gh_tensors(device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    key = (device, dtype)
    cached = _GH_CACHE.get(key)
    if cached is None:
        cached = (
            torch.tensor(_GH_Z, device=device, dtype=dtype),
            torch.tensor(_GH_WEIGHT, device=device, dtype=dtype),
        )
        _GH_CACHE[key] = cached
    return cached


# ---------------------------------------------------------------- Steric (N5, N6)
def ferry_partition(lam: Tensor) -> Tensor:
    """N5: Ferry steric partitioning Phi_s = (1 - lambda)^2 for lambda < 1, else 0."""
    return torch.clamp(1.0 - lam, min=0.0) ** 2


def dechadilok_deen(lam: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """N6: Dechadilok-Deen (2006) hydrodynamic hindrance factors (H, K_d, K_c, sigma).

    Valid for 0 <= lambda < 0.95. Above 0.95, smoothly clamps lambda for K_d/K_c evaluation
    while Phi_s naturally vanishes at lambda >= 1, keeping gradients finite everywhere.
    """
    lam_pos = torch.clamp(lam, min=0.0)
    lam_dd = torch.clamp(lam_pos, min=0.0, max=0.949)

    log_term = torch.where(lam_dd > 1e-12, lam_dd * torch.log(torch.clamp(lam_dd, min=1e-12)), torch.zeros_like(lam_dd))
    h_dd = 1.0 + (9.0 / 8.0) * log_term
    p = lam_dd
    for c in _DD_H_COEFFS:
        h_dd = h_dd + c * p
        p = p * lam_dd
    h_dd = torch.clamp(h_dd, min=1e-6)

    phi_dd = torch.clamp(1.0 - lam_dd, min=1e-4) ** 2
    k_d = torch.clamp(h_dd / phi_dd, min=1e-4, max=1.0)

    kc_num = 1.0 + 3.867 * lam_dd - 1.907 * (lam_dd ** 2) - 0.834 * (lam_dd ** 3)
    kc_den = 1.0 + 1.867 * lam_dd - 0.741 * (lam_dd ** 2)
    k_c = torch.clamp(kc_num / kc_den, min=0.5, max=2.0)

    phi_s = ferry_partition(lam_pos)
    h_out = torch.where(lam_pos < 1.0, phi_s * k_d, torch.zeros_like(lam_pos))
    sigma = torch.clamp(1.0 - phi_s * k_c, min=0.0, max=1.0)
    return h_out, k_d, k_c, sigma


# ---------------------------------------------------------------- Electrostatics & Dielectric (N12, N15, N16)
def donnan_partition(
    z_bar: Tensor,
    X_d_mol_m3: Tensor,
    ionic_strength_mol_m3: Tensor,
) -> Tensor:
    """N12: Ideal Donnan partitioning for BOTH co-ion exclusion and counter-ion enrichment.

    Co-ion (z_bar * X_d > 0):      Phi_D = ((sqrt(X_d^2 + 4 I^2) - |X_d|) / (2 I))^|z_bar|  <= 1
    Counter-ion (z_bar * X_d < 0): Phi_D = ((sqrt(X_d^2 + 4 I^2) + |X_d|) / (2 I))^|z_bar|  >= 1
    Smoothly transitions through Phi_D = 1 at z_bar = 0 or X_d = 0!
    """
    I_safe = torch.clamp(ionic_strength_mol_m3, min=0.05)
    ratio = X_d_mol_m3 / (2.0 * I_safe)
    log_phi = -z_bar * torch.asinh(ratio)
    return torch.exp(torch.clamp(log_phi, min=-12.0, max=4.0))


def two_interface_donnan_transport_factor(
    z_bar: Tensor,
    X_d_mol_m3: Tensor,
    ionic_strength_mol_m3: Tensor,
    counter_ion_beta: Tensor | float = 0.6,
) -> Tensor:
    """C^1-smooth two-interface (feed + permeate) Donnan transport factor for 1D pore ENP (fixes P-035).

    - Co-ion (log_phi <= 0): exact Phi_D = exp(log_phi) in (0, 1], slope = 1.0 at log_phi = 0.
    - Counter-ion (log_phi > 0): 1 + beta * tanh(log_phi / beta), saturating at 1 + beta
      with EXACT matching slope = 1.0 at log_phi = 0 (no derivative kink!).
    """
    I_safe = torch.clamp(ionic_strength_mol_m3, min=0.05)
    log_phi = -z_bar * torch.asinh(X_d_mol_m3 / (2.0 * I_safe))
    co_ion = torch.exp(torch.clamp(log_phi, min=-12.0, max=0.0))
    beta_t = torch.clamp(torch.as_tensor(counter_ion_beta, device=z_bar.device, dtype=z_bar.dtype), min=1.0e-4)
    counter_ion = 1.0 + beta_t * torch.tanh(torch.clamp(log_phi, min=0.0, max=12.0) / beta_t)
    return torch.where(log_phi <= 0.0, co_ion, counter_ion)


def nf_dual_pathway_intrinsic_passage(
    P_pore: Tensor,
    J_w_m_s: Tensor,
    B_matrix_m_s: Tensor,
    f_matrix_coupling: Tensor,
) -> Tensor:
    """Dual-pathway NF neutral transport: parallel hindered pore flow + polyamide matrix SD leakage.

    P_dual = 1 - (1 - P_pore) * (1 - f_mat * P_mat)
    Guarantees P_dual in [0, 1], reduces identically to P_pore when f_mat = 0 or B_mat -> 0.
    """
    p_mat = solution_diffusion_intrinsic_passage(J_w_m_s, B_matrix_m_s)
    f_safe = torch.clamp(f_matrix_coupling, min=0.0, max=0.98)
    return torch.clamp(1.0 - (1.0 - torch.clamp(P_pore, 0.0, 1.0)) * (1.0 - f_safe * p_mat), min=0.0, max=1.0)


def born_dielectric_partition(
    z_rms: Tensor,
    r_s_m: Tensor,
    eps_p: Tensor,
    T_K: Tensor,
    eps_b: Tensor | float | None = None,
) -> Tensor:
    """N15: Born dielectric solvation exclusion evaluated on z_rms with T-dependent eps_b(T) (fixes P-017).

    Delta W_B = z_rms^2 * e^2 / (8 pi eps_0 r_s) * (1/eps_p - 1/eps_b(T))
    Phi_B = exp(-Delta W_B / (k_B T)).
    """
    eps_eff = water_dielectric(T_K) if eps_b is None else eps_b
    r_safe = torch.clamp(r_s_m, min=1.0e-10)
    delta_inv_eps = torch.clamp(1.0 / torch.clamp(eps_p, min=4.0) - 1.0 / eps_eff, min=0.0)
    delta_w = ((z_rms ** 2) * (E_CHARGE ** 2)) / (8.0 * math.pi * EPSILON_0 * r_safe) * delta_inv_eps
    exponent = torch.clamp(delta_w / (BOLTZMANN * T_K), min=0.0, max=30.0)
    return torch.exp(-exponent)


def image_force_partition(
    z_rms: Tensor,
    r_p_m: Tensor,
    lambda_D_m: Tensor,
    ionic_strength_mol_m3: Tensor,
    T_K: Tensor,
    alpha_im: Tensor | float = 0.5,
    eps_b: Tensor | float | None = None,
    apply_low_i_gate: bool = True,
) -> Tensor:
    """N16: Yaroshchuk image-force dielectric exclusion with T-dependent eps_b(T) (fixes P-017, P-033).

    Delta W_im / (k_B T) = - (z_rms^2 * l_B(T) / (2 r_p)) * alpha_im * ln(1 - exp(-r_p / lambda_D))
    where Bjerrum length l_B(T) = e^2 / (4 pi eps_0 eps_b(T) k_B T).
    """
    eps_eff = water_dielectric(T_K) if eps_b is None else eps_b
    l_B = (E_CHARGE ** 2) / (4.0 * math.pi * EPSILON_0 * eps_eff * BOLTZMANN * T_K)
    kappa_rp = torch.clamp(r_p_m / torch.clamp(lambda_D_m, min=1e-10), min=1e-4, max=20.0)
    neg_log_term = -torch.log(torch.clamp(1.0 - torch.exp(-kappa_rp), min=1e-7))
    w_im_kt = (z_rms ** 2) * (l_B / (2.0 * torch.clamp(r_p_m, min=1e-10))) * alpha_im * neg_log_term
    if apply_low_i_gate:
        gate = torch.sigmoid((10.0 - ionic_strength_mol_m3) / 2.0)
    else:
        gate = 1.0
    return torch.exp(-torch.clamp(gate * w_im_kt, min=0.0, max=20.0))


# ---------------------------------------------------------------- Core Transport Laws (6A, 6B, 6C)
def solution_diffusion_intrinsic_passage(
    J_w_m_s: Tensor,
    B_m_s: Tensor,
) -> Tensor:
    """Handbook #7 / N22: Dense RO Solution-Diffusion intrinsic passage P_int = B / (J_w + B)."""
    j_safe = torch.clamp(J_w_m_s, min=1e-12)
    b_safe = torch.clamp(B_m_s, min=1e-14)
    return b_safe / (j_safe + b_safe)


def spiegler_kedem_intrinsic_passage(
    sigma: Tensor,
    J_w_m_s: Tensor,
    P_s_m_s: Tensor,
) -> Tensor:
    """Handbook #10 (ED-1 FIXED!): Corrected Spiegler-Kedem-Katchalsky intrinsic passage.

    F = exp(-(1 - sigma) * J_w / P_s)
    R_int = sigma * (1 - F) / (1 - sigma * F)  ==>  P_int = 1 - R_int = (1 - sigma) / (1 - sigma * F).
    """
    one_minus_sigma = torch.clamp(1.0 - sigma, min=0.0, max=1.0)
    p_s_safe = torch.clamp(P_s_m_s, min=1e-15)
    expo = torch.clamp(-one_minus_sigma * J_w_m_s / p_s_safe, min=-50.0, max=0.0)
    F = torch.exp(expo)
    denom = torch.clamp(1.0 - sigma * F, min=1e-12)
    p_int = one_minus_sigma / denom
    return torch.clamp(p_int, min=0.0, max=1.0)


def hindered_enp_intrinsic_passage(
    K_c: Tensor,
    K_d: Tensor,
    Phi_tot: Tensor,
    J_w_m_s: Tensor,
    dx_over_eps_m: Tensor,
    D_T_m2_s: Tensor,
    *,
    allow_negative_rejection: bool = False,
) -> Tensor:
    """N13: Exact trace-limit hindered extended Nernst-Planck / DSPM-DE intrinsic passage (P-024).

    Pe' = K_c * J_w * (dx/eps) / (K_d * D_inf)
    P_int = (K_c * Phi_tot) / (1 - (1 - K_c * Phi_tot) * exp(-Pe'))
    When `allow_negative_rejection=True`, preserves physical counter-ion enrichment passage
    P_int > 1.0 (R_int < 0, capped at 2.0) instead of hard-clamping at 1.0.
    """
    pe = (K_c * J_w_m_s * dx_over_eps_m) / torch.clamp(K_d * D_T_m2_s, min=1e-22)
    exp_neg_pe = torch.exp(torch.clamp(-pe, min=-50.0, max=0.0))
    kc_phi = K_c * Phi_tot
    denom = torch.clamp(1.0 - (1.0 - kc_phi) * exp_neg_pe, min=1e-12)
    p_int = kc_phi / denom
    upper = 2.0 if allow_negative_rejection else 1.0
    return torch.clamp(p_int, min=0.0, max=upper)


def precompute_psd_steric_grid(
    r_eff_m: Tensor,
    r_p_m: Tensor,
    sigma_star: Tensor,
) -> dict[str, Tensor]:
    """Compute the shared log-normal PSD steric quadrature grid ONCE per forward pass (N7, fixes P-022).

    Uses exact Hagen-Poiseuille volumetric flow weighting q(r) ~ r^4 and local pore velocity
    ratio v(r_i)/v_bar = r_i^2 * <r^2> / <r^4> (exact volumetric flux conservation!).
    """
    device, dtype = r_p_m.device, r_p_m.dtype
    z_nodes, w_nodes = _get_gh_tensors(device, dtype)                # [Q], [Q]
    s = torch.log(torch.clamp(sigma_star, min=1.02, max=2.5))        # [B]
    # Use dimensionless u_r = r_i / r_p ~ O(1) to eliminate float32 underflow on (r_p)^4 ~ 1e-38!
    u_r = torch.exp(s.unsqueeze(-1) * z_nodes.unsqueeze(0))
    r_grid = r_p_m.unsqueeze(-1) * u_r

    # Exact Hagen-Poiseuille volumetric weighting q(r) ~ r^4 (fixes P-022 r^2 weight error!)
    u2 = u_r ** 2
    u4 = u2 ** 2
    area_w = u2 * w_nodes.unsqueeze(0)
    flow_w = u4 * w_nodes.unsqueeze(0)
    area_den = torch.clamp(torch.sum(area_w, dim=-1), min=1e-12)
    flow_den = torch.clamp(torch.sum(flow_w, dim=-1), min=1e-12)
    # Local pore velocity relative to area-averaged velocity: sum(area_w * v_rel) / area_den == 1.0 identically!
    v_rel_grid = u2 * (area_den / flow_den).unsqueeze(-1)

    lam_grid = r_eff_m.unsqueeze(-1) / torch.clamp(r_grid, min=1e-10)
    phi_s_grid = ferry_partition(lam_grid)
    _, k_d_grid, k_c_grid, sigma_grid = dechadilok_deen(lam_grid)
    return {
        "r_grid": r_grid,
        "flow_w": flow_w,
        "flow_den": flow_den,
        "v_rel_grid": v_rel_grid,
        "phi_s_grid": phi_s_grid,
        "k_d_grid": k_d_grid,
        "k_c_grid": k_c_grid,
        "sigma_grid": sigma_grid,
    }


def compute_psd_born_grid(
    z_rms: Tensor,
    r_s_m: Tensor,
    r_grid: Tensor,
    eps_star: Tensor,
    T_K: Tensor,
) -> Tensor:
    """Evaluate per-node confined dielectric eps_p(r_i) and Born exclusion Phi_B(r_i) across PSD nodes (P-022)."""
    eps_p_grid = bowen_pore_dielectric(
        r_grid,
        eps_star=eps_star.unsqueeze(-1),
        T_K=T_K.unsqueeze(-1),
    )
    return born_dielectric_partition(
        z_rms.unsqueeze(-1),
        r_s_m.unsqueeze(-1),
        eps_p_grid,
        T_K.unsqueeze(-1),
    )


def psd_hindered_pore_passage(
    r_eff_m: Tensor,
    r_p_m: Tensor,
    sigma_star: Tensor,
    phi_non_steric: Tensor,
    J_w_m_s: Tensor,
    dx_over_eps_m: Tensor,
    D_T_m2_s: Tensor,
    mode: str = "enp",
    *,
    psd_cache: dict[str, Tensor] | None = None,
    allow_negative_rejection: bool = False,
) -> Tensor:
    """N7: Log-normal PSD integral with Hagen-Poiseuille r^4 flow weighting & per-pore velocity (fixes P-022).

    Evaluates exact Gauss-Hermite quadrature over ln(r) ~ N(ln(r_p), (ln sigma*)^2):
      P_int = integral [ P_pore(r, v(r)) * r^4 * f(r) dr ] / integral [ r^4 * f(r) dr ]
    Accepts `phi_non_steric` of shape [B] (broadcast) OR [B, Q] (per-pore Phi_B(r_i)*Phi_D*Phi_im).
    """
    g = psd_cache if psd_cache is not None else precompute_psd_steric_grid(r_eff_m, r_p_m, sigma_star)
    phi_ns = phi_non_steric.unsqueeze(-1) if phi_non_steric.ndim == 1 else phi_non_steric
    phi_tot_grid = g["phi_s_grid"] * phi_ns
    j_node_grid = J_w_m_s.unsqueeze(-1) * g["v_rel_grid"]

    if mode == "skk":
        p_s_grid = (phi_tot_grid * g["k_d_grid"] * D_T_m2_s.unsqueeze(-1)) / torch.clamp(
            dx_over_eps_m.unsqueeze(-1), min=1e-12
        )
        sigma_eff = torch.clamp(1.0 - phi_tot_grid * g["k_c_grid"], min=0.0, max=1.0)
        p_grid = spiegler_kedem_intrinsic_passage(sigma_eff, j_node_grid, p_s_grid)
    else:
        p_grid = hindered_enp_intrinsic_passage(
            g["k_c_grid"],
            g["k_d_grid"],
            phi_tot_grid,
            j_node_grid,
            dx_over_eps_m.unsqueeze(-1),
            D_T_m2_s.unsqueeze(-1),
            allow_negative_rejection=allow_negative_rejection,
        )

    num = torch.sum(p_grid * g["flow_w"], dim=-1)
    upper = 2.0 if allow_negative_rejection else 1.0
    return torch.clamp(num / g["flow_den"], min=0.0, max=upper)


# ---------------------------------------------------------------- Stage 7: Film-Theory CP (ED-2 FIXED!)
def film_theory_observed_rejection(
    R_int: Tensor,
    J_w_m_s: Tensor,
    k_mt_m_s: Tensor,
    *,
    allow_negative_rejection: bool = False,
) -> Tensor:
    """Handbook #19, #48 / N3 (ED-2 FIXED!): Real -> Observed rejection under film-theory CP (P-024).

    R_obs = R_int * exp(-J_w / k_mt) / (1 - R_int * (1 - exp(-J_w / k_mt)))
    Guaranteed: J_w > 0 lowers |R_obs| <= |R_int|; unconditionally non-singular for R_int in [-1, 1].
    """
    lo = -1.0 if allow_negative_rejection else 0.0
    r_clamped = torch.clamp(R_int, min=lo, max=1.0)
    e_neg = torch.exp(torch.clamp(-J_w_m_s / torch.clamp(k_mt_m_s, min=1e-6), min=-20.0, max=0.0))
    denom = torch.clamp(1.0 - r_clamped * (1.0 - e_neg), min=1e-12)
    return torch.clamp((r_clamped * e_neg) / denom, min=lo, max=1.0)


# ---------------------------------------------------------------- Stage 8: Transient Sorption (N26-N28)
def transient_sorption_apparent_rejection(
    R_obs_ss: Tensor,
    t_meas_s: Tensor,
    has_time: Tensor,
    J_w_m_s: Tensor,
    feed_conc_mol_m3: Tensor,
    log_d_ph: Tensor,
    q_max_mol_kg: Tensor,
    K_L_m3_mol: Tensor,
    m_mem_per_area_kg_m2: Tensor | float = 0.05,
    z_bar: Tensor | None = None,
    *,
    allow_negative_rejection: bool = False,
) -> tuple[Tensor, Tensor]:
    """Handbook #76 / N26-N28: Transient hydrophobic adsorption breakthrough apparent rejection (fixes P-023, P-034).

    Active ONLY when logD(pH) > 2.0, |z_bar| < 0.30 (neutral hydrophobic solute), and t_meas is present:
      q_eq = q_max * K_L * c_f / (1 + K_L * c_f)
      t_bt = (q_eq * m_mem / A_m) / (J_w * c_f)
      tau = t_meas / t_bt
      R_app(t) = 1 - (1 - R_obs_ss) * (1 - exp(-tau))
    Returns (R_app, tau).
    """
    c_safe = torch.clamp(feed_conc_mol_m3, min=1e-9)
    q_eq = (q_max_mol_kg * K_L_m3_mol * c_safe) / (1.0 + K_L_m3_mol * c_safe)
    t_bt = torch.clamp((q_eq * m_mem_per_area_kg_m2) / torch.clamp(J_w_m_s * c_safe, min=1e-15), min=1.0, max=1.0e8)
    tau = torch.where(has_time > 0.5, torch.clamp(t_meas_s, min=1.0) / t_bt, torch.full_like(t_bt, 100.0))

    # Smooth physical activation for NEUTRAL hydrophobic solutes (logD > 2 AND |z_bar| < 0.30, P-023)
    hydro_gate = torch.sigmoid((log_d_ph - 2.0) / 0.4) * (has_time > 0.5).to(R_obs_ss.dtype)
    if z_bar is not None:
        neut_gate = torch.sigmoid((0.30 - torch.abs(z_bar)) / 0.08)
        hydro_gate = hydro_gate * neut_gate
    breakthrough_frac = 1.0 - torch.exp(-torch.clamp(tau, min=0.0, max=50.0))
    p_obs = 1.0 - R_obs_ss
    p_app = p_obs * (1.0 - hydro_gate * (1.0 - breakthrough_frac))
    lo = -1.0 if allow_negative_rejection else 0.0
    return torch.clamp(1.0 - p_app, min=lo, max=1.0), tau
