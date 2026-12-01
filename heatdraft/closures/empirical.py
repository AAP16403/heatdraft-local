"""The 6 Empirical Constitutive Closures (EQUATION_SEQUENCE.md).

Strict architectural separation:
  - LiteratureClosures: Pure physics mode (ZERO learned ML). Uses only textbook / datasheet
    constitutive parameters (used in Milestone 2 Pure Physics baseline).
  - BoundedMLClosures: Milestone 3 mode. Attaches compact, regularized PyTorch ML networks
    ONLY to these 6 named empirical closures, bounded around their literature priors via tanh
    in log-space so every parameter stays physically realizable.

No closure has any path to add an unconstrained residual to the final rejection output.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from heatdraft.routing.router import MEM_RO


@dataclass(frozen=True)
class ClosureOutputs:
    """Named, bounded outputs of all 6 empirical constitutive closures."""

    # Closure #1: Effective pore geometry, PSD spread & solute steric hydration/orientation factor
    r_p_eff_m: Tensor           # [m]
    sigma_star: Tensor          # dimensionless (> 1.02)
    compaction_modulus_pa: Tensor  # [Pa]
    r_solute_scale: Tensor      # dimensionless hydration/dehydration factor on r_eff [0.55, 1.65]

    # Closure #2: pH-dependent membrane charge density parameters
    charge_scale: Tensor        # dimensionless multiplier on Grahame X_d magnitude
    pk_cooh: Tensor             # carboxyl site pKa
    k_ca_m3_mol: Tensor         # Ca2+ bridging affinity [m^3/mol]

    # Closure #3: Confined pore dielectric & image force
    eps_star: Tensor            # interfacial water dielectric in pore [6, 60]
    alpha_im: Tensor            # image-force coupling [0.05, 1.5]

    # Closure #4: Sherwood mass-transfer prefactor multiplier
    gamma_k: Tensor             # multiplier on base Sherwood k_mt [0.2, 5.0]

    # Closure #5: Solute-membrane affinity K_m (LSER), pore affinity Phi_aff, free-volume D_m, defect floor
    log10_K_m: Tensor           # log10 membrane-water partition coefficient (RO SD)
    phi_pore_affinity: Tensor   # solute-membrane affinity factor inside NF/RO pores [0.15, 6.0]
    D_m_ratio: Tensor           # D_m / D_inf intra-membrane hindrance ratio
    p_defect: Tensor            # membrane defect passage floor [1e-4, 0.08]

    # Closure #6: Hydrophobic Langmuir sorption isotherm (for Stage 8 R4)
    q_max_mol_kg: Tensor        # maximum sorption capacity [mol/kg]
    K_L_m3_mol: Tensor          # Langmuir affinity [m^3/mol]

    # Audit ledger: normalized ML movement (zeros identically in Pure Physics mode)
    ml_deltas: dict[str, Tensor]

    # Optional Zone-Specialized Physics Closures (HeatDraft v2.1 / M6; None in pure M2/M3 mode)
    nf_matrix_leak_frac: Tensor | None = None      # Parallel NF polymer SD leakage coupling f_mat in [0, 0.90]
    nf_matrix_B_m_s: Tensor | None = None          # Dedicated NF polyamide matrix permeability B_NF [m/s]
    counter_ion_beta: Tensor | None = None         # Two-interface counter-ion Donnan coupling beta_ci in [0.05, 1.40]
    zone_eps_star: dict[str, Tensor] | None = None       # Zone-specific confined dielectric: Z3_CO, Z4_CI, Z5_ZW, Z6_PFAS
    zone_r_solute_scale: dict[str, Tensor] | None = None # Zone-specific hydration scale: Z2_NF, Z3_CO, Z4_CI, Z5_ZW, Z6_PFAS
    zone_phi_aff: dict[str, Tensor] | None = None        # Zone-specific pore affinity: Z2_NF, Z3_CO, Z4_CI, Z5_ZW, Z6_PFAS
    zone_charge_scale: dict[str, Tensor] | None = None   # Zone-specific charge scaling: Z3_CO, Z4_CI, Z6_PFAS
    pfas_k_ca_m3_mol: Tensor | None = None         # Dedicated PFAS Ca2+ bridging affinity [m^3/mol]


def _soft_bound(x: Tensor, limit: float) -> Tensor:
    """Smooth C^inf bound in (-limit, +limit) with exact identity slope near 0 (fixes P-154 dead clamps)."""
    return limit * torch.tanh(x / limit)


def _lser_base_log10_km(
    abraham_E: Tensor,
    abraham_S: Tensor,
    abraham_A: Tensor,
    abraham_B: Tensor,
    abraham_V: Tensor,
    has_abraham: Tensor,
    log_d_ph: Tensor,
    contact_angle_deg: Tensor,
) -> Tensor:
    """Literature Abraham LSER polyamide-water partition prior (fallback to logD when E-V absent).

    Typical polyamide-water LSER signs (Abraham / Verliefde):
      - Molar volume V (+): hydrophobic cavity drives partitioning into polymer
      - H-bond basicity B (-): strong water H-bond acceptors prefer staying in bulk water
      - Polarity/polarizability S (-): polar solutes resist partitioning into dense PA
      - Excess molar refraction E (+): aromatic/dispersive affinity
    """
    hydro_mem = (torch.clamp(contact_angle_deg, 15.0, 100.0) - 55.0) / 30.0
    lser = (
        -0.40
        + 0.35 * abraham_E
        - 0.65 * abraham_S
        - 0.20 * abraham_A
        - 1.35 * abraham_B
        + 1.60 * abraham_V
        + 0.20 * hydro_mem
    )
    fallback = 0.55 * log_d_ph - 0.60 + 0.15 * hydro_mem
    return torch.clamp(torch.where(has_abraham > 0.5, lser, fallback), min=-3.5, max=3.5)


class LiteratureClosures(nn.Module):
    """Pure-physics constitutive closures with ZERO machine learning (Milestone 2 baseline).

    Optional global physical scalars can be calibrated inside training folds, or left at
    exact textbook literature priors (`trainable_global_scalars=False`).
    """

    def __init__(self, trainable_global_scalars: bool = False) -> None:
        super().__init__()
        init_scalars = {
            "log_rp_scale": 0.0,
            "log_charge_scale": 0.0,
            "log_eps_star_scale": 0.0,
            "log_gamma_k": 0.0,
            "log_b_sd_scale": 0.0,
            "log_beta_fv": 0.0,
            "log_defect_scale": 0.0,
        }
        for name, val in init_scalars.items():
            t = torch.tensor(val, dtype=torch.float32)
            if trainable_global_scalars:
                self.register_parameter(name, nn.Parameter(t))
            else:
                self.register_buffer(name, t)

    def forward(self, state: dict[str, Tensor]) -> ClosureOutputs:
        rp_base = state["rp_registry_m"]
        dtype, device = rp_base.dtype, rp_base.device
        ones = torch.ones_like(rp_base)

        # Smoothly bounded global physical scalars (identically 1.0 / 0.0 in untuned literature mode; fixes P-154)
        d_rp = _soft_bound(self.log_rp_scale.to(dtype), 0.4)
        d_q = _soft_bound(self.log_charge_scale.to(dtype), 1.0)
        d_eps = _soft_bound(self.log_eps_star_scale.to(dtype), 0.55)
        d_gk = _soft_bound(self.log_gamma_k.to(dtype), 1.0)
        b_sd_shift = _soft_bound(self.log_b_sd_scale.to(dtype), 2.0)
        d_fv = _soft_bound(self.log_beta_fv.to(dtype), 0.8)
        d_def = _soft_bound(self.log_defect_scale.to(dtype), 1.5)

        rp_scale = torch.exp(d_rp)
        q_scale = torch.exp(d_q)
        eps_scale = torch.exp(d_eps)
        gk_scale = torch.exp(d_gk)
        beta_fv = 0.045 * torch.exp(d_fv)
        def_scale = torch.exp(d_def)

        # Closure #1: Pore geometry
        r_p_eff = torch.clamp(rp_base * rp_scale, min=1.2e-10, max=2.0e-9)
        sigma_star = torch.clamp(state["sigma_star_prior"], min=1.05, max=1.8)
        comp_mod = torch.full_like(rp_base, 2.0e7)

        # Closure #2: Membrane charge
        charge_scale = ones * q_scale
        pk_cooh = torch.full_like(rp_base, 4.2)
        k_ca = torch.full_like(rp_base, 0.25)

        # Closure #3: Confined dielectric (Bowen-Welfoot literature eps* ~ 31 for PA)
        eps_star = torch.clamp(31.0 * eps_scale * ones, min=6.0, max=60.0)
        alpha_im = torch.full_like(rp_base, 0.50)

        # Closure #4: Sherwood prefactor
        gamma_k = torch.clamp(ones * gk_scale, min=0.2, max=5.0)

        # Closure #5: Dense RO LSER K_m & free-volume D_m + defect floor
        # Decouple RO b_sd_shift from porous NF phi_pore_affinity (fixes P-154 leakage!)
        log10_km_base = _lser_base_log10_km(
            state["abraham_E"],
            state["abraham_S"],
            state["abraham_A"],
            state["abraham_B"],
            state["abraham_V"],
            state["has_abraham"],
            state["log_d_ph"],
            state["contact_angle_deg"],
        )
        log10_km = torch.clamp(log10_km_base + b_sd_shift, min=-4.0, max=4.0)
        # Free-volume diffusivity ratio D_m / D_inf = D0_rel * exp(-beta_fv * V_b^(2/3))
        v_b = torch.clamp(state["molar_volume_cm3_mol"], min=18.0, max=1200.0)
        d_m_ratio = torch.clamp(1.0e-3 * torch.exp(-beta_fv * torch.pow(v_b, 2.0 / 3.0)), min=1e-7, max=0.1)

        is_ro = (state["mem_class_id"] == MEM_RO).to(dtype)
        p_def_base = torch.where(is_ro > 0.5, torch.full_like(rp_base, 0.006), torch.full_like(rp_base, 0.025))
        p_defect = torch.clamp(p_def_base * def_scale, min=5e-4, max=0.08)

        # Closure #6: Hydrophobic Langmuir sorption isotherm
        log10_kl = torch.clamp(0.65 * state["log_d_ph"] - 1.5, min=-3.0, max=4.0)
        k_l = torch.pow(10.0, log10_kl)
        q_max = torch.full_like(rp_base, 0.02)

        zeros = torch.zeros_like(rp_base)
        return ClosureOutputs(
            r_p_eff_m=r_p_eff,
            sigma_star=sigma_star,
            compaction_modulus_pa=comp_mod,
            r_solute_scale=ones,
            charge_scale=charge_scale,
            pk_cooh=pk_cooh,
            k_ca_m3_mol=k_ca,
            eps_star=eps_star,
            alpha_im=alpha_im,
            gamma_k=gamma_k,
            log10_K_m=log10_km,
            phi_pore_affinity=torch.exp(torch.clamp(0.25 * log10_km_base, min=-0.8, max=0.8)),
            D_m_ratio=d_m_ratio,
            p_defect=p_defect,
            q_max_mol_kg=q_max,
            K_L_m3_mol=k_l,
            ml_deltas={
                "d_log_rp": d_rp * ones,
                "d_log_sigma_star": zeros,
                "d_log_r_solute": zeros,
                "d_log_charge": d_q * ones,
                "d_log_eps_star": d_eps * ones,
                "d_log_gamma_k": d_gk * ones,
                "d_log10_Km": b_sd_shift * ones,
                "d_log_phi_aff": zeros,
                "d_log_Dm": d_fv * ones,
                "d_log_p_defect": d_def * ones,
                "d_log_sorption": zeros,
            },
        )
