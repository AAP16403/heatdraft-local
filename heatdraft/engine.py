"""End-to-end Sequential, Condition-Routed Membrane Transport Engine (HeatDraft v2).

Executes Stages 1 -> 8 of EQUATION_SEQUENCE.md in strict physical order:
  Stage 1: Temperature-dependent fluid & solute bulk properties (mu, rho, D(T), r_s, r_eff, A(T))
  Stage 2: Multiprotic Henderson-Hasselbalch speciation (z_bar, z_rms, f_zw, logD(pH), lambda_D)
  Stage 3: Membrane microstructure, pH-dependent charge X_d(pH, Ca2+), confined dielectric eps_p
  Stage 4: Hydrodynamics (Sherwood k_mt) & coupled water flux J_w <-> CP <-> pi_m Picard loop
  Stage 5: Condition-based regime router (R0 Abstain, R1-R7 soft passage weights)
  Stage 6: Route-specific intrinsic transport (R1 Dense SD, R2 Steric SKK+PSD, R3/R6 Charged ENP+PSD,
           R5 Zwitterion Born+ENP, R7 Defect floor)
  Stage 7: Exact film-theory concentration polarization (R_int -> R_obs)
  Stage 8: Transient hydrophobic Langmuir sorption breakthrough (R4, conditionally gated)

Architectural invariant: NO_ADDITIVE_RESIDUAL = True.
Every prediction emits a complete per-row physical trace for full auditability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

import heatdraft
from heatdraft.closures.empirical import ClosureOutputs, LiteratureClosures
from heatdraft.physics.fluid_solute import (
    bulk_diffusivity_at_T,
    effective_entry_radius,
    pfas_micelle_adjusted_radius,
    stokes_radius_at_T,
    water_density,
    water_permeability_at_T,
    water_viscosity,
)
from heatdraft.physics.hydrodynamics import (
    CELL_CROSSFLOW_FLAT,
    CELL_DEAD_END,
    CELL_SPACER_SPIRAL,
    CELL_UNKNOWN,
    coupled_water_flux,
    mass_transfer_coefficient,
)
from heatdraft.physics.membrane_state import (
    bowen_pore_dielectric,
    compacted_pore_radius,
    effective_membrane_charge,
    hagen_poiseuille_thickness,
)
from heatdraft.physics.speciation import (
    debye_length_m,
    log_d_at_ph,
    multiprotic_speciation,
)
from heatdraft.physics.transport import (
    born_dielectric_partition,
    donnan_partition,
    film_theory_observed_rejection,
    image_force_partition,
    precompute_psd_steric_grid,
    psd_hindered_pore_passage,
    solution_diffusion_intrinsic_passage,
    transient_sorption_apparent_rejection,
    two_interface_donnan_transport_factor,
)
from heatdraft.routing.router import (
    ACTIVE_ROUTES,
    MEM_LOOSE_NF,
    MEM_RO,
    MEM_TIGHT_NF,
    RegimeRouter,
)

_MEM_CLASS_MAP = {"RO": MEM_RO, "tight-NF": MEM_TIGHT_NF, "loose-NF": MEM_LOOSE_NF}
_CELL_TYPE_MAP = {
    "crossflow_flat": CELL_CROSSFLOW_FLAT,
    "spacer_spiral": CELL_SPACER_SPIRAL,
    "dead_end": CELL_DEAD_END,
    "unknown": CELL_UNKNOWN,
}
_MAT_MAP = {"pip_pa": 0, "mpd_pa": 1, "spes": 2, "ca": 3, "rc": 4, "unknown": 5}
_PFAS_HEAD_MAP = {"none": 0, "carboxylate": 1, "sulfonate": 2, "sulfonamide": 3, "ether": 4, "other_pfas": 5}


def _col_tensor(df: pd.DataFrame, col: str, default: float, device: torch.device) -> tuple[Tensor, Tensor]:
    arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float32)
    mask = np.isfinite(arr)
    filled = np.where(mask, arr, np.float32(default))
    return torch.tensor(filled, device=device), torch.tensor(mask.astype(np.float32), device=device)


def dataframe_to_batch(df: pd.DataFrame, device: torch.device | str = "cpu") -> dict[str, Tensor]:
    """Convert a validated canonical SI DataFrame into a batched PyTorch tensor dict."""
    dev = torch.device(device)
    batch: dict[str, Tensor] = {}

    for col, default in (
        ("mw_g_mol", 200.0),
        ("molar_volume_cm3_mol", 180.0),
        ("d_bulk_25_m2_s", 6.5e-10),
        ("r_stokes_25_m", 3.5e-10),
        ("r_min_proj_m", 3.5e-10),
        ("r_max_proj_m", 4.5e-10),
        ("asphericity", 1.2),
        ("log_kow", 1.5),
        ("log_d_55", 1.5),
        ("log_d_74", 1.5),
        ("pka1", 7.0),
        ("pka2", 7.0),
        ("reported_charge", 0.0),
        ("tpsa_a2", 50.0),
        ("abraham_E", 0.0),
        ("abraham_S", 0.0),
        ("abraham_A", 0.0),
        ("abraham_B", 0.0),
        ("abraham_V", 1.5),
        ("mwco_da", 200.0),
        ("a_pwp_25_m_pa_s", 1.8e-11),
        ("rp_registry_m", 3.5e-10),
        ("sigma_star_prior", 1.25),
        ("delta_m_prior_m", 1.0e-7),
        ("iep_prior", 3.8),
        ("zeta_mV", -20.0),
        ("delta_m_charge_mol_m3", -20.0),
        ("contact_angle_deg", 55.0),
        ("roughness_nm", 25.0),
        ("ph", 7.0),
        ("pressure_pa", 1.0e6),
        ("flux_measured_m_s", 1.0e-5),
        ("temperature_k", 298.15),
        ("ionic_strength_mol_m3", 10.0),
        ("divalent_cation_mol_m3", 0.0),
        ("doc_mg_l", 0.0),
        ("feed_conc_mol_m3", 1.0e-3),
        ("meas_time_s", 600.0),
        ("rejection_frac", float("nan")),
    ):
        val, mask = _col_tensor(df, col, default, dev)
        batch[col] = val
        batch[f"has_{col}"] = mask

    batch["has_abraham"] = (
        batch["has_abraham_E"]
        * batch["has_abraham_S"]
        * batch["has_abraham_A"]
        * batch["has_abraham_B"]
        * batch["has_abraham_V"]
    )
    batch["has_zeta"] = batch["has_zeta_mV"]
    batch["has_time"] = batch["has_meas_time_s"]
    batch["has_flux_measured"] = batch["has_flux_measured_m_s"]
    batch["has_min_proj"] = batch["has_r_min_proj_m"]

    batch["is_pfas"] = torch.tensor(df["is_pfas"].astype(bool).to_numpy(), device=dev, dtype=torch.bool)
    batch["pfas_n_cf2"] = torch.tensor(
        pd.to_numeric(df["pfas_n_cf2"], errors="coerce").fillna(0).to_numpy(dtype=np.float32),
        device=dev,
    )
    batch["pfas_head_id"] = torch.tensor(
        [ _PFAS_HEAD_MAP.get(str(x), 0) for x in df["pfas_headgroup"] ],
        device=dev,
        dtype=torch.long,
    )
    batch["mem_class_id"] = torch.tensor(
        [ _MEM_CLASS_MAP.get(str(x), MEM_TIGHT_NF) for x in df["membrane_class"] ],
        device=dev,
        dtype=torch.long,
    )
    batch["mem_material_id"] = torch.tensor(
        [ _MAT_MAP.get(str(x), 5) for x in df["membrane_material"] ],
        device=dev,
        dtype=torch.long,
    )
    batch["cell_type_id"] = torch.tensor(
        [ _CELL_TYPE_MAP.get(str(x), CELL_UNKNOWN) for x in df["cell_type"] ],
        device=dev,
        dtype=torch.long,
    )
    batch["identity_valid"] = torch.tensor(df["identity_valid"].astype(bool).to_numpy(), device=dev, dtype=torch.bool)
    batch["is_tier_t3"] = torch.tensor((df["input_tier"] == "T3").to_numpy(), device=dev, dtype=torch.bool)
    return batch


@dataclass
class SimulationOutput:
    rejection_frac: Tensor       # [B] in [0, 1]
    rejection_pct: Tensor        # [B] in [0, 100]
    abstain: Tensor              # [B] bool
    route_weights: Tensor        # [B, 6] for (R1, R2, R3, R5, R6, R7)
    dominant_route_idx: Tensor   # [B] long
    ledger: dict[str, Tensor]    # Full intermediate physics trace
    closures: ClosureOutputs     # Exact empirical closure values & ML deltas


class SequentialMembraneEngine(nn.Module):
    """Differentiable sequential physics engine implementing EQUATION_SEQUENCE.md Stages 1-8."""

    def __init__(
        self,
        closures: nn.Module | None = None,
        router: RegimeRouter | None = None,
    ) -> None:
        super().__init__()
        if not heatdraft.NO_ADDITIVE_RESIDUAL:
            raise RuntimeError("Architectural invariant violated: NO_ADDITIVE_RESIDUAL must be True.")
        self.closures = closures if closures is not None else LiteratureClosures()
        self.router = router if router is not None else RegimeRouter()

    def forward(self, batch: dict[str, Tensor]) -> SimulationOutput:
        # ============================================================== STAGE 1: Fluid & Solute (T hub)
        T_K = batch["temperature_k"]
        I_mol_m3 = batch["ionic_strength_mol_m3"]
        mu_T = water_viscosity(T_K)
        rho_T = water_density(T_K, I_mol_m3)
        D_T = bulk_diffusivity_at_T(batch["d_bulk_25_m2_s"], T_K, mu_T)
        r_s = stokes_radius_at_T(D_T, T_K, mu_T)
        r_eff = effective_entry_radius(r_s, batch["r_min_proj_m"], batch["has_min_proj"], batch["asphericity"])
        r_eff, f_mono = pfas_micelle_adjusted_radius(r_eff, batch["pfas_n_cf2"], batch["feed_conc_mol_m3"], batch["is_pfas"])
        A_T = water_permeability_at_T(batch["a_pwp_25_m_pa_s"], T_K)

        # ============================================================== STAGE 2: Speciation (pH, I hub)
        spec = multiprotic_speciation(
            batch["ph"],
            batch["pka1"],
            batch["has_pka1"],
            batch["pka2"],
            batch["has_pka2"],
            batch["reported_charge"],
            I_mol_m3,
        )
        z_bar, z_rms, f_zw, alpha_neut = spec["z_bar"], spec["z_rms"], spec["f_zw"], spec["alpha_neutral"]
        log_d_ph = log_d_at_ph(
            batch["ph"],
            batch["log_kow"],
            batch["log_d_55"],
            batch["has_log_d_55"],
            batch["log_d_74"],
            batch["has_log_d_74"],
            alpha_neut,
        )
        lambda_D = debye_length_m(I_mol_m3, T_K)

        # Enrich state dict for empirical closures (strictly physical descriptors, never targets!)
        state = dict(batch)
        state.update({
            "mu_T": mu_T,
            "rho_T": rho_T,
            "D_T": D_T,
            "r_s": r_s,
            "r_eff": r_eff,
            "A_T": A_T,
            "z_bar": z_bar,
            "z_rms": z_rms,
            "f_zw": f_zw,
            "alpha_neutral": alpha_neut,
            "log_d_ph": log_d_ph,
            "lambda_D": lambda_D,
        })
        cl: ClosureOutputs = self.closures(state)

        # ============================================================== STAGE 3: Membrane & Effective Steric State
        r_p = compacted_pore_radius(cl.r_p_eff_m, batch["pressure_pa"], cl.compaction_modulus_pa)
        # Apply empirical hydration-shell / steric orientation factor (Closure #1B)
        r_eff_steric = torch.clamp(r_eff * cl.r_solute_scale, min=0.8e-10, max=4.0e-9)
        dx_over_eps = hagen_poiseuille_thickness(r_p, mu_T, A_T)
        X_d = effective_membrane_charge(
            batch["ph"],
            batch["iep_prior"],
            batch["zeta_mV"],
            batch["has_zeta"],
            I_mol_m3,
            r_p,
            T_K,
            batch["divalent_cation_mol_m3"],
            charge_scale=cl.charge_scale,
            pk_cooh=cl.pk_cooh,
            k_ca_m3_mol=cl.k_ca_m3_mol,
        )
        eps_p = bowen_pore_dielectric(r_p, eps_star=cl.eps_star)

        # ============================================================== STAGE 4: Hydrodynamics & Flux Loop
        k_mt = mass_transfer_coefficient(D_T, mu_T, rho_T, batch["cell_type_id"], gamma_k=cl.gamma_k)
        J_w, cp_mod = coupled_water_flux(
            A_T,
            batch["pressure_pa"],
            I_mol_m3,
            k_mt,
            T_K,
            batch["flux_measured_m_s"],
            batch["has_flux_measured"],
        )

        # ============================================================== STAGE 5: Condition-Based Router
        lam = r_eff_steric / r_p
        xi = lambda_D / r_p
        route_out = self.router(
            lam=lam,
            xi=xi,
            z_bar=z_bar,
            f_zw=f_zw,
            mem_class_id=batch["mem_class_id"],
            is_pfas=batch["is_pfas"],
            identity_valid=batch["identity_valid"],
            is_tier_t3=batch["is_tier_t3"],
        )
        w = route_out["weights"]  # [B, 6] -> (R1, R2, R3, R5, R6, R7)

        # ============================================================== STAGE 6: Route-Specific Transport
        # --- R1: Dense RO Solution-Diffusion (6A) ---
        K_m = torch.pow(10.0, cl.log10_K_m)
        D_m = D_T * cl.D_m_ratio
        B_sd = (D_m * K_m) / torch.clamp(batch["delta_m_prior_m"], min=1e-8)
        P_r1 = solution_diffusion_intrinsic_passage(J_w, B_sd)

        # Precompute shared log-normal PSD steric quadrature grid ONCE across all pore routes
        psd_grid = precompute_psd_steric_grid(r_eff_steric, r_p, cl.sigma_star)

        # --- R2: Steric Hindered Pore NF (6B: Dechadilok-Deen + PSD + LSER Pore Affinity + Corrected SKK) ---
        P_r2 = psd_hindered_pore_passage(
            r_eff_steric, r_p, cl.sigma_star, cl.phi_pore_affinity, J_w, dx_over_eps, D_T, mode="skk", psd_cache=psd_grid
        )

        # --- R3 & R6: Charged DSPM-DE (6C: Steric + 2-Interface Donnan + Born + Image Force + Affinity + ENP + PSD) ---
        Phi_D = two_interface_donnan_transport_factor(z_bar, X_d, I_mol_m3)
        Phi_B = born_dielectric_partition(z_rms, r_s, eps_p, T_K)
        Phi_im = image_force_partition(z_rms, r_p, lambda_D, I_mol_m3, T_K, alpha_im=cl.alpha_im)
        Phi_elec = Phi_D * Phi_B * Phi_im * cl.phi_pore_affinity
        P_r3 = psd_hindered_pore_passage(
            r_eff_steric, r_p, cl.sigma_star, Phi_elec, J_w, dx_over_eps, D_T, mode="enp", psd_cache=psd_grid
        )

        # --- R5: Zwitterion (6C without net-z Donnan collapse; Born evaluated on z_rms!) ---
        Phi_zw = Phi_B * Phi_im * cl.phi_pore_affinity
        P_r5 = psd_hindered_pore_passage(
            r_eff_steric, r_p, cl.sigma_star, Phi_zw, J_w, dx_over_eps, D_T, mode="enp", psd_cache=psd_grid
        )

        # --- R6: PFAS Surfactant (uses PFAS-tail orientation r_eff + head-group eps* + Ca2+ bridging via Phi_elec) ---
        P_r6 = P_r3

        # --- R7: Sieve-Limited Defect Floor ---
        P_r7 = cl.p_defect

        # Parallel flux conservation: mix PASSAGES (never rejections), plus tiny membrane defect floor
        P_routes = torch.stack([P_r1, P_r2, P_r3, P_r5, P_r6, P_r7], dim=-1)  # [B, 6]
        P_int = torch.clamp(torch.sum(w * P_routes, dim=-1) + (1.0 - w[:, 5]) * 0.25 * cl.p_defect, min=0.0, max=1.0)
        R_int = 1.0 - P_int

        # ============================================================== STAGE 7: Film-Theory CP (R_int -> R_obs)
        R_obs_ss = film_theory_observed_rejection(R_int, J_w, k_mt)

        # ============================================================== STAGE 8: Transient Sorption (R4)
        R_final, tau_bt = transient_sorption_apparent_rejection(
            R_obs_ss,
            batch["meas_time_s"],
            batch["has_time"],
            J_w,
            batch["feed_conc_mol_m3"],
            log_d_ph,
            cl.q_max_mol_kg,
            cl.K_L_m3_mol,
        )

        ledger = {
            "mu_T": mu_T,
            "rho_T": rho_T,
            "D_T": D_T,
            "r_s": r_s,
            "r_eff": r_eff,
            "f_mono": f_mono,
            "A_T": A_T,
            "z_bar": z_bar,
            "z_rms": z_rms,
            "f_zw": f_zw,
            "log_d_ph": log_d_ph,
            "lambda_D": lambda_D,
            "r_p": r_p,
            "dx_over_eps": dx_over_eps,
            "X_d": X_d,
            "eps_p": eps_p,
            "k_mt": k_mt,
            "J_w": J_w,
            "cp_mod": cp_mod,
            "lambda": lam,
            "xi": xi,
            "B_sd": B_sd,
            "Phi_D": Phi_D,
            "Phi_B": Phi_B,
            "Phi_im": Phi_im,
            "P_r1": P_r1,
            "P_r2": P_r2,
            "P_r3": P_r3,
            "P_r5": P_r5,
            "P_r6": P_r6,
            "P_r7": P_r7,
            "R_int": R_int,
            "R_obs_ss": R_obs_ss,
            "tau_bt": tau_bt,
            "R_final": R_final,
        }

        return SimulationOutput(
            rejection_frac=R_final,
            rejection_pct=100.0 * R_final,
            abstain=route_out["abstain"],
            route_weights=w,
            dominant_route_idx=route_out["dominant_idx"],
            ledger=ledger,
            closures=cl,
        )
