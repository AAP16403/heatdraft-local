"""End-to-end Sequential, Condition-Routed Membrane Transport Engine (HeatDraft v2).

Executes Stages 0 -> 8 of EQUATION_SEQUENCE.md in strict physical order:
  Stage 0: Domain, provenance, and physical-bound validation gate (R0 Abstain on OOD/T3/invalid ID)
  Stage 1: Temperature-dependent fluid & solute bulk properties (mu, rho, D(T), r_s, r_eff, A(T))
  Stage 2: Multiprotic Henderson-Hasselbalch speciation (z_bar, z_rms, f_zw, logD(pH), lambda_D)
  Stage 3: Membrane microstructure, pH-dependent charge X_d(pH, Ca2+), confined dielectric eps_p
  Stage 4: Hydrodynamics (Sherwood k_mt with measured u) & coupled water flux J_w <-> CP <-> pi_m
  Stage 5: Condition-based regime router (R0 Abstain, R1-R7 hard-masked soft passage weights)
           and 7-zone physical assignment (Z1_RO_NEUT .. Z7_SIZE_EXCL)
  Stage 6: Route-specific intrinsic transport (R1 Dense SD, R2 Steric SKK+PSD, R3/R6 Charged ENP+PSD,
           R5 Zwitterion Born+ENP, R7 Defect floor; parallel defect conservation P = p_def + (1-p_def)*P_mix)
  Stage 7: Exact film-theory concentration polarization (R_int -> R_obs)
  Stage 8: Transient neutral hydrophobic Langmuir sorption breakthrough (R4, gated on logD > 2 & |z| < 0.30)

Architectural invariant: NO_ADDITIVE_RESIDUAL = True (enforced in __init__ and forward).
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
from heatdraft.data.schema import parse_strict_bool_series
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
    default_salt_reflection,
    mass_transfer_coefficient,
)
from heatdraft.physics.membrane_state import (
    bowen_pore_dielectric,
    compacted_pore_radius,
    default_compaction_modulus_pa,
    effective_membrane_charge,
    hagen_poiseuille_thickness,
)
from heatdraft.physics.speciation import (
    AB_AMPHOTERIC,
    AB_UNKNOWN,
    ACID_BASE_TYPE_MAP,
    debye_length_m,
    log_d_at_ph,
    multiprotic_speciation,
)
from heatdraft.physics.transport import (
    born_dielectric_partition,
    compute_psd_born_grid,
    film_theory_observed_rejection,
    image_force_partition,
    nf_dual_pathway_intrinsic_passage,
    precompute_psd_steric_grid,
    psd_hindered_pore_passage,
    solution_diffusion_intrinsic_passage,
    transient_sorption_apparent_rejection,
    two_interface_donnan_transport_factor,
)
from heatdraft.routing.router import (
    MEM_LOOSE_NF,
    MEM_RO,
    MEM_TIGHT_NF,
    RegimeRouter,
)

ZONE_NAMES: tuple[str, ...] = (
    "Z1_RO_NEUT",
    "Z2_NF_NEUT",
    "Z3_COION",
    "Z4_COUNTERION",
    "Z5_ZWIT",
    "Z6_PFAS",
    "Z7_SIZE_EXCL",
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


def _col_tensor(
    df: pd.DataFrame,
    col: str,
    default: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor]:
    np_dtype = np.float64 if dtype == torch.float64 else np.float32
    arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np_dtype)
    mask = np.isfinite(arr)
    filled = np.where(mask, arr, np_dtype(default))
    return (
        torch.tensor(filled, device=device, dtype=dtype),
        torch.tensor(mask.astype(np_dtype), device=device, dtype=dtype),
    )


def _strict_bool_tensor(series: pd.Series, device: torch.device) -> Tensor:
    """Parse boolean column strictly (NaN/'False'/invalid -> False, NEVER True!; fixes P-047)."""
    parsed, _ = parse_strict_bool_series(series)
    return torch.tensor(parsed.to_numpy(dtype=bool), device=device, dtype=torch.bool)


def dataframe_to_batch(
    df: pd.DataFrame,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, Tensor]:
    """Convert a validated canonical SI DataFrame into a batched PyTorch tensor dict (P-047, P-050, P-055)."""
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
        val, mask = _col_tensor(df, col, default, dev, dtype=dtype)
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

    # Strict boolean parsing prevents NaN / "False" strings from silently turning True (P-047)
    batch["is_pfas"] = _strict_bool_tensor(df["is_pfas"], dev)
    batch["pfas_n_cf2"] = torch.tensor(
        pd.to_numeric(df["pfas_n_cf2"], errors="coerce").fillna(0).to_numpy(dtype=np.float64 if dtype == torch.float64 else np.float32),
        device=dev,
        dtype=dtype,
    )
    batch["pfas_head_id"] = torch.tensor(
        [_PFAS_HEAD_MAP.get(str(x), 0) for x in df["pfas_headgroup"]],
        device=dev,
        dtype=torch.long,
    )

    # Track membrane_class validity explicitly so unknown/NaN triggers Stage 0 abstention (P-050)
    mem_cls_raw = list(df["membrane_class"])
    mem_cls_valid = [isinstance(x, str) and x in _MEM_CLASS_MAP for x in mem_cls_raw]
    batch["mem_class_id"] = torch.tensor(
        [_MEM_CLASS_MAP.get(str(x), MEM_TIGHT_NF) for x in mem_cls_raw],
        device=dev,
        dtype=torch.long,
    )
    batch["has_valid_mem_class"] = torch.tensor(mem_cls_valid, device=dev, dtype=torch.bool)

    batch["mem_material_id"] = torch.tensor(
        [_MAT_MAP.get(str(x), 5) for x in df["membrane_material"]],
        device=dev,
        dtype=torch.long,
    )
    batch["cell_type_id"] = torch.tensor(
        [_CELL_TYPE_MAP.get(str(x), CELL_UNKNOWN) for x in df["cell_type"]],
        device=dev,
        dtype=torch.long,
    )

    # Optional columns: measured crossflow velocity, bare ion radius, inorganic flag, acid/base class
    if "crossflow_u_m_s" in df.columns:
        u_val, u_mask = _col_tensor(df, "crossflow_u_m_s", 0.50, dev, dtype=dtype)
    else:
        u_val = torch.full((len(df),), 0.50, device=dev, dtype=dtype)
        u_mask = torch.zeros((len(df),), device=dev, dtype=dtype)
    batch["crossflow_u_m_s"] = u_val
    batch["has_crossflow_u_m_s"] = u_mask

    if "r_bare_m" in df.columns:
        rb_val, rb_mask = _col_tensor(df, "r_bare_m", 1.5e-10, dev, dtype=dtype)
    else:
        rb_val = torch.full((len(df),), 1.5e-10, device=dev, dtype=dtype)
        rb_mask = torch.zeros((len(df),), device=dev, dtype=dtype)
    batch["r_bare_m"] = rb_val
    batch["has_r_bare_m"] = rb_mask

    if "is_inorganic" in df.columns:
        batch["is_inorganic"] = _strict_bool_tensor(df["is_inorganic"], dev)
    else:
        batch["is_inorganic"] = torch.zeros((len(df),), device=dev, dtype=torch.bool)

    if "acid_base_type" in df.columns:
        ab_ids = [ACID_BASE_TYPE_MAP.get(str(x).strip().lower(), AB_UNKNOWN) for x in df["acid_base_type"]]
    else:
        ab_ids = [AB_UNKNOWN] * len(df)
    batch["acid_base_type_id"] = torch.tensor(ab_ids, device=dev, dtype=torch.long)
    # Amino acids listed with their acid pKa only: use 9.3, typical of an alpha-amine, so that they are not read as plain acids
    lone = (batch["acid_base_type_id"] == AB_AMPHOTERIC) & (batch["has_pka1"] > 0.5) & (batch["has_pka2"] < 0.5) & (batch["pka1"] < 4.5) & (batch["reported_charge"] > -0.9)
    batch["pka2"] = torch.where(lone, torch.full_like(batch["pka2"], 9.3), batch["pka2"])
    batch["has_pka2"] = torch.where(lone, torch.ones_like(batch["has_pka2"]), batch["has_pka2"])

    batch["identity_valid"] = _strict_bool_tensor(df["identity_valid"], dev)
    batch["is_tier_t3"] = torch.tensor((df["input_tier"] == "T3").to_numpy(), device=dev, dtype=torch.bool)
    return batch


@dataclass
class SimulationOutput:
    rejection_frac: Tensor       # [B] in [0, 1] (or [-1, 1] when allow_negative_rejection=True)
    rejection_pct: Tensor        # [B] in [0, 100]
    abstain: Tensor              # [B] bool
    route_weights: Tensor        # [B, 6] for (R1, R2, R3, R5, R6, R7)
    dominant_route_idx: Tensor   # [B] long
    ledger: dict[str, Tensor]    # Full intermediate physics trace
    closures: ClosureOutputs     # Exact empirical closure values & ML deltas


class SequentialMembraneEngine(nn.Module):
    """Differentiable sequential physics engine implementing EQUATION_SEQUENCE.md Stages 0-8."""

    def __init__(
        self,
        closures: nn.Module | None = None,
        router: RegimeRouter | None = None,
        *,
        allow_negative_rejection: bool = False,
    ) -> None:
        super().__init__()
        if not heatdraft.NO_ADDITIVE_RESIDUAL:
            raise RuntimeError("Architectural invariant violated: NO_ADDITIVE_RESIDUAL must be True.")
        self.closures = closures if closures is not None else LiteratureClosures()
        self.router = router if router is not None else RegimeRouter()
        self.allow_negative_rejection = bool(allow_negative_rejection)

    def forward(self, batch: dict[str, Tensor]) -> SimulationOutput:
        # Enforce architectural invariant on every forward pass (fixes P-056)
        if not heatdraft.NO_ADDITIVE_RESIDUAL:
            raise RuntimeError("Architectural invariant violated: NO_ADDITIVE_RESIDUAL must be True.")

        # ============================================================== STAGE 0: Physical Domain Bounds (fixes P-041)
        T_K = batch["temperature_k"]
        I_mol_m3 = batch["ionic_strength_mol_m3"]
        ph = batch["ph"]
        p_pa = batch["pressure_pa"]
        mw = batch["mw_g_mol"]

        has_ph = batch.get("has_ph", torch.ones_like(ph)) > 0.5
        has_p = batch.get("has_pressure_pa", torch.ones_like(p_pa)) > 0.5
        has_flux = batch["has_flux_measured"] > 0.5
        has_mem_cls = batch.get("has_valid_mem_class", torch.ones(ph.shape, device=ph.device, dtype=torch.bool)).bool()

        ph_ood = (~has_ph) | (ph < 0.0) | (ph > 14.0)
        t_ood = (T_K < 273.15) | (T_K > 353.15)
        mw_ood = (mw < 5.0) | (mw > 2000.0)
        i_ood = (I_mol_m3 < 0.0) | (I_mol_m3 > 6000.0)
        drive_ood = torch.where(
            has_flux,
            (batch["flux_measured_m_s"] <= 0.0) | (batch["flux_measured_m_s"] > 5.0e-3),
            (~has_p) | (p_pa <= 0.0) | (p_pa > 1.5e7),
        )
        domain_ood = ph_ood | t_ood | mw_ood | i_ood | drive_ood | (~has_mem_cls)

        # Safe clamped inputs for downstream equations so abstained rows remain NaN-free for autograd
        T_safe = torch.clamp(T_K, min=273.15, max=353.15)
        I_safe = torch.clamp(I_mol_m3, min=0.0, max=6000.0)
        ph_safe = torch.clamp(ph, min=0.0, max=14.0)
        p_safe = torch.clamp(p_pa, min=1.0e3, max=1.5e7)

        # ============================================================== STAGE 1: Fluid & Solute (T hub)
        mu_T = water_viscosity(T_safe)
        rho_T = water_density(T_safe, I_safe, divalent_cation_mol_m3=batch["divalent_cation_mol_m3"])
        D_T = bulk_diffusivity_at_T(batch["d_bulk_25_m2_s"], T_safe, mu_T)
        r_s_from_d = stokes_radius_at_T(D_T, T_safe, mu_T)
        # Honor supplied r_stokes_25_m when D_25 is absent (fixes P-051)
        has_d25 = batch.get("has_d_bulk_25_m2_s", torch.ones_like(D_T)) > 0.5
        has_rs25 = batch.get("has_r_stokes_25_m", torch.zeros_like(D_T)) > 0.5
        r_s = torch.where((~has_d25) & has_rs25, batch["r_stokes_25_m"], r_s_from_d)
        r_eff = effective_entry_radius(r_s, batch["r_min_proj_m"], batch["has_min_proj"], batch["asphericity"])
        r_eff, f_mono = pfas_micelle_adjusted_radius(r_eff, batch["pfas_n_cf2"], batch["feed_conc_mol_m3"], batch["is_pfas"])
        A_T = water_permeability_at_T(batch["a_pwp_25_m_pa_s"], T_safe, mem_material_id=batch["mem_material_id"])

        # ============================================================== STAGE 2: Speciation (pH, I hub)
        spec = multiprotic_speciation(
            ph_safe,
            batch["pka1"],
            batch["has_pka1"],
            batch["pka2"],
            batch["has_pka2"],
            batch["reported_charge"],
            I_safe,
            acid_base_type_id=batch.get("acid_base_type_id"),
            T_K=T_safe,
        )
        z_bar, z_rms, f_zw, alpha_neut = spec["z_bar"], spec["z_rms"], spec["f_zw"], spec["alpha_neutral"]
        log_d_ph = log_d_at_ph(
            ph_safe,
            batch["log_kow"],
            batch["log_d_55"],
            batch["has_log_d_55"],
            batch["log_d_74"],
            batch["has_log_d_74"],
            alpha_neut,
            alpha_neutral_55=spec["alpha_neutral_55"],
            alpha_neutral_74=spec["alpha_neutral_74"],
        )
        lambda_D = debye_length_m(I_safe, T_safe)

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
        e_comp_eff = default_compaction_modulus_pa(batch["mem_class_id"], dtype=T_safe.dtype) * (
            cl.compaction_modulus_pa / 2.0e7
        )
        r_p = compacted_pore_radius(cl.r_p_eff_m, p_safe, e_comp_eff)
        r_eff_steric = torch.clamp(r_eff * cl.r_solute_scale, min=0.8e-10, max=4.0e-9)
        # Evaluate dx/eps on uncompacted r_p0 consistent with low-pressure A(T) (fixes P-021!)
        dx_over_eps = hagen_poiseuille_thickness(cl.r_p_eff_m, mu_T, A_T)
        X_d = effective_membrane_charge(
            ph_safe,
            batch["iep_prior"],
            batch["zeta_mV"],
            batch["has_zeta"],
            I_safe,
            r_p,
            T_safe,
            batch["divalent_cation_mol_m3"],
            charge_scale=cl.charge_scale,
            pk_cooh=cl.pk_cooh,
            k_ca_m3_mol=cl.k_ca_m3_mol,
        )
        eps_p = bowen_pore_dielectric(r_p, eps_star=cl.eps_star, T_K=T_safe)

        # ============================================================== STAGE 4: Hydrodynamics & Flux Loop
        k_mt = mass_transfer_coefficient(
            D_T,
            mu_T,
            rho_T,
            batch["cell_type_id"],
            gamma_k=cl.gamma_k,
            crossflow_u_m_s=batch.get("crossflow_u_m_s"),
            has_crossflow_u=batch.get("has_crossflow_u_m_s"),
        )
        sigma_salt = default_salt_reflection(batch["mem_class_id"], dtype=T_safe.dtype)
        J_w, cp_mod = coupled_water_flux(
            A_T,
            p_safe,
            I_safe,
            k_mt,
            T_safe,
            batch["flux_measured_m_s"],
            batch["has_flux_measured"],
            sigma_salt=sigma_salt,
            divalent_cation_mol_m3=batch["divalent_cation_mol_m3"],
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
            domain_ood=domain_ood,
        )
        w = route_out["weights"]  # [B, 6] -> (R1, R2, R3, R5, R6, R7)

        # ============================================================== STAGE 6: Route-Specific Transport
        # --- R1 / Z1: Dense RO Solution-Diffusion (6A) ---
        K_m = torch.pow(10.0, cl.log10_K_m)
        D_m = D_T * cl.D_m_ratio
        B_sd = (D_m * K_m) / torch.clamp(batch["delta_m_prior_m"], min=1e-8)
        P_r1 = solution_diffusion_intrinsic_passage(J_w, B_sd)

        allow_neg = self.allow_negative_rejection
        if cl.zone_eps_star is None:
            # --- Single-closure physics path (M2/M3/M4) ---
            psd_grid = precompute_psd_steric_grid(r_eff_steric, r_p, cl.sigma_star)

            P_r2 = psd_hindered_pore_passage(
                r_eff_steric, r_p, cl.sigma_star, cl.phi_pore_affinity, J_w, dx_over_eps, D_T,
                mode="skk", psd_cache=psd_grid,
            )

            Phi_D = two_interface_donnan_transport_factor(z_bar, X_d, I_safe)
            Phi_B = born_dielectric_partition(z_rms, r_s, eps_p, T_safe)
            Phi_B_grid = compute_psd_born_grid(z_rms, r_s, psd_grid["r_grid"], cl.eps_star, T_safe)
            Phi_im = image_force_partition(z_rms, r_p, lambda_D, I_safe, T_safe, alpha_im=cl.alpha_im)
            Phi_elec_grid = (Phi_D * Phi_im * cl.phi_pore_affinity).unsqueeze(-1) * Phi_B_grid
            P_r3 = psd_hindered_pore_passage(
                r_eff_steric, r_p, cl.sigma_star, Phi_elec_grid, J_w, dx_over_eps, D_T,
                mode="enp", psd_cache=psd_grid, allow_negative_rejection=allow_neg,
            )

            Phi_zw_grid = (Phi_im * cl.phi_pore_affinity).unsqueeze(-1) * Phi_B_grid
            P_r5 = psd_hindered_pore_passage(
                r_eff_steric, r_p, cl.sigma_star, Phi_zw_grid, J_w, dx_over_eps, D_T,
                mode="enp", psd_cache=psd_grid,
            )
            P_r6 = P_r3

            Phi_D_eff = Phi_D
            Phi_B_eff = Phi_B
        else:
            # --- Zone-Specialized Physics (Z1-Z7): 100% vectorized, ZERO .item() CPU syncs (fixes P-048!) ---
            z_eps = cl.zone_eps_star
            z_rsol = cl.zone_r_solute_scale or {}
            z_aff = cl.zone_phi_aff or {}
            z_chg = cl.zone_charge_scale or {}
            Phi_im = image_force_partition(z_rms, r_p, lambda_D, I_safe, T_safe, alpha_im=cl.alpha_im)

            # Z2 (R2): NF Neutral Dual-Pathway
            r_z2 = torch.clamp(r_eff * z_rsol.get("Z2_NF", cl.r_solute_scale), min=0.8e-10, max=4.0e-9)
            P_r2_pore = psd_hindered_pore_passage(
                r_z2, r_p, cl.sigma_star, z_aff.get("Z2_NF", cl.phi_pore_affinity), J_w, dx_over_eps, D_T, mode="skk"
            )
            if cl.nf_matrix_leak_frac is not None and cl.nf_matrix_B_m_s is not None:
                P_r2 = nf_dual_pathway_intrinsic_passage(P_r2_pore, J_w, cl.nf_matrix_B_m_s, cl.nf_matrix_leak_frac)
            else:
                P_r2 = P_r2_pore

            # Z3 (R3 Co-ion) vs Z4 (R3 Counter-ion) — computed independently via effective_membrane_charge
            # so Z3_CO NEVER leaks into Z4_CI and [1, 300] mol/m^3 bounds hold strictly! (fixes P-147!)
            s_co = torch.sigmoid((z_bar * X_d) / 2.0)
            X_d_co = effective_membrane_charge(
                ph_safe, batch["iep_prior"], batch["zeta_mV"], batch["has_zeta"],
                I_safe, r_p, T_safe, batch["divalent_cation_mol_m3"],
                charge_scale=z_chg.get("Z3_CO", cl.charge_scale), pk_cooh=cl.pk_cooh, k_ca_m3_mol=cl.k_ca_m3_mol,
            )
            X_d_ci = effective_membrane_charge(
                ph_safe, batch["iep_prior"], batch["zeta_mV"], batch["has_zeta"],
                I_safe, r_p, T_safe, batch["divalent_cation_mol_m3"],
                charge_scale=z_chg.get("Z4_CI", cl.charge_scale), pk_cooh=cl.pk_cooh, k_ca_m3_mol=cl.k_ca_m3_mol,
            )

            eps_p_co = bowen_pore_dielectric(r_p, eps_star=z_eps.get("Z3_CO", cl.eps_star), T_K=T_safe)
            Phi_D_co = two_interface_donnan_transport_factor(z_bar, X_d_co, I_safe, counter_ion_beta=0.6)
            Phi_B_co = born_dielectric_partition(z_rms, r_s, eps_p_co, T_safe)

            eps_p_ci = bowen_pore_dielectric(r_p, eps_star=z_eps.get("Z4_CI", cl.eps_star), T_K=T_safe)
            beta_ci = cl.counter_ion_beta if cl.counter_ion_beta is not None else 0.6
            Phi_D_ci = two_interface_donnan_transport_factor(z_bar, X_d_ci, I_safe, counter_ion_beta=beta_ci)
            Phi_B_ci = born_dielectric_partition(z_rms, r_s, eps_p_ci, T_safe)

            Phi_D_r3 = s_co * Phi_D_co + (1.0 - s_co) * Phi_D_ci
            Phi_B_r3 = s_co * Phi_B_co + (1.0 - s_co) * Phi_B_ci

            r_r3 = torch.clamp(
                r_eff * (s_co * z_rsol.get("Z3_CO", cl.r_solute_scale) + (1.0 - s_co) * z_rsol.get("Z4_CI", cl.r_solute_scale)),
                min=0.8e-10,
                max=4.0e-9,
            )
            Phi_r3 = (
                s_co * (Phi_D_co * Phi_B_co * z_aff.get("Z3_CO", cl.phi_pore_affinity))
                + (1.0 - s_co) * (Phi_D_ci * Phi_B_ci * z_aff.get("Z4_CI", cl.phi_pore_affinity))
            ) * Phi_im
            P_r3 = psd_hindered_pore_passage(
                r_r3, r_p, cl.sigma_star, Phi_r3, J_w, dx_over_eps, D_T,
                mode="enp", allow_negative_rejection=allow_neg,
            )

            # Z5 (R5): Zwitterion
            eps_p_zw = bowen_pore_dielectric(r_p, eps_star=z_eps.get("Z5_ZW", cl.eps_star), T_K=T_safe)
            Phi_B_zw = born_dielectric_partition(z_rms, r_s, eps_p_zw, T_safe)
            r_z5 = torch.clamp(r_eff * z_rsol.get("Z5_ZW", cl.r_solute_scale), min=0.8e-10, max=4.0e-9)
            P_r5 = psd_hindered_pore_passage(
                r_z5, r_p, cl.sigma_star, Phi_B_zw * Phi_im * z_aff.get("Z5_ZW", cl.phi_pore_affinity),
                J_w, dx_over_eps, D_T, mode="enp",
            )

            # Z6 (R6): PFAS Amphiphiles
            k_ca_pfas = cl.pfas_k_ca_m3_mol if cl.pfas_k_ca_m3_mol is not None else cl.k_ca_m3_mol
            X_d_pfas = effective_membrane_charge(
                ph_safe, batch["iep_prior"], batch["zeta_mV"], batch["has_zeta"],
                I_safe, r_p, T_safe, batch["divalent_cation_mol_m3"],
                charge_scale=z_chg.get("Z6_PFAS", cl.charge_scale), pk_cooh=cl.pk_cooh, k_ca_m3_mol=k_ca_pfas,
            )
            eps_p_pfas = bowen_pore_dielectric(r_p, eps_star=z_eps.get("Z6_PFAS", cl.eps_star), T_K=T_safe)
            Phi_D_pfas = two_interface_donnan_transport_factor(z_bar, X_d_pfas, I_safe, counter_ion_beta=0.5)
            Phi_B_pfas = born_dielectric_partition(z_rms, r_s, eps_p_pfas, T_safe)
            r_z6 = torch.clamp(r_eff * z_rsol.get("Z6_PFAS", cl.r_solute_scale), min=0.8e-10, max=4.0e-9)
            P_r6 = psd_hindered_pore_passage(
                r_z6, r_p, cl.sigma_star, Phi_D_pfas * Phi_B_pfas * Phi_im * z_aff.get("Z6_PFAS", cl.phi_pore_affinity),
                J_w, dx_over_eps, D_T, mode="enp",
            )

            # Route-weighted effective electrostatic factors for consistent ledger auditing (fixes P-053!)
            ones_b = torch.ones_like(P_r1)
            Phi_D_eff = (w[:, 0] + w[:, 1] + w[:, 3] + w[:, 5]) * ones_b + w[:, 2] * Phi_D_r3 + w[:, 4] * Phi_D_pfas
            Phi_B_eff = (w[:, 0] + w[:, 1] + w[:, 5]) * ones_b + w[:, 2] * Phi_B_r3 + w[:, 3] * Phi_B_zw + w[:, 4] * Phi_B_pfas

        # --- R7 / Z7: Sieve-Limited Defect Floor ---
        P_r7 = cl.p_defect

        # Compute physical 7-zone assignment ID (0:Z1, 1:Z2, 2:Z3_CO, 3:Z4_CI, 4:Z5_ZW, 5:Z6_PFAS, 6:Z7_EXCL)
        # At exact IEP (|X_d| <= 1e-6), charged solute is steric/Born-governed (Z2), NOT falsely Z3_COION! (fixes P-052)
        dom = route_out["dominant_idx"]
        zone_id = torch.zeros_like(dom)
        zone_id = torch.where(dom == 0, torch.zeros_like(dom), zone_id)
        zone_id = torch.where(dom == 1, torch.ones_like(dom), zone_id)
        zx = z_bar * X_d
        r3_zone = torch.where(
            zx > 1.0e-6,
            torch.full_like(dom, 2),
            torch.where(zx < -1.0e-6, torch.full_like(dom, 3), torch.ones_like(dom)),
        )
        zone_id = torch.where(dom == 2, r3_zone, zone_id)
        zone_id = torch.where(dom == 3, torch.full_like(dom, 4), zone_id)
        zone_id = torch.where(dom == 4, torch.full_like(dom, 5), zone_id)
        zone_id = torch.where(dom == 5, torch.full_like(dom, 6), zone_id)

        # Parallel flux conservation: exact defect floor P_int = p_def + (1 - p_def) * P_mix (fixes P-044!)
        P_routes = torch.stack([P_r1, P_r2, P_r3, P_r5, P_r6, P_r7], dim=-1)  # [B, 6]
        P_mix = torch.sum(w * P_routes, dim=-1)
        upper_p = 2.0 if allow_neg else 1.0
        P_int = torch.clamp(cl.p_defect + (1.0 - cl.p_defect) * P_mix, min=0.0, max=upper_p)
        R_int = 1.0 - P_int

        # ============================================================== STAGE 7: Film-Theory CP (R_int -> R_obs)
        R_obs_ss = film_theory_observed_rejection(
            R_int, J_w, k_mt, allow_negative_rejection=allow_neg
        )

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
            z_bar=z_bar,
            allow_negative_rejection=allow_neg,
        )

        ledger = {
            "domain_ood": domain_ood,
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
            "Phi_D": Phi_D_eff,
            "Phi_B": Phi_B_eff,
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
            "zone_id": zone_id,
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
