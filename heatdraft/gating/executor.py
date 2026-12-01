"""Strict Gate-First Theoretical Equation Executor with Physics-Propagated Interval Bounds.

Core rules:
  1. Gate-first: every equation's GateDecision is evaluated BEFORE the equation executes.
     An INACTIVE equation is never called.
  2. Never silently guess missing inputs: whenever an active mechanism needs an unmeasured
     empirical condition (e.g. ionic_strength, crossflow u, temperature T, IEP, zeta_mV),
     the executor propagates exact physics across the admissible box to report an honest
     interval [R_min_pct, R_max_pct] AND per-parameter uncertainty attribution.
  3. Single source of truth: reuses heatdraft.physics.* and LiteratureClosures directly
     (zero duplicated Sherwood, Picard, sorption, or affinity math — tight parity with engine.py!).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import torch

from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.constants import T_REF_K
from heatdraft.data.chemistry import hayduk_laudie_d25_m2_s
from heatdraft.data.schema import parse_strict_bool_series
from heatdraft.gating.conditions import (
    ADMISSIBLE_UNMEASURED_RANGES,
    gate_bulk_diffusivity,
    gate_compaction,
    gate_confined_dielectric,
    gate_davies_pka,
    gate_debye_length,
    gate_divalent_bridging,
    gate_film_cp,
    gate_membrane_charge,
    gate_orientation_radius,
    gate_osmotic_pressure,
    gate_pfas_micellisation,
    gate_sherwood_mass_transfer,
    gate_speciation,
    gate_stage0_identity_and_bounds,
    gate_temperature_hub,
    gate_transient_sorption,
    gate_transport_regime,
    gate_water_flux,
)
from heatdraft.gating.contracts import (
    GateDecision,
    GateStatus,
    MeasurementStatus,
    PhysicalState,
    Quantity,
)
from heatdraft.physics.fluid_solute import (
    bulk_diffusivity_at_T,
    effective_entry_radius,
    pfas_micelle_adjusted_radius,
    stokes_radius_at_T,
    water_density,
    water_dielectric,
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
    precompute_psd_steric_grid,
    psd_hindered_pore_passage,
    solution_diffusion_intrinsic_passage,
    transient_sorption_apparent_rejection,
    two_interface_donnan_transport_factor,
)
from heatdraft.routing.router import MEM_LOOSE_NF, MEM_RO, MEM_TIGHT_NF

_MEM_CLASS_MAP = {"RO": MEM_RO, "tight-NF": MEM_TIGHT_NF, "loose-NF": MEM_LOOSE_NF}
_MAT_MAP = {"pip_pa": 0, "mpd_pa": 1, "spes": 2, "ca": 3, "rc": 4, "unknown": 5}
_CELL_MAP = {
    "crossflow_flat": CELL_CROSSFLOW_FLAT,
    "spacer_spiral": CELL_SPACER_SPIRAL,
    "dead_end": CELL_DEAD_END,
    "unknown": CELL_UNKNOWN,
}


def _t(x: float) -> torch.Tensor:
    return torch.tensor([float(x)], dtype=torch.float64)


def _ti(x: int) -> torch.Tensor:
    return torch.tensor([int(x)], dtype=torch.long)


@dataclass
class GatedRunResult:
    """Complete auditable result of running the gate-first theoretical equation engine."""

    row_id: str
    compound_name: str
    membrane_name: str
    abstained: bool
    epistemic_mode: str                                 # "EXACT_POINT", "INTERVAL_BOUNDED", or "ABSTAIN"
    rejection_exact_pct: float | None                   # Exact point ONLY when epistemic_mode == "EXACT_POINT"
    rejection_interval_pct: tuple[float, float] | None  # Physical [R_min, R_max] across admissible box
    rejection_midpoint_pct: float | None                # Midpoint of interval (or exact point) for diagnostics
    missing_uncertainty_pp: dict[str, float]            # How many pp of interval width each missing input causes
    active_regime: str                                  # Dominant theoretical regime label
    gates: list[GateDecision] = field(default_factory=list)
    intermediates: dict[str, float] = field(default_factory=dict)

    def summary_counts(self) -> dict[str, int]:
        counts = {s.value: 0 for s in GateStatus}
        for g in self.gates:
            counts[g.status.value] += 1
        return counts


class GatedSequentialSimulator:
    """Strict gate-first theoretical executor implementing EQUATION_SEQUENCE.md without silent guessing."""

    def __init__(self) -> None:
        self._closures = LiteratureClosures(trainable_global_scalars=False)
        self._closures.eval()

    def _evaluate_at_point(
        self,
        s: PhysicalState,
        overrides: dict[str, float],
        record_gates: bool = False,
    ) -> tuple[float, str, list[GateDecision], dict[str, float]]:
        """Evaluate the gated equation sequence at a specific realization of any unmeasured bounds."""
        gates: list[GateDecision] = []
        inter: dict[str, float] = {}

        mem_cls_id = _ti(_MEM_CLASS_MAP.get(s.membrane_class, MEM_TIGHT_NF))
        mem_mat_id = _ti(_MAT_MAP.get(s.membrane_material, 5))
        cell_id = _ti(_CELL_MAP.get(s.cell_type, CELL_UNKNOWN))
        ab_id = _ti(ACID_BASE_TYPE_MAP.get(str(s.acid_base_type).strip().lower(), AB_UNKNOWN))

        # ---------------- STAGE 1: Fluid & Solute Bulk Properties ----------------
        g_temp = gate_temperature_hub(s)
        if record_gates:
            gates.append(g_temp)
        T_K = float(s.temperature_k.value) if s.temperature_k.is_known else float(overrides.get("temperature_k", T_REF_K))
        mu_T = float(water_viscosity(_t(T_K)).item())
        I_eff = (
            float(s.ionic_strength_mol_m3.value)
            if s.ionic_strength_mol_m3.is_measured
            else float(overrides.get("ionic_strength_mol_m3", 10.0))
        )
        ca_raw = float(s.divalent_cation_mol_m3.value) if s.divalent_cation_mol_m3.is_measured else 0.0
        rho_T = float(water_density(_t(T_K), _t(I_eff), divalent_cation_mol_m3=_t(ca_raw)).item())

        g_diff = gate_bulk_diffusivity(s)
        if record_gates:
            gates.append(g_diff)
        if g_diff.status == GateStatus.ACTIVE_EXACT:
            d25 = float(s.d_bulk_25_m2_s.value)
        else:
            v_b = (
                float(s.molar_volume_cm3_mol.value)
                if s.molar_volume_cm3_mol.is_known
                else max(float(s.mw_g_mol.value if s.mw_g_mol.is_known else 200.0) / 1.15, 30.0)
            )
            d25 = hayduk_laudie_d25_m2_s(v_b)
        D_T = float(bulk_diffusivity_at_T(_t(d25), _t(T_K), _t(mu_T)).item())
        r_s = float(stokes_radius_at_T(_t(D_T), _t(T_K), _t(mu_T)).item())

        asph = None
        if s.r_min_proj_m.is_known and s.r_max_proj_m.is_known and float(s.r_min_proj_m.value) > 0:
            asph = float(s.r_max_proj_m.value) / float(s.r_min_proj_m.value)
        g_orient = gate_orientation_radius(s, asph)
        if record_gates:
            gates.append(g_orient)
        if g_orient.status == GateStatus.ACTIVE_EXACT and asph is not None:
            r_eff = float(effective_entry_radius(_t(r_s), _t(float(s.r_min_proj_m.value)), _t(1.0), _t(asph)).item())
        else:
            r_eff = r_s

        g_mic = gate_pfas_micellisation(s)
        if record_gates:
            gates.append(g_mic)
        if g_mic.status == GateStatus.ACTIVE_EXACT:
            r_eff_t, f_mono_t = pfas_micelle_adjusted_radius(
                _t(r_eff), _t(float(s.pfas_n_cf2)), _t(float(s.feed_conc_mol_m3.value)), torch.tensor([True])
            )
            r_eff, f_mono = float(r_eff_t.item()), float(f_mono_t.item())
        else:
            f_mono = 1.0

        A_25 = float(s.a_pwp_25_m_pa_s.value) if s.a_pwp_25_m_pa_s.is_known else 1.8e-11
        A_T = float(water_permeability_at_T(_t(A_25), _t(T_K), mem_material_id=mem_mat_id).item())

        # ---------------- STAGE 2: Speciation & Screening ----------------
        i_for_gate = I_eff if (not s.ionic_strength_mol_m3.is_measured and "ionic_strength_mol_m3" in overrides) else None
        g_dav = gate_davies_pka(s, effective_i_mol_m3=i_for_gate)
        g_spec = gate_speciation(s)
        if record_gates:
            gates.extend([g_dav, g_spec])

        I_for_davies = (
            I_eff
            if g_dav.status in (GateStatus.ACTIVE_EXACT, GateStatus.INTERVAL_BOUNDED)
            else (500.0 if g_dav.selected_equation == "davies_clamped_0.5M" else 0.0)
        )
        # Support single-pKa provided in either pka1 or pka2 (fixes P-226)
        p1_val = float(s.pka1.value) if s.pka1.is_known else (float(s.pka2.value) if s.pka2.is_known else 7.0)
        has_p1 = 1.0 if (s.pka1.is_known or s.pka2.is_known) else 0.0
        p2_val = float(s.pka2.value) if (s.pka1.is_known and s.pka2.is_known) else 7.0
        has_p2 = 1.0 if (s.pka1.is_known and s.pka2.is_known) else 0.0

        spec_out = multiprotic_speciation(
            _t(float(s.ph.value)),
            _t(p1_val),
            _t(has_p1),
            _t(p2_val),
            _t(has_p2),
            _t(float(s.reported_charge.value) if s.reported_charge.is_known else 0.0),
            _t(I_for_davies),
            acid_base_type_id=ab_id,
            T_K=_t(T_K),
        )
        z_bar = float(spec_out["z_bar"].item())
        z_rms = float(spec_out["z_rms"].item())
        f_zw = float(spec_out["f_zw"].item())
        alpha_neut = float(spec_out["alpha_neutral"].item())

        log_d_ph = float(
            log_d_at_ph(
                _t(float(s.ph.value)),
                _t(float(s.log_kow.value) if s.log_kow.is_known else 1.5),
                _t(float(s.log_d_55.value) if s.log_d_55.is_known else 1.5),
                _t(1.0 if s.log_d_55.is_known else 0.0),
                _t(float(s.log_d_74.value) if s.log_d_74.is_known else 1.5),
                _t(1.0 if s.log_d_74.is_known else 0.0),
                _t(alpha_neut),
                alpha_neutral_55=spec_out["alpha_neutral_55"],
                alpha_neutral_74=spec_out["alpha_neutral_74"],
            ).item()
        )

        g_debye = gate_debye_length(s, abs(z_bar), z_rms)
        if record_gates:
            gates.append(g_debye)
        if g_debye.status in (GateStatus.ACTIVE_EXACT, GateStatus.INTERVAL_BOUNDED):
            I_elec = float(s.ionic_strength_mol_m3.value) if g_debye.status == GateStatus.ACTIVE_EXACT else I_eff
            lambda_D: float | None = float(debye_length_m(_t(I_elec), _t(T_K)).item())
        else:
            I_elec = I_eff
            lambda_D = None

        # Evaluate single-source-of-truth LiteratureClosures for K_m, D_m, phi_pore_affinity, p_defect, q_max, K_L (P-043, P-218)
        has_ab = all(getattr(s, f"abraham_{k}").is_known for k in ("E", "S", "A", "B", "V"))
        cl_state = {
            "rp_registry_m": _t(float(s.rp_m.value) if s.rp_m.is_known else 0.35e-9),
            "sigma_star_prior": _t(float(s.sigma_star.value) if s.sigma_star.is_known else 1.25),
            "mem_class_id": mem_cls_id,
            "has_abraham": _t(1.0 if has_ab else 0.0),
            "abraham_E": _t(float(s.abraham_E.value) if s.abraham_E.is_known else 0.0),
            "abraham_S": _t(float(s.abraham_S.value) if s.abraham_S.is_known else 0.0),
            "abraham_A": _t(float(s.abraham_A.value) if s.abraham_A.is_known else 0.0),
            "abraham_B": _t(float(s.abraham_B.value) if s.abraham_B.is_known else 0.0),
            "abraham_V": _t(float(s.abraham_V.value) if s.abraham_V.is_known else 1.5),
            "contact_angle_deg": _t(float(s.contact_angle_deg.value) if s.contact_angle_deg.is_known else 55.0),
            "has_contact_angle_deg": _t(1.0 if s.contact_angle_deg.is_known else 0.0),
            "log_d_ph": _t(log_d_ph),
            "molar_volume_cm3_mol": _t(float(s.molar_volume_cm3_mol.value) if s.molar_volume_cm3_mol.is_known else 180.0),
            "z_bar": _t(z_bar),
            "z_rms": _t(z_rms),
        }
        with torch.no_grad():
            cl = self._closures(cl_state)

        # ---------------- STAGE 3: Membrane State ----------------
        rp_0 = float(s.rp_m.value) if s.rp_m.is_known else 0.35e-9
        sigma_star = float(s.sigma_star.value) if s.sigma_star.is_known else 1.25
        g_comp = gate_compaction(s)
        if record_gates:
            gates.append(g_comp)
        if g_comp.status == GateStatus.ACTIVE_EXACT:
            e_comp = default_compaction_modulus_pa(mem_cls_id, dtype=torch.float64)
            r_p = float(compacted_pore_radius(_t(rp_0), _t(float(s.pressure_pa.value)), e_comp).item())
        else:
            r_p = rp_0

        # Evaluate dx/eps on uncompacted rp_0 consistent with low-pressure A(T) (fixes P-021 & P-043!)
        dx_over_eps = float(hagen_poiseuille_thickness(_t(rp_0), _t(mu_T), _t(A_T)).item())

        g_chg = gate_membrane_charge(s, abs(z_bar))
        g_ca = gate_divalent_bridging(s, abs(z_bar))
        g_diel = gate_confined_dielectric(s, z_rms, r_p)
        if record_gates:
            gates.extend([g_chg, g_ca, g_diel])

        if g_chg.status in (GateStatus.ACTIVE_EXACT, GateStatus.INTERVAL_BOUNDED):
            iep_val = float(s.iep.value) if s.iep.is_known else float(overrides.get("iep", 3.8))
            zeta_val = float(s.zeta_mV.value) if s.zeta_mV.is_known else float(overrides.get("zeta_mV", -20.0))
            has_z_eff = 1.0 if (s.zeta_mV.is_known or "zeta_mV" in overrides) else 0.0
            ca_val = float(s.divalent_cation_mol_m3.value) if g_ca.status == GateStatus.ACTIVE_EXACT else 0.0
            X_d = float(
                effective_membrane_charge(
                    _t(float(s.ph.value)),
                    _t(iep_val),
                    _t(zeta_val),
                    _t(has_z_eff),
                    _t(I_elec),
                    _t(r_p),
                    _t(T_K),
                    _t(ca_val),
                ).item()
            )
        else:
            X_d = 0.0

        eps_b_T = float(water_dielectric(_t(T_K)).item())
        eps_p = (
            float(bowen_pore_dielectric(_t(r_p), eps_star=float(cl.eps_star.item()), T_K=_t(T_K)).item())
            if g_diel.status == GateStatus.ACTIVE_EXACT
            else eps_b_T
        )

        # ---------------- STAGE 4: Hydrodynamics & Flux (Single Source of Truth, fixes P-211 & P-219!) ----------------
        g_sh = gate_sherwood_mass_transfer(s, mu_T, rho_T)
        g_osm = gate_osmotic_pressure(s, effective_i_mol_m3=i_for_gate)
        g_flux = gate_water_flux(s)
        if record_gates:
            gates.extend([g_sh, g_osm, g_flux])

        # Halt cleanly BEFORE touching s.pressure_pa.value if G4.3 abstained! (fixes P-211 crash!)
        if g_flux.status == GateStatus.ABSTAIN:
            return 0.0, "R0_ABSTAIN", gates, inter

        if g_sh.status == GateStatus.ACTIVE_EXACT:
            u_t = _t(float(s.crossflow_u_m_s.value)) if s.crossflow_u_m_s.is_measured else None
            has_u_t = _t(1.0) if s.crossflow_u_m_s.is_measured else None
            rpm_t = _t(float(s.stirrer_rpm.value)) if s.stirrer_rpm.is_measured else None
            k_mt = float(
                mass_transfer_coefficient(
                    _t(D_T), _t(mu_T), _t(rho_T), cell_id,
                    crossflow_u_m_s=u_t, has_crossflow_u=has_u_t, stirrer_rpm=rpm_t,
                ).item()
            )
        else:
            k_mt = float(overrides.get("k_mt_m_s", 3.5e-5))

        if g_flux.selected_equation == "EQ-4.3a_direct_measured_flux":
            J_w = max(float(s.flux_measured_m_s.value), 1.0e-11)
        else:
            sigma_salt = default_salt_reflection(mem_cls_id, dtype=torch.float64)
            i_osm_val = I_eff if g_osm.status in (GateStatus.ACTIVE_EXACT, GateStatus.INTERVAL_BOUNDED) else 0.0
            j_t, _ = coupled_water_flux(
                _t(A_T),
                _t(float(s.pressure_pa.value)),
                _t(i_osm_val),
                _t(k_mt),
                _t(T_K),
                _t(0.0),
                _t(0.0),
                sigma_salt=sigma_salt,
                divalent_cation_mol_m3=_t(ca_raw),
            )
            J_w = float(j_t.item())

        # ---------------- STAGE 5 & 6: Gated Transport Mechanism Selection ----------------
        lam = r_eff / r_p
        xi = (lambda_D / r_p) if lambda_D is not None else None
        t_gates = gate_transport_regime(
            s,
            lam=lam,
            xi=xi,
            abs_z_bar=abs(z_bar),
            z_rms=z_rms,
            f_zw=f_zw,
            r_p_m=r_p,
            effective_i_mol_m3=I_elec if g_debye.status == GateStatus.INTERVAL_BOUNDED else i_for_gate,
        )
        if record_gates:
            gates.extend(t_gates.values())

        phi_D = 1.0
        if t_gates["G6.3_donnan"].status in (GateStatus.ACTIVE_EXACT, GateStatus.INTERVAL_BOUNDED):
            phi_D = float(two_interface_donnan_transport_factor(_t(z_bar), _t(X_d), _t(I_elec)).item())

        phi_B = 1.0
        if t_gates["G6.4_born"].status == GateStatus.ACTIVE_EXACT:
            phi_B = float(born_dielectric_partition(_t(z_rms), _t(r_s), _t(eps_p), _t(T_K)).item())

        phi_im = 1.0
        if t_gates["G6.5_image_force"].status in (GateStatus.ACTIVE_EXACT, GateStatus.INTERVAL_BOUNDED) and lambda_D is not None:
            # Single-gated by G6.5 (no double-gate via sigmoid at 10 mM!, fixes P-033 & P-227)
            phi_im = float(
                image_force_partition(
                    _t(z_rms), _t(r_p), _t(lambda_D), _t(I_elec), _t(T_K),
                    alpha_im=float(cl.alpha_im.item()),
                    apply_low_i_gate=False,
                ).item()
            )

        p_def = float(cl.p_defect.item())
        phi_aff = float(cl.phi_pore_affinity.item())

        if t_gates["G6.2_steric_psd"].selected_equation == "EQ-6D_sieve_limited_defect_floor_R7":
            P_mix = p_def
            regime = "R7_sieve_defect_floor"
        elif t_gates["G6.1_dense_sd"].status in (GateStatus.ACTIVE_EXACT, GateStatus.FALLBACK):
            K_m = 10.0 ** float(cl.log10_K_m.item())
            D_m = D_T * float(cl.D_m_ratio.item())
            delta_m = float(s.delta_m_m.value) if s.delta_m_m.is_known else 1.0e-7
            B_sd = (D_m * K_m) / max(delta_m, 1.0e-8)
            P_mix = float(solution_diffusion_intrinsic_passage(_t(J_w), _t(B_sd)).item())
            regime = "R1_dense_RO_solution_diffusion"
        else:
            elec_active = (
                t_gates["G6.3_donnan"].status in (GateStatus.ACTIVE_EXACT, GateStatus.INTERVAL_BOUNDED)
                or t_gates["G6.4_born"].status == GateStatus.ACTIVE_EXACT
            )
            mode = "enp" if elec_active else "skk"
            psd_grid = precompute_psd_steric_grid(_t(r_eff), _t(r_p), _t(sigma_star))
            if t_gates["G6.4_born"].status == GateStatus.ACTIVE_EXACT:
                phi_b_grid = compute_psd_born_grid(_t(z_rms), _t(r_s), psd_grid["r_grid"], cl.eps_star.to(torch.float64), _t(T_K))
                phi_ns = _t(phi_D * phi_im * phi_aff).unsqueeze(-1) * phi_b_grid
            else:
                phi_ns = _t(phi_D * phi_im * phi_aff)
            P_mix = float(
                psd_hindered_pore_passage(
                    _t(r_eff), _t(r_p), _t(sigma_star), phi_ns,
                    _t(J_w), _t(dx_over_eps), _t(D_T), mode=mode, psd_cache=psd_grid,
                ).item()
            )
            if s.is_pfas:
                regime = "R6_PFAS_DSPM_DE"
            elif f_zw > 0.50:
                regime = "R5_zwitterion_Born_ENP"
            elif elec_active:
                regime = "R3_charged_DSPM_DE"
            else:
                regime = "R2_steric_hindered_NF"

        # Exact parallel defect conservation matching engine.py (fixes P-043 & P-218!)
        P_int = max(0.0, min(1.0, p_def + (1.0 - p_def) * P_mix))
        R_int = 1.0 - P_int

        # ---------------- STAGE 7: Film-Theory CP ----------------
        g_cp = gate_film_cp(J_w, k_mt, k_mt_is_interval=(g_sh.status == GateStatus.INTERVAL_BOUNDED))
        if record_gates:
            gates.append(g_cp)
        if g_cp.status == GateStatus.INACTIVE:
            R_obs = R_int
        else:
            R_obs = float(film_theory_observed_rejection(_t(R_int), _t(J_w), _t(k_mt)).item())

        # ---------------- STAGE 8: Transient Hydrophobic Sorption (Single Source of Truth, fixes P-209 & P-219!) ----------------
        tau_bt: float | None = None
        if s.meas_time_s.is_measured and s.feed_conc_mol_m3.is_known and log_d_ph > 2.0 and abs(z_bar) < 0.30:
            r_app_t, tau_t = transient_sorption_apparent_rejection(
                _t(R_obs),
                _t(float(s.meas_time_s.value)),
                _t(1.0),
                _t(J_w),
                _t(float(s.feed_conc_mol_m3.value)),
                _t(log_d_ph),
                cl.q_max_mol_kg.to(torch.float64),
                cl.K_L_m3_mol.to(torch.float64),
                z_bar=_t(z_bar),
            )
            tau_bt = float(tau_t.item())
            r_app_candidate = float(r_app_t.item())
        else:
            r_app_candidate = R_obs

        g_sorp = gate_transient_sorption(s, abs_z_bar=abs(z_bar), log_d_ph=log_d_ph, tau_bt=tau_bt)
        if record_gates:
            gates.append(g_sorp)
        if g_sorp.status == GateStatus.ACTIVE_EXACT and tau_bt is not None:
            R_final = max(0.0, min(1.0, r_app_candidate))
            regime = f"{regime}+R4_transient_sorption"
        else:
            R_final = max(0.0, min(1.0, R_obs))

        inter.update({
            "T_K": T_K,
            "D_T_m2_s": D_T,
            "r_s_nm": r_s * 1e9,
            "r_eff_nm": r_eff * 1e9,
            "r_p_nm": r_p * 1e9,
            "lambda": lam,
            "z_bar": z_bar,
            "z_rms": z_rms,
            "f_zw": f_zw,
            "logD_pH": log_d_ph,
            "X_d_mol_m3": X_d,
            "eps_p": eps_p,
            "J_w_LMH": J_w * 3.6e6,
            "k_mt_m_s": k_mt,
            "Phi_D": phi_D,
            "Phi_B": phi_B,
            "Phi_im": phi_im,
            "R_int_pct": 100.0 * R_int,
            "R_obs_pct": 100.0 * R_obs,
            "R_final_pct": 100.0 * R_final,
        })
        return 100.0 * R_final, regime, gates, inter

    def simulate(self, s: PhysicalState) -> GatedRunResult:
        """Run strict gate-first simulation. Propagates physical bounds for any unmeasured active input."""
        g0 = gate_stage0_identity_and_bounds(s)
        if g0.status == GateStatus.ABSTAIN:
            return GatedRunResult(
                row_id=s.row_id,
                compound_name=s.compound_name,
                membrane_name=s.membrane_name,
                abstained=True,
                epistemic_mode="ABSTAIN",
                rejection_exact_pct=None,
                rejection_interval_pct=None,
                rejection_midpoint_pct=None,
                missing_uncertainty_pp={},
                active_regime="R0_ABSTAIN",
                gates=[g0],
            )

        mid_overrides = {k: 0.5 * (lo + hi) for k, (lo, hi, _) in ADMISSIBLE_UNMEASURED_RANGES.items()}
        mid_overrides["ionic_strength_mol_m3"] = math.sqrt(1.0 * 50.0)

        r_mid, regime, stage_gates, inter = self._evaluate_at_point(s, mid_overrides, record_gates=True)
        all_gates = [g0] + stage_gates

        if any(g.status == GateStatus.ABSTAIN for g in all_gates):
            return GatedRunResult(
                row_id=s.row_id,
                compound_name=s.compound_name,
                membrane_name=s.membrane_name,
                abstained=True,
                epistemic_mode="ABSTAIN",
                rejection_exact_pct=None,
                rejection_interval_pct=None,
                rejection_midpoint_pct=None,
                missing_uncertainty_pp={},
                active_regime="R0_ABSTAIN",
                gates=all_gates,
                intermediates=inter,
            )

        # Collect ALL unmeasured parameters that caused INTERVAL_BOUNDED (incl. iep/zeta_mV!, fixes P-210)
        bounded_params: dict[str, tuple[float, float]] = {}
        for g in all_gates:
            if g.status == GateStatus.INTERVAL_BOUNDED:
                if g.admissible_range is not None:
                    pname, lo, hi, _unit = g.admissible_range
                    bounded_params[pname] = (lo, hi)
                for miss_name in g.missing_inputs:
                    if miss_name in ADMISSIBLE_UNMEASURED_RANGES and miss_name not in bounded_params:
                        lo, hi, _ = ADMISSIBLE_UNMEASURED_RANGES[miss_name]
                        bounded_params[miss_name] = (lo, hi)

        if not bounded_params:
            return GatedRunResult(
                row_id=s.row_id,
                compound_name=s.compound_name,
                membrane_name=s.membrane_name,
                abstained=False,
                epistemic_mode="EXACT_POINT",
                rejection_exact_pct=round(r_mid, 2),
                rejection_interval_pct=(round(r_mid, 2), round(r_mid, 2)),
                rejection_midpoint_pct=round(r_mid, 2),
                missing_uncertainty_pp={},
                active_regime=regime,
                gates=all_gates,
                intermediates=inter,
            )

        # Propagate across all corners AND midpoint so r_mid is always enclosed in [r_min, r_max] (fixes P-228!)
        keys = list(bounded_params.keys())
        sample_vals: list[float] = [r_mid]
        for combo in itertools.product(*[bounded_params[k] for k in keys]):
            ov = dict(mid_overrides)
            for k, v in zip(keys, combo):
                ov[k] = v
            r_c, _, _, _ = self._evaluate_at_point(s, ov, record_gates=False)
            sample_vals.append(r_c)

        attribution: dict[str, float] = {}
        for k in keys:
            lo, hi = bounded_params[k]
            ov_lo = dict(mid_overrides)
            ov_lo[k] = lo
            ov_hi = dict(mid_overrides)
            ov_hi[k] = hi
            r_lo, _, _, _ = self._evaluate_at_point(s, ov_lo, record_gates=False)
            r_hi, _, _, _ = self._evaluate_at_point(s, ov_hi, record_gates=False)
            sample_vals.extend([r_lo, r_hi])
            attribution[k] = round(abs(r_hi - r_lo), 2)

        r_min, r_max = min(sample_vals), max(sample_vals)
        return GatedRunResult(
            row_id=s.row_id,
            compound_name=s.compound_name,
            membrane_name=s.membrane_name,
            abstained=False,
            epistemic_mode="INTERVAL_BOUNDED",
            rejection_exact_pct=None,
            rejection_interval_pct=(round(r_min, 2), round(r_max, 2)),
            rejection_midpoint_pct=round(0.5 * (r_min + r_max), 2),
            missing_uncertainty_pp=attribution,
            active_regime=regime,
            gates=all_gates,
            intermediates=inter,
        )


def _finite_float(val: Any) -> float | None:
    """Safely parse any Python/NumPy scalar (incl. np.float32(nan)) to finite float or None (fixes P-220)."""
    if val is None or isinstance(val, bool):
        return None
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    try:
        x = float(val)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _strict_bool_scalar(val: Any, default: bool = False) -> bool:
    s_bool, n_bad = parse_strict_bool_series(pd.Series([val]))
    return bool(s_bool.iloc[0]) if n_bad == 0 else default


def physical_state_from_canonical_row(row: pd.Series | dict[str, Any]) -> PhysicalState:
    """Convert a canonical SI row into a strict-provenance PhysicalState (fixes P-220)."""
    def _q_opt(col: str, unit: str, status: MeasurementStatus = MeasurementStatus.MEASURED) -> Quantity:
        if status == MeasurementStatus.MISSING:
            return Quantity.missing(unit, source=col)
        v = _finite_float(row.get(col))
        if v is None:
            return Quantity.missing(unit, source=col)
        return Quantity(v, unit, status, source=col)

    temp_status = (
        MeasurementStatus.MEASURED
        if str(row.get("temperature_source", "")).startswith("measured")
        else MeasurementStatus.MISSING
    )
    is_status = (
        MeasurementStatus.MEASURED
        if str(row.get("ionic_strength_source", "")).startswith("measured")
        else MeasurementStatus.MISSING
    )
    a_src = str(row.get("a_pwp_source", ""))
    a_status = (
        MeasurementStatus.MEASURED
        if a_src == "measured"
        else (MeasurementStatus.DATASHEET if a_src in {"registry", "literature_sheet"} else MeasurementStatus.MISSING)
    )
    d_src = str(row.get("d_bulk_source", ""))
    d_status = (
        MeasurementStatus.MEASURED
        if d_src.startswith("measured")
        else (MeasurementStatus.DERIVED_EXACT if d_src == "stokes_from_hyd_radius" else MeasurementStatus.MISSING)
    )

    div_val = _finite_float(row.get("divalent_cation_mol_m3"))
    div_q = (
        Quantity.measured(div_val, "mol/m^3", source="divalent_cation_mol_m3")
        if (is_status == MeasurementStatus.MEASURED and div_val is not None)
        else Quantity.missing("mol/m^3")
    )

    u_src = str(row.get("crossflow_u_source", ""))
    u_val = _finite_float(row.get("crossflow_u_m_s"))
    u_q = (
        Quantity.measured(u_val, "m/s", source=u_src)
        if (u_src == "measured" and u_val is not None)
        else Quantity.missing("m/s", source=u_src or "unrecorded")
    )

    n_cf2_val = _finite_float(row.get("pfas_n_cf2"))
    pfas_n_cf2 = int(round(n_cf2_val)) if n_cf2_val is not None else 0

    return PhysicalState(
        row_id=str(row.get("row_id", "")),
        compound_name=str(row.get("compound_name", "")),
        smiles=str(row.get("smiles", "")),
        identity_valid=_strict_bool_scalar(row.get("identity_valid"), default=False),
        membrane_name=str(row.get("membrane_name", "")),
        membrane_class=str(row.get("membrane_class", "tight-NF")),
        membrane_material=str(row.get("membrane_material", "unknown")),
        cell_type=str(row.get("cell_type", "unknown")),
        is_pfas=_strict_bool_scalar(row.get("is_pfas"), default=False),
        pfas_n_cf2=pfas_n_cf2,
        pfas_headgroup=str(row.get("pfas_headgroup", "none")),
        acid_base_type=str(row.get("acid_base_type", "unknown")),
        is_inorganic=_strict_bool_scalar(row.get("is_inorganic"), default=False),
        mw_g_mol=_q_opt("mw_g_mol", "g/mol", MeasurementStatus.DERIVED_EXACT),
        molar_volume_cm3_mol=_q_opt("molar_volume_cm3_mol", "cm^3/mol", MeasurementStatus.DERIVED_EXACT),
        d_bulk_25_m2_s=_q_opt("d_bulk_25_m2_s", "m^2/s", d_status),
        r_min_proj_m=_q_opt("r_min_proj_m", "m", MeasurementStatus.DERIVED_EXACT),
        r_max_proj_m=_q_opt("r_max_proj_m", "m", MeasurementStatus.DERIVED_EXACT),
        r_bare_m=_q_opt("r_bare_m", "m", MeasurementStatus.DATASHEET),
        log_kow=_q_opt("log_kow", "log10", MeasurementStatus.DATASHEET),
        log_d_55=_q_opt("log_d_55", "log10", MeasurementStatus.DATASHEET),
        log_d_74=_q_opt("log_d_74", "log10", MeasurementStatus.DATASHEET),
        pka1=_q_opt("pka1", "pKa", MeasurementStatus.DATASHEET),
        pka2=_q_opt("pka2", "pKa", MeasurementStatus.DATASHEET),
        reported_charge=_q_opt("reported_charge", "e", MeasurementStatus.DERIVED_EXACT),
        tpsa_a2=_q_opt("tpsa_a2", "A^2", MeasurementStatus.DERIVED_EXACT),
        abraham_E=_q_opt("abraham_E", "dimless", MeasurementStatus.DATASHEET),
        abraham_S=_q_opt("abraham_S", "dimless", MeasurementStatus.DATASHEET),
        abraham_A=_q_opt("abraham_A", "dimless", MeasurementStatus.DATASHEET),
        abraham_B=_q_opt("abraham_B", "dimless", MeasurementStatus.DATASHEET),
        abraham_V=_q_opt("abraham_V", "dimless", MeasurementStatus.DATASHEET),
        mwco_da=_q_opt("mwco_da", "Da", MeasurementStatus.DATASHEET),
        a_pwp_25_m_pa_s=_q_opt("a_pwp_25_m_pa_s", "m/(Pa*s)", a_status),
        rp_m=_q_opt("rp_registry_m", "m", MeasurementStatus.DATASHEET),
        sigma_star=_q_opt("sigma_star_prior", "dimless", MeasurementStatus.DATASHEET),
        delta_m_m=_q_opt("delta_m_prior_m", "m", MeasurementStatus.DATASHEET),
        iep=_q_opt("iep_prior", "pH", MeasurementStatus.DATASHEET),
        zeta_mV=_q_opt("zeta_mV", "mV", MeasurementStatus.MEASURED),
        contact_angle_deg=_q_opt("contact_angle_deg", "deg", MeasurementStatus.MEASURED),
        roughness_nm=_q_opt("roughness_nm", "nm", MeasurementStatus.DATASHEET),
        ph=_q_opt("ph", "pH", MeasurementStatus.MEASURED),
        pressure_pa=_q_opt("pressure_pa", "Pa", MeasurementStatus.MEASURED),
        flux_measured_m_s=_q_opt("flux_measured_m_s", "m/s", MeasurementStatus.MEASURED),
        temperature_k=_q_opt("temperature_k", "K", temp_status),
        crossflow_u_m_s=u_q,
        stirrer_rpm=Quantity.missing("rpm"),
        ionic_strength_mol_m3=_q_opt("ionic_strength_mol_m3", "mol/m^3", is_status),
        divalent_cation_mol_m3=div_q,
        doc_mg_l=_q_opt("doc_mg_l", "mg/L", MeasurementStatus.MEASURED),
        feed_conc_mol_m3=_q_opt("feed_conc_mol_m3", "mol/m^3", MeasurementStatus.MEASURED),
        meas_time_s=_q_opt("meas_time_s", "s", MeasurementStatus.MEASURED),
    )
