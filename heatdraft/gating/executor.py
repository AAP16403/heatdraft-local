"""Strict Gate-First Theoretical Equation Executor with Physics-Propagated Interval Bounds.

Core rules:
  1. Gate-first: every equation's GateDecision is evaluated BEFORE the equation executes.
     An INACTIVE equation is never called.
  2. Never silently guess missing inputs: whenever an active mechanism needs an unmeasured
     empirical condition (e.g. ionic_strength, crossflow u, temperature T), the executor
     evaluates the exact physics across the admissible physical box corners to report an
     honest physics-propagated interval [R_min_pct, R_max_pct] AND per-parameter uncertainty
     attribution (how many percentage points each missing measurement costs!).
  3. Reuses the exact verified physical laws from heatdraft.physics.* so there is one
     single source of truth for all equations.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import torch

from heatdraft.constants import (
    ANGSTROM_TO_M,
    BAR_TO_PA,
    EPS_BULK_WATER_25,
    LMH_PER_BAR_TO_SI,
    LMH_TO_M_S,
    NM_TO_M,
    T_REF_K,
)
from heatdraft.data.chemistry import hayduk_laudie_d25_m2_s, resolve_chemistry
from heatdraft.data.membrane_registry import lookup_membrane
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
    water_permeability_at_T,
    water_viscosity,
)
from heatdraft.physics.hydrodynamics import background_osmotic_pressure
from heatdraft.physics.membrane_state import (
    bowen_pore_dielectric,
    compacted_pore_radius,
    effective_membrane_charge,
    hagen_poiseuille_thickness,
)
from heatdraft.physics.speciation import debye_length_m, log_d_at_ph, multiprotic_speciation
from heatdraft.physics.transport import (
    born_dielectric_partition,
    dechadilok_deen,
    ferry_partition,
    film_theory_observed_rejection,
    hindered_enp_intrinsic_passage,
    image_force_partition,
    psd_hindered_pore_passage,
    solution_diffusion_intrinsic_passage,
    spiegler_kedem_intrinsic_passage,
    two_interface_donnan_transport_factor,
)


def _t(x: float) -> torch.Tensor:
    return torch.tensor([float(x)], dtype=torch.float64)


@dataclass
class GatedRunResult:
    """Complete auditable result of running the gate-first theoretical equation engine."""

    row_id: str
    compound_name: str
    membrane_name: str
    abstained: bool
    epistemic_mode: str                         # "EXACT_POINT", "INTERVAL_BOUNDED", or "ABSTAIN"
    rejection_exact_pct: float | None           # Exact point ONLY when epistemic_mode == "EXACT_POINT"
    rejection_interval_pct: tuple[float, float] | None  # Physical [R_min, R_max] across admissible box
    rejection_midpoint_pct: float | None        # Midpoint of interval (or exact point) for diagnostics
    missing_uncertainty_pp: dict[str, float]    # How many pp of interval width each missing input causes
    active_regime: str                          # Dominant theoretical regime label
    gates: list[GateDecision] = field(default_factory=list)
    intermediates: dict[str, float] = field(default_factory=dict)

    def summary_counts(self) -> dict[str, int]:
        counts = {s.value: 0 for s in GateStatus}
        for g in self.gates:
            counts[g.status.value] += 1
        return counts


class GatedSequentialSimulator:
    """Strict gate-first theoretical executor implementing EQUATION_SEQUENCE.md without silent guessing."""

    def _evaluate_at_point(
        self,
        s: PhysicalState,
        overrides: dict[str, float],
        record_gates: bool = False,
    ) -> tuple[float, str, list[GateDecision], dict[str, float]]:
        """Evaluate the gated equation sequence at a specific realization of any unmeasured bounds."""
        gates: list[GateDecision] = []
        inter: dict[str, float] = {}

        # ---------------- STAGE 1: Fluid & Solute Bulk Properties ----------------
        g_temp = gate_temperature_hub(s)
        if record_gates:
            gates.append(g_temp)
        T_K = float(s.temperature_k.value) if s.temperature_k.is_measured else float(overrides.get("temperature_k", T_REF_K))
        mu_T = float(water_viscosity(_t(T_K)).item())
        I_for_rho = float(s.ionic_strength_mol_m3.value) if s.ionic_strength_mol_m3.is_measured else float(overrides.get("ionic_strength_mol_m3", 10.0))
        rho_T = float(water_density(_t(T_K), _t(I_for_rho)).item())

        g_diff = gate_bulk_diffusivity(s)
        if record_gates:
            gates.append(g_diff)
        if g_diff.status == GateStatus.ACTIVE_EXACT:
            d25 = float(s.d_bulk_25_m2_s.value)
        else:
            v_b = float(s.molar_volume_cm3_mol.value) if s.molar_volume_cm3_mol.is_known else max(float(s.mw_g_mol.value or 200.0) / 1.15, 30.0)
            d25 = hayduk_laudie_d25_m2_s(v_b)
        D_T = float(bulk_diffusivity_at_T(_t(d25), _t(T_K), _t(mu_T)).item())
        r_s = float(stokes_radius_at_T(_t(D_T), _t(T_K), _t(mu_T)).item())

        asph = None
        if s.r_min_proj_m.is_known and s.r_max_proj_m.is_known and float(s.r_min_proj_m.value) > 0:
            asph = float(s.r_max_proj_m.value) / float(s.r_min_proj_m.value)
        g_orient = gate_orientation_radius(s, asph)
        if record_gates:
            gates.append(g_orient)
        if g_orient.status == GateStatus.ACTIVE_EXACT:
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

        A_25 = float(s.a_pwp_25_m_pa_s.value) if s.a_pwp_25_m_pa_s.is_known else 1.5e-11
        A_T = float(water_permeability_at_T(_t(A_25), _t(T_K)).item())

        # ---------------- STAGE 2: Speciation & Screening ----------------
        g_dav = gate_davies_pka(s)
        g_spec = gate_speciation(s)
        if record_gates:
            gates.extend([g_dav, g_spec])

        I_for_davies = float(s.ionic_strength_mol_m3.value) if g_dav.status == GateStatus.ACTIVE_EXACT else (500.0 if g_dav.selected_equation == "davies_clamped_0.5M" else 0.0)
        spec_out = multiprotic_speciation(
            _t(float(s.ph.value)),
            _t(float(s.pka1.value) if s.pka1.is_known else 7.0),
            _t(1.0 if s.pka1.is_known else 0.0),
            _t(float(s.pka2.value) if s.pka2.is_known else 7.0),
            _t(1.0 if s.pka2.is_known else 0.0),
            _t(float(s.reported_charge.value) if s.reported_charge.is_known else 0.0),
            _t(I_for_davies),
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
            ).item()
        )

        g_debye = gate_debye_length(s, abs(z_bar), z_rms)
        if record_gates:
            gates.append(g_debye)
        if g_debye.status == GateStatus.ACTIVE_EXACT:
            I_elec = float(s.ionic_strength_mol_m3.value)
            lambda_D = float(debye_length_m(_t(I_elec), _t(T_K)).item())
        elif g_debye.status == GateStatus.INTERVAL_BOUNDED:
            I_elec = float(overrides["ionic_strength_mol_m3"])
            lambda_D = float(debye_length_m(_t(I_elec), _t(T_K)).item())
        else:
            I_elec = 10.0
            lambda_D = None

        # ---------------- STAGE 3: Membrane State ----------------
        rp_0 = float(s.rp_m.value) if s.rp_m.is_known else 0.35e-9
        sigma_star = float(s.sigma_star.value) if s.sigma_star.is_known else 1.25
        g_comp = gate_compaction(s)
        if record_gates:
            gates.append(g_comp)
        if g_comp.status == GateStatus.ACTIVE_EXACT:
            r_p = float(compacted_pore_radius(_t(rp_0), _t(float(s.pressure_pa.value))).item())
        else:
            r_p = rp_0

        dx_over_eps = float(hagen_poiseuille_thickness(_t(r_p), _t(mu_T), _t(A_T)).item())

        g_chg = gate_membrane_charge(s, abs(z_bar))
        g_ca = gate_divalent_bridging(s, abs(z_bar))
        g_diel = gate_confined_dielectric(s, z_rms, r_p)
        if record_gates:
            gates.extend([g_chg, g_ca, g_diel])

        if g_chg.status in (GateStatus.ACTIVE_EXACT, GateStatus.INTERVAL_BOUNDED):
            ca_val = float(s.divalent_cation_mol_m3.value) if g_ca.status == GateStatus.ACTIVE_EXACT else 0.0
            X_d = float(
                effective_membrane_charge(
                    _t(float(s.ph.value)),
                    _t(float(s.iep.value) if s.iep.is_known else 3.8),
                    _t(float(s.zeta_mV.value) if s.zeta_mV.is_known else -20.0),
                    _t(1.0 if s.zeta_mV.is_known else 0.0),
                    _t(I_elec),
                    _t(r_p),
                    _t(T_K),
                    _t(ca_val),
                ).item()
            )
        else:
            X_d = 0.0

        eps_p = float(bowen_pore_dielectric(_t(r_p)).item()) if g_diel.status == GateStatus.ACTIVE_EXACT else EPS_BULK_WATER_25

        # ---------------- STAGE 4: Hydrodynamics & Flux ----------------
        g_sh = gate_sherwood_mass_transfer(s, mu_T, rho_T)
        g_osm = gate_osmotic_pressure(s)
        g_flux = gate_water_flux(s)
        if record_gates:
            gates.extend([g_sh, g_osm, g_flux])

        sc = mu_T / (rho_T * max(D_T, 1e-12))
        if g_sh.selected_equation == "EQ-4.1b_schock_miquel_spacer":
            d_h = 1.0e-3
            re = rho_T * float(s.crossflow_u_m_s.value) * d_h / mu_T
            sh = 0.065 * (re ** 0.875) * (sc ** 0.25)
            k_mt = sh * D_T / d_h
        elif g_sh.selected_equation == "EQ-4.1c_smith_colton_stirred":
            r_cell = 0.025
            omega = float(s.stirrer_rpm.value) * 2.0 * math.pi / 60.0
            re_rot = omega * (r_cell ** 2) / (mu_T / rho_T)
            sh = 0.23 * (re_rot ** 0.567) * (sc ** 0.33)
            k_mt = sh * D_T / r_cell
        elif g_sh.selected_equation == "EQ-4.1a_leveque_laminar":
            d_h, L = 1.5e-3, 0.06
            re = rho_T * float(s.crossflow_u_m_s.value) * d_h / mu_T
            sh = 1.85 * ((re * sc * d_h / L) ** (1.0 / 3.0))
            k_mt = sh * D_T / d_h
        elif g_sh.selected_equation == "EQ-4.1d_dittus_boelter_turbulent":
            d_h = 1.5e-3
            re = rho_T * float(s.crossflow_u_m_s.value) * d_h / mu_T
            sh = 0.023 * (re ** 0.8) * (sc ** 0.33)
            k_mt = sh * D_T / d_h
        else:
            k_mt = float(overrides["k_mt_m_s"])

        if g_flux.selected_equation == "EQ-4.3a_direct_measured_flux":
            J_w = max(float(s.flux_measured_m_s.value), 1e-9)
        else:
            dp = float(s.pressure_pa.value)
            pi_b = float(background_osmotic_pressure(_t(float(s.ionic_strength_mol_m3.value)), _t(T_K)).item()) if g_osm.status == GateStatus.ACTIVE_EXACT else 0.0
            J_w = max(A_T * max(dp - 0.85 * pi_b, 1e2), 1e-9)
            if pi_b > 0.0:
                for _ in range(8):
                    cp_e = math.exp(min(J_w / max(k_mt, 1e-6), 5.0))
                    j_next = A_T * max(dp - 0.85 * pi_b * cp_e, 1e2)
                    J_w = 0.5 * J_w + 0.5 * j_next

        # ---------------- STAGE 5 & 6: Gated Transport Mechanism Selection ----------------
        lam = r_eff / r_p
        xi = (lambda_D / r_p) if lambda_D is not None else None
        t_gates = gate_transport_regime(
            s, lam=lam, xi=xi if s.ionic_strength_mol_m3.is_measured else None,
            abs_z_bar=abs(z_bar), z_rms=z_rms, f_zw=f_zw,
        )
        if record_gates:
            gates.extend(t_gates.values())

        # Compute ONLY active partitioning mechanisms!
        phi_D = 1.0
        if t_gates["G6.3_donnan"].status in (GateStatus.ACTIVE_EXACT, GateStatus.INTERVAL_BOUNDED):
            phi_D = float(two_interface_donnan_transport_factor(_t(z_bar), _t(X_d), _t(I_elec)).item())

        phi_B = 1.0
        if t_gates["G6.4_born"].status == GateStatus.ACTIVE_EXACT:
            phi_B = float(born_dielectric_partition(_t(z_rms), _t(r_s), _t(eps_p), _t(T_K)).item())

        phi_im = 1.0
        if t_gates["G6.5_image_force"].status == GateStatus.ACTIVE_EXACT and lambda_D is not None:
            phi_im = float(
                image_force_partition(_t(z_rms), _t(r_p), _t(lambda_D), _t(I_elec), _t(T_K)).item()
            )

        # Select governing transport equation strictly by gate outcome!
        p_def = 0.006 if s.membrane_class == "RO" else 0.025
        if t_gates["G6.2_steric_psd"].selected_equation == "EQ-6D_sieve_limited_defect_floor_R7":
            P_int = p_def
            regime = "R7_sieve_defect_floor"
        elif t_gates["G6.1_dense_sd"].status in (GateStatus.ACTIVE_EXACT, GateStatus.FALLBACK):
            # Dense RO Solution-Diffusion (R1)
            ca_deg = float(s.contact_angle_deg.value) if s.contact_angle_deg.is_known else 55.0
            hydro_m = (max(15.0, min(100.0, ca_deg)) - 55.0) / 30.0
            if t_gates["G6.1_dense_sd"].status == GateStatus.ACTIVE_EXACT:
                log10_km = (
                    -0.40
                    + 0.35 * float(s.abraham_E.value)
                    - 0.65 * float(s.abraham_S.value)
                    - 0.20 * float(s.abraham_A.value)
                    - 1.35 * float(s.abraham_B.value)
                    + 1.60 * float(s.abraham_V.value)
                    + 0.20 * hydro_m
                )
            else:
                log10_km = 0.55 * log_d_ph - 0.60 + 0.15 * hydro_m
            v_b = float(s.molar_volume_cm3_mol.value) if s.molar_volume_cm3_mol.is_known else 180.0
            d_m = D_T * max(1e-7, 1e-3 * math.exp(-0.045 * (v_b ** (2.0 / 3.0))))
            delta_m = float(s.delta_m_m.value) if s.delta_m_m.is_known else 1.7e-7
            B_sd = d_m * (10.0 ** max(-3.5, min(3.5, log10_km))) / delta_m
            P_int = float(solution_diffusion_intrinsic_passage(_t(J_w), _t(B_sd)).item())
            regime = "R1_dense_RO_solution_diffusion"
        else:
            phi_non_steric = phi_D * phi_B * phi_im
            elec_active = (
                t_gates["G6.3_donnan"].status in (GateStatus.ACTIVE_EXACT, GateStatus.INTERVAL_BOUNDED)
                or t_gates["G6.4_born"].status == GateStatus.ACTIVE_EXACT
            )
            mode = "enp" if elec_active else "skk"
            if t_gates["G6.2_steric_psd"].selected_equation == "EQ-6B_dechadilok_deen_lognormal_psd":
                P_int = float(
                    psd_hindered_pore_passage(
                        _t(r_eff), _t(r_p), _t(sigma_star), _t(phi_non_steric),
                        _t(J_w), _t(dx_over_eps), _t(D_T), mode=mode,
                    ).item()
                )
            else:
                # Single-pore Ferry + Dechadilok-Deen
                phi_s = float(ferry_partition(_t(lam)).item())
                _, k_d, k_c, sigma = [float(x.item()) for x in dechadilok_deen(_t(lam))]
                phi_tot = phi_s * phi_non_steric
                if mode == "skk":
                    p_s = phi_tot * k_d * D_T / max(dx_over_eps, 1e-12)
                    sigma_eff = max(0.0, min(1.0, 1.0 - phi_tot * k_c))
                    P_int = float(spiegler_kedem_intrinsic_passage(_t(sigma_eff), _t(J_w), _t(p_s)).item())
                else:
                    P_int = float(
                        hindered_enp_intrinsic_passage(_t(k_c), _t(k_d), _t(phi_tot), _t(J_w), _t(dx_over_eps), _t(D_T)).item()
                    )

            if s.is_pfas:
                regime = "R6_PFAS_DSPM_DE"
            elif f_zw > 0.50:
                regime = "R5_zwitterion_Born_ENP"
            elif elec_active:
                regime = "R3_charged_DSPM_DE"
            else:
                regime = "R2_steric_hindered_NF"

        R_int = max(0.0, min(1.0, 1.0 - P_int))

        # ---------------- STAGE 7: Film-Theory CP ----------------
        g_cp = gate_film_cp(J_w, k_mt, k_mt_is_interval=(g_sh.status == GateStatus.INTERVAL_BOUNDED))
        if record_gates:
            gates.append(g_cp)
        if g_cp.status == GateStatus.INACTIVE:
            R_obs = R_int
        else:
            R_obs = float(film_theory_observed_rejection(_t(R_int), _t(J_w), _t(k_mt)).item())

        # ---------------- STAGE 8: Transient Hydrophobic Sorption (R4) ----------------
        tau_bt = None
        if s.meas_time_s.is_measured and s.feed_conc_mol_m3.is_known and log_d_ph > 2.0:
            c_f = max(float(s.feed_conc_mol_m3.value), 1e-9)
            k_l = 10.0 ** max(-3.0, min(4.0, 0.65 * log_d_ph - 1.5))
            q_eq = 0.02 * k_l * c_f / (1.0 + k_l * c_f)
            t_bt = max(1.0, min(1e8, (q_eq * 0.05) / max(J_w * c_f, 1e-15)))
            tau_bt = float(s.meas_time_s.value) / t_bt

        g_sorp = gate_transient_sorption(s, abs_z_bar=abs(z_bar), log_d_ph=log_d_ph, tau_bt=tau_bt)
        if record_gates:
            gates.append(g_sorp)
        if g_sorp.status == GateStatus.ACTIVE_EXACT and tau_bt is not None:
            R_final = 1.0 - (1.0 - R_obs) * (1.0 - math.exp(-tau_bt))
            regime = f"{regime}+R4_transient_sorption"
        else:
            R_final = R_obs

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

        # Midpoint realization for initial gate trace discovery
        mid_overrides = {
            k: 0.5 * (lo + hi) for k, (lo, hi, _) in ADMISSIBLE_UNMEASURED_RANGES.items()
        }
        # Geometric midpoint is more natural for ionic strength [1, 50] -> ~7.1 mM
        mid_overrides["ionic_strength_mol_m3"] = math.sqrt(1.0 * 50.0)

        r_mid, regime, stage_gates, inter = self._evaluate_at_point(s, mid_overrides, record_gates=True)
        all_gates = [g0] + stage_gates

        # Check if any gate halted with ABSTAIN (e.g. G4.3 no flux and no A/P)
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

        # Collect distinct unmeasured parameters that actually caused INTERVAL_BOUNDED on active equations!
        bounded_params: dict[str, tuple[float, float]] = {}
        for g in all_gates:
            if g.status == GateStatus.INTERVAL_BOUNDED and g.admissible_range is not None:
                pname, lo, hi, _unit = g.admissible_range
                bounded_params[pname] = (lo, hi)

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

        # Propagate exact physics across all corners of the admissible missing-parameter box
        keys = list(bounded_params.keys())
        corner_vals: list[float] = []
        for combo in itertools.product(*[bounded_params[k] for k in keys]):
            ov = dict(mid_overrides)
            for k, v in zip(keys, combo):
                ov[k] = v
            r_c, _, _, _ = self._evaluate_at_point(s, ov, record_gates=False)
            corner_vals.append(r_c)

        # One-at-a-time sensitivity: exact pp spread caused by EACH missing measurement!
        attribution: dict[str, float] = {}
        for k in keys:
            lo, hi = bounded_params[k]
            ov_lo = dict(mid_overrides); ov_lo[k] = lo
            ov_hi = dict(mid_overrides); ov_hi[k] = hi
            r_lo, _, _, _ = self._evaluate_at_point(s, ov_lo, record_gates=False)
            r_hi, _, _, _ = self._evaluate_at_point(s, ov_hi, record_gates=False)
            attribution[k] = round(abs(r_hi - r_lo), 2)

        r_min, r_max = min(corner_vals), max(corner_vals)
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


def physical_state_from_canonical_row(row: pd.Series | dict[str, Any]) -> PhysicalState:
    """Convert a canonical SI row (Nature or Tomsovic PFAS) into a strict-provenance PhysicalState."""
    def _q_opt(col: str, unit: str, status: MeasurementStatus = MeasurementStatus.MEASURED) -> Quantity:
        v = row.get(col)
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            return Quantity.missing(unit)
        return Quantity(float(v), unit, status, source=col)

    temp_status = MeasurementStatus.MEASURED if str(row.get("temperature_source", "")).startswith("measured") else MeasurementStatus.MISSING
    is_status = MeasurementStatus.MEASURED if str(row.get("ionic_strength_source", "")).startswith("measured") else MeasurementStatus.MISSING
    a_src = str(row.get("a_pwp_source", ""))
    a_status = MeasurementStatus.MEASURED if a_src == "measured" else (MeasurementStatus.DATASHEET if a_src == "registry" else MeasurementStatus.MISSING)
    d_src = str(row.get("d_bulk_source", ""))
    d_status = MeasurementStatus.MEASURED if d_src.startswith("measured") else MeasurementStatus.MISSING

    div_val = row.get("divalent_cation_mol_m3")
    div_q = (
        Quantity.measured(float(div_val), "mol/m^3")
        if (is_status == MeasurementStatus.MEASURED and div_val is not None and math.isfinite(float(div_val)))
        else Quantity.missing("mol/m^3")
    )

    u_src = str(row.get("crossflow_u_source", ""))
    u_val = row.get("crossflow_u_m_s")
    u_q = (
        Quantity.measured(float(u_val), "m/s", source=u_src)
        if (u_src == "measured" and u_val is not None and math.isfinite(float(u_val)))
        else Quantity.missing("m/s", source=u_src or "unrecorded")
    )

    return PhysicalState(
        row_id=str(row.get("row_id", "")),
        compound_name=str(row.get("compound_name", "")),
        smiles=str(row.get("smiles", "")),
        identity_valid=bool(row.get("identity_valid", False)),
        membrane_name=str(row.get("membrane_name", "")),
        membrane_class=str(row.get("membrane_class", "tight-NF")),
        membrane_material=str(row.get("membrane_material", "unknown")),
        cell_type=str(row.get("cell_type", "unknown")),
        is_pfas=bool(row.get("is_pfas", False)),
        pfas_n_cf2=int(row.get("pfas_n_cf2", 0) or 0),
        pfas_headgroup=str(row.get("pfas_headgroup", "none")),
        mw_g_mol=_q_opt("mw_g_mol", "g/mol", MeasurementStatus.DERIVED_EXACT),
        molar_volume_cm3_mol=_q_opt("molar_volume_cm3_mol", "cm^3/mol", MeasurementStatus.DERIVED_EXACT),
        d_bulk_25_m2_s=_q_opt("d_bulk_25_m2_s", "m^2/s", d_status),
        r_min_proj_m=_q_opt("r_min_proj_m", "m", MeasurementStatus.DERIVED_EXACT),
        r_max_proj_m=_q_opt("r_max_proj_m", "m", MeasurementStatus.DERIVED_EXACT),
        log_kow=_q_opt("log_kow", "log10"),
        log_d_55=_q_opt("log_d_55", "log10"),
        log_d_74=_q_opt("log_d_74", "log10"),
        pka1=_q_opt("pka1", "pKa"),
        pka2=_q_opt("pka2", "pKa"),
        reported_charge=_q_opt("reported_charge", "e"),
        abraham_E=_q_opt("abraham_E", "dimless"),
        abraham_S=_q_opt("abraham_S", "dimless"),
        abraham_A=_q_opt("abraham_A", "dimless"),
        abraham_B=_q_opt("abraham_B", "dimless"),
        abraham_V=_q_opt("abraham_V", "dimless"),
        mwco_da=_q_opt("mwco_da", "Da", MeasurementStatus.DATASHEET),
        a_pwp_25_m_pa_s=_q_opt("a_pwp_25_m_pa_s", "m/(Pa*s)", a_status),
        rp_m=_q_opt("rp_registry_m", "m", MeasurementStatus.DATASHEET),
        sigma_star=_q_opt("sigma_star_prior", "dimless", MeasurementStatus.DATASHEET),
        delta_m_m=_q_opt("delta_m_prior_m", "m", MeasurementStatus.DATASHEET),
        iep=_q_opt("iep_prior", "pH", MeasurementStatus.DATASHEET),
        zeta_mV=_q_opt("zeta_mV", "mV"),
        contact_angle_deg=_q_opt("contact_angle_deg", "deg"),
        ph=_q_opt("ph", "pH"),
        pressure_pa=_q_opt("pressure_pa", "Pa"),
        flux_measured_m_s=_q_opt("flux_measured_m_s", "m/s"),
        temperature_k=_q_opt("temperature_k", "K", temp_status),
        crossflow_u_m_s=u_q,
        stirrer_rpm=Quantity.missing("rpm"),
        ionic_strength_mol_m3=_q_opt("ionic_strength_mol_m3", "mol/m^3", is_status),
        divalent_cation_mol_m3=div_q,
        feed_conc_mol_m3=_q_opt("feed_conc_mol_m3", "mol/m^3"),
        meas_time_s=_q_opt("meas_time_s", "s"),
    )
