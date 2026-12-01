"""Formal Theoretical Equation Gates (Stages 0 -> 8).

Every gate encodes the EXACT physical and empirical validity conditions deciding:
  - WHEN an equation is physically valid and should execute (`ACTIVE_EXACT`),
  - WHEN an equation is physically negligible / inapplicable (`INACTIVE`),
  - WHEN a valid lower-requirement equation takes over (`FALLBACK`),
  - WHEN a required empirical condition is unmeasured so physical bounds must be propagated
    rather than guessing a single point (`INTERVAL_BOUNDED`), or
  - WHEN the input violates operating/chemical domain bounds (`ABSTAIN`).

Thresholds are 100% aligned with schema.py, router.py, and EQUATION_SEQUENCE.md.
"""

from __future__ import annotations

import math

from heatdraft.constants import BAR_TO_PA, LMH_PER_BAR_TO_SI, T_REF_K
from heatdraft.data.chemistry import hayduk_laudie_d25_m2_s
from heatdraft.gating.contracts import GateDecision, GateStatus, PhysicalState

# Hard operating validity bounds aligned with schema.py & engine.py (fixes P-213)
OPERATING_BOUNDS: dict[str, tuple[float, float, str]] = {
    "ph": (0.0, 14.0, "pH"),
    "temperature_k": (273.15, 353.15, "K"),
    "pressure_pa": (0.1 * BAR_TO_PA, 150.0 * BAR_TO_PA, "Pa"),
    "flux_measured_m_s": (1.0e-9, 5.0e-3, "m/s"),
    "rp_m": (0.10e-9, 5.0e-9, "m"),
    "mw_g_mol": (5.0, 2000.0, "g/mol"),
    "ionic_strength_mol_m3": (0.0, 6000.0, "mol/m^3"),
    "divalent_cation_mol_m3": (0.0, 1000.0, "mol/m^3"),
    "feed_conc_mol_m3": (0.0, 5000.0, "mol/m^3"),
    "meas_time_s": (1.0, 1.0e8, "s"),
    "a_pwp_25_m_pa_s": (1.0e-14, 1.0e-8, "m/(Pa*s)"),
    "d_bulk_25_m2_s": (1.0e-11, 1.0e-8, "m^2/s"),
    "zeta_mV": (-150.0, 150.0, "mV"),
    "iep": (0.5, 13.5, "pH"),
    "contact_angle_deg": (0.0, 180.0, "deg"),
    "crossflow_u_m_s": (1.0e-4, 5.0, "m/s"),
}

# Physically admissible propagation ranges when a required empirical condition is UNMEASURED
ADMISSIBLE_UNMEASURED_RANGES: dict[str, tuple[float, float, str]] = {
    "temperature_k": (293.15, 298.15, "K"),          # typical 20-25 C ambient bench range
    "ionic_strength_mol_m3": (1.0, 50.0, "mol/m^3"), # 1-50 mM typical bench/tap NF/RO water
    "k_mt_m_s": (1.5e-5, 7.5e-5, "m/s"),             # bench stirred-cell to crossflow flat-sheet range
    "iep": (3.0, 5.0, "pH"),                         # typical polyamide NF/RO IEP range (fixes P-210!)
    "zeta_mV": (-40.0, -10.0, "mV"),                 # typical polyamide NF/RO pH-7 zeta range (fixes P-210!)
}

# Physical regime thresholds (100% aligned with router.py & EQUATION_SEQUENCE.md, fixes P-214 & P-234)
RE_LAMINAR_MAX = 2100.0
I_OSMOTIC_GATE_MOL_M3 = 5.0       # N2: van 't Hoff background osmotic pressure threshold (5 mM)
I_DAVIES_MIN_MOL_M3 = 20.0        # N20: Davies activity correction lower gate (20 mM)
I_DAVIES_MAX_MOL_M3 = 500.0       # N20: Davies upper validity limit (0.5 M)
I_IMAGE_MAX_MOL_M3 = 10.0         # N16: Yaroshchuk image-force low-salinity gate (10 mM)
ASPHERICITY_ORIENTATION_MIN = 1.25 # N8: aligned with fluid_solute.effective_entry_radius (P-016)
LAMBDA_PSD_HI = 1.20              # N7 / R7: aligned with router.py (1.20, fixes P-214)
LAMBDA_RO_SD_MAX = 0.80           # R1: aligned with router.py & EQUATION_SEQUENCE.md (0.80, fixes P-214)
ZBAR_CHARGED_MIN = 0.10           # R3: electrostatic charge threshold
ZRMS_BORN_MIN = 0.30              # N15: Born dielectric solvation gate (includes zwitterions!)
FZW_ZWITTERION_MIN = 0.50         # R5: zwitterion dominance threshold
XI_DEBYE_MIN = 0.10               # R3: electrical double-layer screening ratio lambda_D / r_p
LOGD_SORPTION_MIN = 2.0           # R4: hydrophobic sorption threshold
TAU_SORPTION_MAX = 5.0            # R4: pre-saturation breakthrough window (t / t_bt < 5)
CP_PE_MIN = 0.02                  # Stage 7: J_w / k_mt below 0.02 -> CP < 2% (negligible)
COMPACTION_P_MIN_PA = 2.0 * BAR_TO_PA  # Stage 3.1: mechanical compaction gate (> 2 bar)


# ============================================================================== STAGE 0
def gate_stage0_identity_and_bounds(s: PhysicalState) -> GateDecision:
    """G0: Verify chemical identity, driving force presence, and hard operating bounds (fixes P-213)."""
    if not s.identity_valid:
        return GateDecision(
            eq_id="G0.1", stage=0, name="Chemical Identity & Operating Bounds",
            status=GateStatus.ABSTAIN,
            reason="SMILES failed RDKit parse or MW consistency check; refusing to predict.",
            missing_inputs=("valid_smiles",),
        )
    if not (s.pressure_pa.is_known or s.flux_measured_m_s.is_known):
        return GateDecision(
            eq_id="G0.3", stage=0, name="Driving Force Check",
            status=GateStatus.ABSTAIN,
            reason="Neither transmembrane pressure (Delta P) nor permeate flux (J_w) is known.",
            missing_inputs=("pressure_pa", "flux_measured_m_s"),
        )
    for attr, (lo, hi, unit) in OPERATING_BOUNDS.items():
        q = getattr(s, attr)
        if q.is_known and not (lo <= float(q.value) <= hi):
            return GateDecision(
                eq_id="G0.2", stage=0, name=f"Operating Bound ({attr})",
                status=GateStatus.ABSTAIN,
                reason=f"{attr}={q.value} {unit} violates hard operating range [{lo}, {hi}] {unit}.",
            )
    if not s.ph.is_known:
        return GateDecision(
            eq_id="G0.2", stage=0, name="Feed pH Check",
            status=GateStatus.ABSTAIN,
            reason="Feed pH is missing; solute speciation and membrane charge cannot be established.",
            missing_inputs=("ph",),
        )
    return GateDecision(
        eq_id="G0", stage=0, name="Identity & Operating Bounds",
        status=GateStatus.ACTIVE_EXACT,
        reason="Identity valid, driving force present, all known operating inputs within physical bounds.",
    )


# ============================================================================== STAGE 1
def gate_temperature_hub(s: PhysicalState) -> GateDecision:
    """G1.1: Arrhenius viscosity mu(T), density rho(T,S), Stokes-Einstein D(T), smooth ASTM TCF A(T) (fixes P-230)."""
    if s.temperature_k.is_known:
        T = float(s.temperature_k.value)
        branch = "ASTM_TCF_warm" if T >= T_REF_K else "ASTM_TCF_cold"
        return GateDecision(
            eq_id="G1.1", stage=1, name="Temperature Hub (mu, rho, D, A)",
            status=GateStatus.ACTIVE_EXACT,
            selected_equation=branch,
            reason=f"T={T:.2f} K ({s.temperature_k.status.value}) -> running Arrhenius mu(T), Stokes-Einstein D(T), and {branch}.",
            diagnostics={"T_K": T},
        )
    lo, hi, unit = ADMISSIBLE_UNMEASURED_RANGES["temperature_k"]
    mid = 0.5 * (lo + hi)
    return GateDecision(
        eq_id="G1.1", stage=1, name="Temperature Hub (mu, rho, D, A)",
        status=GateStatus.INTERVAL_BOUNDED,
        selected_equation="ambient_interval_propagated",
        reason=f"Temperature unmeasured -> evaluating ambient midpoint {mid:.2f} K and propagating [{lo}, {hi}] K.",
        missing_inputs=("temperature_k",),
        admissible_range=("temperature_k", lo, hi, unit),
    )


def gate_bulk_diffusivity(s: PhysicalState) -> GateDecision:
    """G1.2: Known bulk diffusivity (with Hayduk-Laudie guard) vs Hayduk-Laudie correlation (fixes P-224)."""
    if s.d_bulk_25_m2_s.is_known:
        d_val = float(s.d_bulk_25_m2_s.value)
        # Run actual Hayduk-Laudie consistency check when molar_volume is known and organic!
        if (not s.is_inorganic) and s.molar_volume_cm3_mol.is_known:
            d_hl = hayduk_laudie_d25_m2_s(float(s.molar_volume_cm3_mol.value))
            if math.isfinite(d_hl) and d_hl > 0.0:
                ratio = d_val / d_hl
                if not (0.50 <= ratio <= 1.75 and d_val <= 2.2e-9):
                    return GateDecision(
                        eq_id="G1.2", stage=1, name="Bulk Diffusivity D_inf",
                        status=GateStatus.FALLBACK,
                        selected_equation="EQ-1.3_hayduk_laudie",
                        reason=(
                            f"Supplied D_25={d_val:.2e} m^2/s failed Hayduk-Laudie guard "
                            f"(ratio={ratio:.2f} vs D_HL={d_hl:.2e}) -> falling back to Hayduk-Laudie."
                        ),
                    )
        return GateDecision(
            eq_id="G1.2", stage=1, name="Bulk Diffusivity D_inf",
            status=GateStatus.ACTIVE_EXACT,
            selected_equation="known_D_25_stokes_einstein_scaled",
            reason=f"D_25={d_val:.2e} m^2/s ({s.d_bulk_25_m2_s.status.value}) passes physical diffusivity guard.",
        )
    missing = ["d_bulk_25_m2_s"]
    if not s.molar_volume_cm3_mol.is_known:
        missing.append("molar_volume_cm3_mol")
        if not s.mw_g_mol.is_known:
            missing.append("mw_g_mol")
    return GateDecision(
        eq_id="G1.2", stage=1, name="Bulk Diffusivity D_inf",
        status=GateStatus.FALLBACK,
        selected_equation="EQ-1.3_hayduk_laudie",
        reason="Bulk D_inf absent -> falling back to Hayduk-Laudie correlation from LeBas molar volume V_b.",
        missing_inputs=tuple(missing),
    )


def gate_orientation_radius(s: PhysicalState, asphericity: float | None) -> GateDecision:
    """G1.3: Non-spherical molecular orientation width correction (N8, aligned with P-016)."""
    if (not s.is_inorganic) and s.r_min_proj_m.is_known and asphericity is not None and asphericity > ASPHERICITY_ORIENTATION_MIN:
        return GateDecision(
            eq_id="G1.3", stage=1, name="Elongated Solute Orientation Entry (N8)",
            status=GateStatus.ACTIVE_EXACT,
            selected_equation="EQ-1.4_orientation_blended_width",
            reason=f"Asphericity {asphericity:.2f} > {ASPHERICITY_ORIENTATION_MIN} with min projection -> blending entry radius toward r_width.",
            diagnostics={"asphericity": round(asphericity, 3)},
        )
    return GateDecision(
        eq_id="G1.3", stage=1, name="Elongated Solute Orientation Entry (N8)",
        status=GateStatus.INACTIVE,
        selected_equation="spherical_stokes_radius",
        reason=f"Solute spherical (asphericity <= {ASPHERICITY_ORIENTATION_MIN}) or inorganic/no projection -> Stokes radius applies.",
    )


def gate_pfas_micellisation(s: PhysicalState) -> GateDecision:
    """G1.4: PFAS pre-micellar & micellisation check above 0.1 * CMC (N29-N30, fixes P-222)."""
    if not s.is_pfas or s.pfas_n_cf2 < 3:
        return GateDecision(
            eq_id="G1.4", stage=1, name="PFAS Micellisation (N30)",
            status=GateStatus.INACTIVE,
            reason="Non-PFAS or ultrashort fluorinated solute (n_CF2 < 3) -> surfactant micellisation does not apply.",
        )
    if not s.feed_conc_mol_m3.is_known:
        return GateDecision(
            eq_id="G1.4", stage=1, name="PFAS Micellisation (N30)",
            status=GateStatus.FALLBACK,
            selected_equation="trace_monomeric_assumption",
            reason="PFAS feed concentration unrecorded -> fallback to trace monomeric regime (f_mono=1; verify c_f << 0.1*CMC).",
            missing_inputs=("feed_conc_mol_m3",),
        )
    cmc = 10.0 ** (4.5 - 0.45 * float(s.pfas_n_cf2))
    cf = float(s.feed_conc_mol_m3.value)
    if cf > 0.1 * cmc:
        return GateDecision(
            eq_id="G1.4", stage=1, name="PFAS Micellisation (N30)",
            status=GateStatus.ACTIVE_EXACT,
            selected_equation="EQ-1.4b_tanford_micelle_blend",
            reason=f"PFAS c_f={cf:.3e} > 0.1*CMC ({0.1*cmc:.3e} mol/m^3) -> activating continuous pre-micellar/Tanford micelle blend.",
            diagnostics={"c_f": cf, "cmc": cmc},
        )
    return GateDecision(
        eq_id="G1.4", stage=1, name="PFAS Micellisation (N30)",
        status=GateStatus.INACTIVE,
        reason=f"PFAS trace concentration c_f={cf:.2e} <= 0.1*CMC ({0.1*cmc:.2e} mol/m^3) -> monomeric (f_mono=1).",
    )


# ============================================================================== STAGE 2
def gate_davies_pka(s: PhysicalState, effective_i_mol_m3: float | None = None) -> GateDecision:
    """G2.1: Davies ionic-strength activity correction to pKa (N20, fixes P-216 & P-226)."""
    if not (s.pka1.is_known or s.pka2.is_known):
        return GateDecision(
            eq_id="G2.1", stage=2, name="Davies Activity pKa Correction (N20)",
            status=GateStatus.INACTIVE,
            reason="No pKa values supplied -> activity correction to pKa not applicable.",
        )
    if s.ionic_strength_mol_m3.is_measured:
        I = float(s.ionic_strength_mol_m3.value)
    elif effective_i_mol_m3 is not None:
        I = float(effective_i_mol_m3)
    else:
        return GateDecision(
            eq_id="G2.1", stage=2, name="Davies Activity pKa Correction (N20)",
            status=GateStatus.FALLBACK,
            selected_equation="ideal_dilute_pka",
            reason="Background ionic strength I unmeasured -> skipping Davies activity shift (ideal pKa).",
            missing_inputs=("ionic_strength_mol_m3",),
        )
    if I <= I_DAVIES_MIN_MOL_M3:
        return GateDecision(
            eq_id="G2.1", stage=2, name="Davies Activity pKa Correction (N20)",
            status=GateStatus.INACTIVE,
            reason=f"I={I:.2f} mM <= {I_DAVIES_MIN_MOL_M3} mM -> dilute limit, Davies shift negligible.",
        )
    if I > I_DAVIES_MAX_MOL_M3:
        return GateDecision(
            eq_id="G2.1", stage=2, name="Davies Activity pKa Correction (N20)",
            status=GateStatus.FALLBACK,
            selected_equation="davies_clamped_0.5M",
            reason=f"I={I:.1f} mM > 500 mM exceeds Davies validity limit -> clamping activity correction at 0.5 M.",
        )
    return GateDecision(
        eq_id="G2.1", stage=2, name="Davies Activity pKa Correction (N20)",
        status=GateStatus.ACTIVE_EXACT if s.ionic_strength_mol_m3.is_measured else GateStatus.INTERVAL_BOUNDED,
        selected_equation="EQ-2.1_davies_pka",
        reason=f"I={I:.1f} mM in (20, 500] mM -> applying Davies activity-corrected pKa.",
    )


def gate_speciation(s: PhysicalState) -> GateDecision:
    """G2.2: Multiprotic/Monoprotic Henderson-Hasselbalch speciation (N18-N19, fixes P-226)."""
    if s.pka1.is_known and s.pka2.is_known:
        return GateDecision(
            eq_id="G2.2", stage=2, name="Solute Speciation (N18-N19)",
            status=GateStatus.ACTIVE_EXACT,
            selected_equation="EQ-2.2a_multiprotic_hh_with_zwitterion",
            reason=f"pH={s.ph.value:.2f}, pKa1={s.pka1.value:.2f}, pKa2={s.pka2.value:.2f} (class={s.acid_base_type}) -> full diprotic/amphoteric HH.",
        )
    if s.pka1.is_known or s.pka2.is_known:
        p_val = float(s.pka1.value) if s.pka1.is_known else float(s.pka2.value)
        miss = ("pka2",) if s.pka1.is_known else ("pka1",)
        return GateDecision(
            eq_id="G2.2", stage=2, name="Solute Speciation (N18-N19)",
            status=GateStatus.FALLBACK,
            selected_equation="EQ-2.2b_monoprotic_hh",
            reason=f"Single pKa={p_val:.2f} known (class={s.acid_base_type}) -> monoprotic Henderson-Hasselbalch.",
            missing_inputs=miss,
        )
    missing = ["pka1", "pka2"]
    if not s.reported_charge.is_known:
        missing.append("reported_charge")
    return GateDecision(
        eq_id="G2.2", stage=2, name="Solute Speciation (N18-N19)",
        status=GateStatus.FALLBACK,
        selected_equation="reported_or_neutral_charge",
        reason="No pKa supplied -> treating solute using formal/reported charge (no pH speciation shift).",
        missing_inputs=tuple(missing),
    )


def gate_debye_length(s: PhysicalState, abs_z_bar: float, z_rms: float) -> GateDecision:
    """G2.4: Background Debye screening length lambda_D (N17 — NEVER trace C_feed!; fixes P-215)."""
    if abs_z_bar < ZBAR_CHARGED_MIN and z_rms < ZRMS_BORN_MIN:
        return GateDecision(
            eq_id="G2.4", stage=2, name="Debye Screening Length (N17)",
            status=GateStatus.INACTIVE,
            reason=f"Neutral solute (|z_bar|={abs_z_bar:.2f}, z_rms={z_rms:.2f}) -> electrical double-layer screening inactive.",
        )
    if s.ionic_strength_mol_m3.is_measured:
        return GateDecision(
            eq_id="G2.4", stage=2, name="Debye Screening Length (N17)",
            status=GateStatus.ACTIVE_EXACT,
            selected_equation="EQ-2.4_debye_from_measured_I",
            reason=f"Charged/zwitterionic solute with measured background I={s.ionic_strength_mol_m3.value:.2f} mM -> exact Debye length.",
        )
    lo, hi, unit = ADMISSIBLE_UNMEASURED_RANGES["ionic_strength_mol_m3"]
    return GateDecision(
        eq_id="G2.4", stage=2, name="Debye Screening Length (N17)",
        status=GateStatus.INTERVAL_BOUNDED,
        selected_equation="EQ-2.4_debye_interval_propagated",
        reason=(
            f"Solute (|z_bar|={abs_z_bar:.2f}, z_rms={z_rms:.2f}) requires electrostatic/image screening, "
            f"but background I is UNMEASURED -> propagating admissible range I in [{lo}, {hi}] mM."
        ),
        missing_inputs=("ionic_strength_mol_m3",),
        admissible_range=("ionic_strength_mol_m3", lo, hi, unit),
    )


# ============================================================================== STAGE 3
def gate_compaction(s: PhysicalState) -> GateDecision:
    """G3.1: Mechanical polymer compaction under transmembrane pressure (Handbook #117)."""
    if s.pressure_pa.is_known and float(s.pressure_pa.value) > COMPACTION_P_MIN_PA:
        p_bar = float(s.pressure_pa.value) / BAR_TO_PA
        return GateDecision(
            eq_id="G3.1", stage=3, name="Mechanical Pore Compaction (#117)",
            status=GateStatus.ACTIVE_EXACT,
            selected_equation="EQ-3.1_hooke_compaction",
            reason=f"Pressure {p_bar:.1f} bar > 2 bar -> applying class-specific mechanical pore compaction strain.",
        )
    return GateDecision(
        eq_id="G3.1", stage=3, name="Mechanical Pore Compaction (#117)",
        status=GateStatus.INACTIVE,
        reason="Low pressure (<= 2 bar) or unrecorded -> pore compaction negligible.",
    )


def gate_membrane_charge(s: PhysicalState, abs_z_bar: float) -> GateDecision:
    """G3.3: pH-dependent amphoteric + Grahame membrane charge density X_d(pH) (fixes P-210!)."""
    if abs_z_bar < ZBAR_CHARGED_MIN:
        return GateDecision(
            eq_id="G3.3", stage=3, name="pH-Dependent Membrane Charge X_d(pH) (N10-N11)",
            status=GateStatus.INACTIVE,
            reason=f"Neutral solute (|z_bar|={abs_z_bar:.2f} < 0.10) -> Donnan membrane charge not needed.",
        )
    missing: list[str] = []
    if not s.iep.is_known:
        missing.append("iep")
    if not s.zeta_mV.is_known:
        missing.append("zeta_mV")
    if not s.ionic_strength_mol_m3.is_measured:
        missing.append("ionic_strength_mol_m3")

    if not missing:
        dph = float(s.ph.value) - float(s.iep.value)
        near_iep = abs(dph) < 1.0
        note = " [WARNING: |pH - IEP| < 1.0, surface charge sign near crossover!]" if near_iep else ""
        return GateDecision(
            eq_id="G3.3", stage=3, name="pH-Dependent Membrane Charge X_d(pH) (N10-N11)",
            status=GateStatus.ACTIVE_EXACT,
            selected_equation="EQ-3.3_amphoteric_grahame_Xd",
            reason=f"pH={s.ph.value:.2f}, IEP={s.iep.value:.2f}, zeta={s.zeta_mV.value:.1f} mV, I={s.ionic_strength_mol_m3.value:.1f} mM -> exact X_d(pH).{note}",
            diagnostics={"delta_ph_iep": round(dph, 2), "near_iep": near_iep},
        )
    # Always attach an admissible range for the primary missing charge input so simulate() NEVER reports false EXACT_POINT! (P-210)
    primary_missing = missing[0]
    lo, hi, unit = ADMISSIBLE_UNMEASURED_RANGES[primary_missing]
    return GateDecision(
        eq_id="G3.3", stage=3, name="pH-Dependent Membrane Charge X_d(pH) (N10-N11)",
        status=GateStatus.INTERVAL_BOUNDED,
        selected_equation="EQ-3.3_amphoteric_grahame_Xd_interval",
        reason=f"Charged solute requires X_d(pH), missing {missing} -> propagating physical uncertainty bounds.",
        missing_inputs=tuple(missing),
        admissible_range=(primary_missing, lo, hi, unit),
    )


def gate_divalent_bridging(s: PhysicalState, abs_z_bar: float) -> GateDecision:
    """G3.4: Divalent cation (Ca2+/Mg2+) surface charge screening & bridging (N31, fixes P-231)."""
    if abs_z_bar < ZBAR_CHARGED_MIN:
        return GateDecision(
            eq_id="G3.4", stage=3, name="Divalent Cation Bridging (N31)",
            status=GateStatus.INACTIVE,
            reason="Neutral solute -> divalent charge bridging does not alter electrostatic exclusion.",
        )
    if not s.divalent_cation_mol_m3.is_measured:
        return GateDecision(
            eq_id="G3.4", stage=3, name="Divalent Cation Bridging (N31)",
            status=GateStatus.FALLBACK,
            selected_equation="zero_divalent_assumption",
            reason="Divalent cation concentration [Ca2+/Mg2+] unrecorded -> assuming zero bridging (verify water hardness).",
            missing_inputs=("divalent_cation_mol_m3",),
        )
    ca = float(s.divalent_cation_mol_m3.value)
    if ca > 0.05:
        return GateDecision(
            eq_id="G3.4", stage=3, name="Divalent Cation Bridging (N31)",
            status=GateStatus.ACTIVE_EXACT,
            selected_equation="EQ-3.4_langmuir_ca_charge_screening",
            reason=f"Measured divalent cations [M2+]={ca:.2f} mM > 0.05 mM -> applying Ca2+/Mg2+ charge screening.",
        )
    return GateDecision(
        eq_id="G3.4", stage=3, name="Divalent Cation Bridging (N31)",
        status=GateStatus.INACTIVE,
        reason=f"Measured [M2+]={ca:.3f} mM <= 0.05 mM -> bridging correction negligible.",
    )


def gate_confined_dielectric(s: PhysicalState, z_rms: float, r_p_m: float) -> GateDecision:
    """G3.5: Bowen-Welfoot confined pore water permittivity eps_p (N15, aligned with P-223)."""
    if z_rms < ZRMS_BORN_MIN:
        return GateDecision(
            eq_id="G3.5", stage=3, name="Confined Pore Dielectric eps_p (N15)",
            status=GateStatus.INACTIVE,
            reason=f"z_rms={z_rms:.2f} < {ZRMS_BORN_MIN} -> Born dielectric exclusion inactive.",
        )
    if r_p_m >= 1.5e-9:
        return GateDecision(
            eq_id="G3.5", stage=3, name="Confined Pore Dielectric eps_p (N15)",
            status=GateStatus.INACTIVE,
            reason=f"Large pore r_p={r_p_m*1e9:.2f} nm >= 1.5 nm -> pore water approaches bulk permittivity.",
        )
    return GateDecision(
        eq_id="G3.5", stage=3, name="Confined Pore Dielectric eps_p (N15)",
        status=GateStatus.ACTIVE_EXACT,
        selected_equation="EQ-3.5_bowen_welfoot_eps_p",
        reason=f"z_rms={z_rms:.2f} >= 0.30 in nanopore r_p={r_p_m*1e9:.3f} nm -> computing Bowen-Welfoot eps_p(T).",
    )


# ============================================================================== STAGE 4
def gate_sherwood_mass_transfer(s: PhysicalState, mu_pa_s: float, rho_kg_m3: float) -> GateDecision:
    """G4.1: Condition-selected Sherwood correlation by hydrodynamics & cell geometry (fixes P-225)."""
    lo, hi, unit = ADMISSIBLE_UNMEASURED_RANGES["k_mt_m_s"]
    if s.cell_type == "dead_end":
        if s.stirrer_rpm.is_measured and float(s.stirrer_rpm.value) > 0.0:
            rpm = float(s.stirrer_rpm.value)
            return GateDecision(
                eq_id="G4.1", stage=4, name="Sherwood Mass Transfer k_mt (N4)",
                status=GateStatus.ACTIVE_EXACT,
                selected_equation="EQ-4.1c_smith_colton_stirred",
                reason=f"Dead-end stirred cell with measured {rpm:.0f} rpm -> Smith-Colton Sh.",
            )
        return GateDecision(
            eq_id="G4.1", stage=4, name="Sherwood Mass Transfer k_mt (N4)",
            status=GateStatus.INTERVAL_BOUNDED,
            selected_equation="k_mt_admissible_bench_interval",
            reason=f"Dead-end cell stirrer_rpm UNMEASURED -> propagating k_mt in [{lo:.1e}, {hi:.1e}] m/s.",
            missing_inputs=("stirrer_rpm",),
            admissible_range=("k_mt_m_s", lo, hi, unit),
        )

    if s.crossflow_u_m_s.is_measured:
        u = float(s.crossflow_u_m_s.value)
        if not (0.0 < u <= 2.5):
            return GateDecision(
                eq_id="G4.1", stage=4, name="Sherwood Mass Transfer k_mt (N4)",
                status=GateStatus.INTERVAL_BOUNDED,
                selected_equation="k_mt_admissible_bench_interval",
                reason=f"Crossflow u={u:.3f} m/s outside bench crossflow range (0, 2.5] m/s -> propagating k_mt interval.",
                missing_inputs=("crossflow_u_m_s",),
                admissible_range=("k_mt_m_s", lo, hi, unit),
            )
        if s.cell_type == "spacer_spiral":
            re = rho_kg_m3 * u * 1.0e-3 / mu_pa_s
            return GateDecision(
                eq_id="G4.1", stage=4, name="Sherwood Mass Transfer k_mt (N4)",
                status=GateStatus.ACTIVE_EXACT,
                selected_equation="EQ-4.1b_schock_miquel_spacer",
                reason=f"Spacer/spiral module with measured u={u:.3f} m/s (Re={re:.0f}) -> Schock-Miquel Sh.",
                diagnostics={"Re": round(re, 1)},
            )
        re = rho_kg_m3 * u * 1.5e-3 / mu_pa_s
        if re < RE_LAMINAR_MAX:
            return GateDecision(
                eq_id="G4.1", stage=4, name="Sherwood Mass Transfer k_mt (N4)",
                status=GateStatus.ACTIVE_EXACT,
                selected_equation="EQ-4.1a_leveque_laminar",
                reason=f"Measured crossflow u={u:.3f} m/s -> laminar Re={re:.0f} < 2100 -> Leveque Sh.",
                diagnostics={"Re": round(re, 1)},
            )
        return GateDecision(
            eq_id="G4.1", stage=4, name="Sherwood Mass Transfer k_mt (N4)",
            status=GateStatus.ACTIVE_EXACT,
            selected_equation="EQ-4.1d_dittus_boelter_turbulent",
            reason=f"Measured crossflow u={u:.3f} m/s -> transitional/turbulent Re={re:.0f} >= 2100 -> Dittus-Boelter Sh.",
            diagnostics={"Re": round(re, 1)},
        )

    return GateDecision(
        eq_id="G4.1", stage=4, name="Sherwood Mass Transfer k_mt (N4)",
        status=GateStatus.INTERVAL_BOUNDED,
        selected_equation="k_mt_admissible_bench_interval",
        reason=(
            f"Hydrodynamics (crossflow u) UNMEASURED (cell_type={s.cell_type}) -> "
            f"propagating bench mass-transfer range k_mt in [{lo:.1e}, {hi:.1e}] m/s instead of guessing u."
        ),
        missing_inputs=("crossflow_u_m_s",),
        admissible_range=("k_mt_m_s", lo, hi, unit),
    )


def gate_osmotic_pressure(s: PhysicalState, effective_i_mol_m3: float | None = None) -> GateDecision:
    """G4.2: Background electrolyte van 't Hoff osmotic pressure (N2, fixes P-216)."""
    if s.ionic_strength_mol_m3.is_measured:
        I = float(s.ionic_strength_mol_m3.value)
    elif effective_i_mol_m3 is not None:
        I = float(effective_i_mol_m3)
    else:
        return GateDecision(
            eq_id="G4.2", stage=4, name="Background Osmotic Pressure (N2)",
            status=GateStatus.INACTIVE,
            reason="Background electrolyte I unmeasured -> skipping osmotic back-pressure.",
            missing_inputs=("ionic_strength_mol_m3",),
        )
    if I > I_OSMOTIC_GATE_MOL_M3:
        return GateDecision(
            eq_id="G4.2", stage=4, name="Background Osmotic Pressure (N2)",
            status=GateStatus.ACTIVE_EXACT if s.ionic_strength_mol_m3.is_measured else GateStatus.INTERVAL_BOUNDED,
            selected_equation="EQ-4.2_vant_hoff_background_pi",
            reason=f"I={I:.1f} mM > {I_OSMOTIC_GATE_MOL_M3} mM -> coupling van 't Hoff osmotic pressure into flux loop.",
        )
    return GateDecision(
        eq_id="G4.2", stage=4, name="Background Osmotic Pressure (N2)",
        status=GateStatus.INACTIVE,
        reason=f"I={I:.2f} mM <= {I_OSMOTIC_GATE_MOL_M3} mM -> background osmotic pressure negligible (<0.25 bar).",
    )


def gate_water_flux(s: PhysicalState) -> GateDecision:
    """G4.3: Direct known flux vs coupled Darcy-CP-osmotic Picard solver (N1, fixes P-211 & P-234)."""
    if s.flux_measured_m_s.is_known:
        j_lmh = float(s.flux_measured_m_s.value) * 3.6e6
        return GateDecision(
            eq_id="G4.3", stage=4, name="Solvent Water Flux J_w (N1)",
            status=GateStatus.ACTIVE_EXACT if s.flux_measured_m_s.is_measured else GateStatus.FALLBACK,
            selected_equation="EQ-4.3a_direct_measured_flux",
            reason=f"Water flux known (J_w={j_lmh:.1f} LMH, {s.flux_measured_m_s.status.value}) -> bypassing Darcy estimate.",
        )
    if s.a_pwp_25_m_pa_s.is_known and s.pressure_pa.is_known:
        a_lmh = float(s.a_pwp_25_m_pa_s.value) / LMH_PER_BAR_TO_SI
        return GateDecision(
            eq_id="G4.3", stage=4, name="Solvent Water Flux J_w (N1)",
            status=GateStatus.ACTIVE_EXACT if s.a_pwp_25_m_pa_s.is_measured else GateStatus.FALLBACK,
            selected_equation="EQ-4.3b_coupled_darcy_picard_loop",
            reason=f"Flux unmeasured; solving coupled Picard loop with A={a_lmh:.1f} LMH/bar ({s.a_pwp_25_m_pa_s.status.value}) & P={s.pressure_pa.value/BAR_TO_PA:.1f} bar.",
        )
    return GateDecision(
        eq_id="G4.3", stage=4, name="Solvent Water Flux J_w (N1)",
        status=GateStatus.ABSTAIN,
        reason="Cannot compute water flux: neither known J_w nor (A, Delta P) available.",
        missing_inputs=("flux_measured_m_s", "a_pwp_25_m_pa_s", "pressure_pa"),
    )


# ============================================================================== STAGE 5 & 6
def gate_transport_regime(
    s: PhysicalState,
    *,
    lam: float,
    xi: float | None,
    abs_z_bar: float,
    z_rms: float,
    f_zw: float,
    r_p_m: float,
    effective_i_mol_m3: float | None = None,
) -> dict[str, GateDecision]:
    """G5/G6: Explicit theoretical gates for EVERY Stage 6 transport & partitioning mechanism (P-214, P-216, P-223)."""
    decisions: dict[str, GateDecision] = {}

    # 1. Dense RO Solution-Diffusion (R1: RO + neutral + lam < 0.80 + non-PFAS)
    is_r1 = s.membrane_class == "RO" and abs_z_bar < ZBAR_CHARGED_MIN and lam < LAMBDA_RO_SD_MAX and not s.is_pfas
    if is_r1:
        has_ab = all(getattr(s, f"abraham_{k}").is_known for k in ("E", "S", "A", "B", "V"))
        decisions["G6.1_dense_sd"] = GateDecision(
            eq_id="G6.1", stage=6, name="Dense RO Solution-Diffusion (R1)",
            status=GateStatus.ACTIVE_EXACT if has_ab else GateStatus.FALLBACK,
            selected_equation="EQ-6A_sd_abraham_lser" if has_ab else "EQ-6A_sd_logD_fallback",
            reason=(
                f"RO + neutral (|z|={abs_z_bar:.2f}) + lambda={lam:.2f} < {LAMBDA_RO_SD_MAX} -> "
                + ("Solution-Diffusion with Abraham LSER K_m." if has_ab else "Solution-Diffusion with logD fallback K_m.")
            ),
        )
    else:
        decisions["G6.1_dense_sd"] = GateDecision(
            eq_id="G6.1", stage=6, name="Dense RO Solution-Diffusion (R1)",
            status=GateStatus.INACTIVE,
            reason=f"Not neutral small-solute dense RO (class={s.membrane_class}, |z|={abs_z_bar:.2f}, lam={lam:.2f}).",
        )

    # 2. Steric Hindrance & Continuous Log-Normal PSD (N5-N7, mutually exclusive with R1, fixes P-214 & P-218!)
    if is_r1:
        decisions["G6.2_steric_psd"] = GateDecision(
            eq_id="G6.2", stage=6, name="Steric Hindrance & PSD (N5-N7)",
            status=GateStatus.INACTIVE,
            reason="Dense RO Solution-Diffusion (R1) governs; nanopore steric PSD inactive.",
        )
    elif lam > LAMBDA_PSD_HI and abs_z_bar < ZBAR_CHARGED_MIN and not s.is_pfas:
        decisions["G6.2_steric_psd"] = GateDecision(
            eq_id="G6.2", stage=6, name="Steric Hindrance & PSD (N5-N7)",
            status=GateStatus.FALLBACK,
            selected_equation="EQ-6D_sieve_limited_defect_floor_R7",
            reason=f"Neutral non-PFAS lambda={lam:.2f} > {LAMBDA_PSD_HI} -> sieve exclusion complete; defect leakage floor (R7).",
        )
    else:
        decisions["G6.2_steric_psd"] = GateDecision(
            eq_id="G6.2", stage=6, name="Steric Hindrance & PSD (N5-N7)",
            status=GateStatus.ACTIVE_EXACT,
            selected_equation="EQ-6B_dechadilok_deen_lognormal_psd",
            reason=f"lambda={lam:.2f} -> integrating Dechadilok-Deen over Hagen-Poiseuille r^4 log-normal PSD (N7).",
        )

    # 3. Two-Interface Donnan Partitioning (N12)
    if abs_z_bar >= ZBAR_CHARGED_MIN and f_zw <= FZW_ZWITTERION_MIN:
        if not s.ionic_strength_mol_m3.is_measured and xi is None:
            decisions["G6.3_donnan"] = GateDecision(
                eq_id="G6.3", stage=6, name="Two-Interface Donnan Partition (N12)",
                status=GateStatus.INTERVAL_BOUNDED,
                selected_equation="EQ-6C.1_two_interface_donnan_interval",
                reason=f"|z_bar|={abs_z_bar:.2f} >= 0.10 requires Donnan, but I is unmeasured -> evaluated across I bounds.",
                missing_inputs=("ionic_strength_mol_m3",),
            )
        elif xi is not None and xi > XI_DEBYE_MIN:
            decisions["G6.3_donnan"] = GateDecision(
                eq_id="G6.3", stage=6, name="Two-Interface Donnan Partition (N12)",
                status=GateStatus.ACTIVE_EXACT if s.ionic_strength_mol_m3.is_measured else GateStatus.INTERVAL_BOUNDED,
                selected_equation="EQ-6C.1_two_interface_donnan",
                reason=f"|z_bar|={abs_z_bar:.2f} >= 0.10 & Debye overlap xi={xi:.2f} > 0.10 -> Donnan active.",
            )
        else:
            xi_str = f"{xi:.3f}" if xi is not None else "n/a"
            decisions["G6.3_donnan"] = GateDecision(
                eq_id="G6.3", stage=6, name="Two-Interface Donnan Partition (N12)",
                status=GateStatus.INACTIVE,
                reason=f"High-salinity electrostatic screening (xi={xi_str} <= 0.10) -> Donnan screened out.",
            )
    else:
        why = f"Zwitterion (f_zw={f_zw:.2f} > 0.5)" if f_zw > FZW_ZWITTERION_MIN else f"Neutral (|z_bar|={abs_z_bar:.2f} < 0.10)"
        decisions["G6.3_donnan"] = GateDecision(
            eq_id="G6.3", stage=6, name="Two-Interface Donnan Partition (N12)",
            status=GateStatus.INACTIVE,
            reason=f"{why} -> net-charge Donnan exclusion inactive.",
        )

    # 4. Born Dielectric Exclusion (N15 — evaluated on compacted r_p_m consistent with G3.5!, fixes P-223)
    if z_rms >= ZRMS_BORN_MIN and r_p_m < 1.5e-9:
        decisions["G6.4_born"] = GateDecision(
            eq_id="G6.4", stage=6, name="Born Dielectric Exclusion (N15)",
            status=GateStatus.ACTIVE_EXACT,
            selected_equation="EQ-6C.2_born_on_z_rms",
            reason=f"z_rms={z_rms:.2f} >= 0.30 (f_zw={f_zw:.2f}) in nanopore r_p={r_p_m*1e9:.3f} nm -> Born solvation barrier active.",
        )
    else:
        decisions["G6.4_born"] = GateDecision(
            eq_id="G6.4", stage=6, name="Born Dielectric Exclusion (N15)",
            status=GateStatus.INACTIVE,
            reason=f"z_rms={z_rms:.2f} < 0.30 or large pore -> Born dielectric exclusion inactive.",
        )

    # 5. Yaroshchuk Image-Force Exclusion (N16 — activates inside [1, 50] mM box corners too!, fixes P-215 & P-216)
    i_check = float(s.ionic_strength_mol_m3.value) if s.ionic_strength_mol_m3.is_measured else effective_i_mol_m3
    if z_rms >= ZRMS_BORN_MIN and i_check is not None and i_check < I_IMAGE_MAX_MOL_M3:
        decisions["G6.5_image_force"] = GateDecision(
            eq_id="G6.5", stage=6, name="Yaroshchuk Image-Force Exclusion (N16)",
            status=GateStatus.ACTIVE_EXACT if s.ionic_strength_mol_m3.is_measured else GateStatus.INTERVAL_BOUNDED,
            selected_equation="EQ-6C.3_yaroshchuk_image_force",
            reason=f"z_rms={z_rms:.2f} >= 0.30 & low salinity I={i_check:.2f} mM < 10 mM -> image-force active.",
        )
    else:
        decisions["G6.5_image_force"] = GateDecision(
            eq_id="G6.5", stage=6, name="Yaroshchuk Image-Force Exclusion (N16)",
            status=GateStatus.INACTIVE,
            reason="Either neutral solute or I >= 10 mM (screened) -> image-force inactive.",
        )

    return decisions


# ============================================================================== STAGE 7 & 8
def gate_film_cp(j_w_m_s: float, k_mt_m_s: float, k_mt_is_interval: bool) -> GateDecision:
    """G7.1: Film-theory concentration polarization R_int -> R_obs (N3, fixes P-231)."""
    pe_cp = j_w_m_s / max(k_mt_m_s, 1.0e-6)
    if pe_cp <= CP_PE_MIN:
        return GateDecision(
            eq_id="G7.1", stage=7, name="Film-Theory CP Correction (N3)",
            status=GateStatus.INACTIVE,
            reason=f"J_w/k_mt={pe_cp:.4f} <= {CP_PE_MIN} -> concentration polarization negligible (<2%).",
        )
    if k_mt_is_interval:
        return GateDecision(
            eq_id="G7.1", stage=7, name="Film-Theory CP Correction (N3)",
            status=GateStatus.INTERVAL_BOUNDED,
            selected_equation="EQ-7_film_theory_R_obs_interval",
            reason=f"Film-theory CP active (nominal J_w/k_mt={pe_cp:.2f}), k_mt unmeasured -> propagating CP interval.",
        )
    return GateDecision(
        eq_id="G7.1", stage=7, name="Film-Theory CP Correction (N3)",
        status=GateStatus.ACTIVE_EXACT,
        selected_equation="EQ-7_film_theory_R_obs",
        reason=f"Measured hydrodynamics give J_w/k_mt={pe_cp:.3f} (CP modulus={math.exp(min(pe_cp, 10)):.2f}) -> exact R_obs.",
    )


def gate_transient_sorption(
    s: PhysicalState,
    *,
    abs_z_bar: float,
    log_d_ph: float,
    tau_bt: float | None,
) -> GateDecision:
    """G8.1: Transient hydrophobic Langmuir sorption breakthrough (R4, N26-N28, fixes P-209 & P-231)."""
    if abs_z_bar >= 0.30 or log_d_ph <= LOGD_SORPTION_MIN:
        return GateDecision(
            eq_id="G8.1", stage=8, name="Transient Hydrophobic Sorption (R4, N26-N28)",
            status=GateStatus.INACTIVE,
            reason=f"Solute charged (|z|={abs_z_bar:.2f}) or hydrophilic (logD={log_d_ph:.2f} <= 2.0) -> steady-state rejection applies.",
        )
    if not s.meas_time_s.is_measured:
        return GateDecision(
            eq_id="G8.1", stage=8, name="Transient Hydrophobic Sorption (R4, N26-N28)",
            status=GateStatus.FALLBACK,
            selected_equation="steady_state_R_obs",
            reason="Hydrophobic neutral solute (logD > 2.0) but filtration duration t_meas unrecorded -> reporting steady-state R_obs.",
            missing_inputs=("meas_time_s",),
        )
    if tau_bt is None or not math.isfinite(tau_bt):
        # Prevents TypeError: NoneType.__format__ when feed_conc_mol_m3 is missing! (fixes P-209!)
        return GateDecision(
            eq_id="G8.1", stage=8, name="Transient Hydrophobic Sorption (R4, N26-N28)",
            status=GateStatus.FALLBACK,
            selected_equation="steady_state_R_obs",
            reason="Hydrophobic neutral solute with t_meas recorded, but feed_conc_mol_m3 missing -> reporting steady-state R_obs.",
            missing_inputs=("feed_conc_mol_m3",),
        )
    if tau_bt >= TAU_SORPTION_MAX:
        return GateDecision(
            eq_id="G8.1", stage=8, name="Transient Hydrophobic Sorption (R4, N26-N28)",
            status=GateStatus.INACTIVE,
            reason=f"Filtration reached sorption saturation (tau={tau_bt:.1f} >= 5) -> steady-state R_obs applies.",
        )
    return GateDecision(
        eq_id="G8.1", stage=8, name="Transient Hydrophobic Sorption (R4, N26-N28)",
        status=GateStatus.ACTIVE_EXACT,
        selected_equation="EQ-8_langmuir_breakthrough_R_app",
        reason=f"Hydrophobic neutral (logD={log_d_ph:.2f} > 2.0) in pre-saturation window (tau={tau_bt:.2f} < 5) -> applying transient sorption mass balance.",
    )
