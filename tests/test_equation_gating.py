"""Theoretical Equation Gating Tests — proving zero silent guessing and exact conditional branching."""

import pytest

from heatdraft.constants import BAR_TO_PA, LMH_PER_BAR_TO_SI, LMH_TO_M_S, NM_TO_M
from heatdraft.gating import (
    GatedSequentialSimulator,
    GateStatus,
    PhysicalState,
    Quantity,
)


def _complete_base_state(**overrides) -> PhysicalState:
    """Fully measured physical state (T0) where every empirical condition is explicitly supplied."""
    base = dict(
        row_id="test_1",
        compound_name="Ibuprofen",
        smiles="CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        identity_valid=True,
        membrane_name="NF270",
        membrane_class="loose-NF",
        membrane_material="pip_pa",
        cell_type="crossflow_flat",
        mw_g_mol=Quantity.derived(206.28, "g/mol"),
        molar_volume_cm3_mol=Quantity.derived(220.0, "cm^3/mol"),
        d_bulk_25_m2_s=Quantity.measured(6.0e-10, "m^2/s"),
        log_kow=Quantity.measured(3.97, "log10"),
        pka1=Quantity.measured(4.91, "pKa"),
        reported_charge=Quantity.measured(-1.0, "e"),
        a_pwp_25_m_pa_s=Quantity.measured(12.0 * LMH_PER_BAR_TO_SI, "m/(Pa*s)"),
        rp_m=Quantity.datasheet(0.42 * NM_TO_M, "m"),
        sigma_star=Quantity.datasheet(1.30, "dimless"),
        iep=Quantity.datasheet(3.2, "pH"),
        zeta_mV=Quantity.measured(-30.0, "mV"),
        contact_angle_deg=Quantity.measured(30.0, "deg"),
        ph=Quantity.measured(7.0, "pH"),
        pressure_pa=Quantity.measured(5.0 * BAR_TO_PA, "Pa"),
        temperature_k=Quantity.measured(298.15, "K"),
        crossflow_u_m_s=Quantity.measured(0.35, "m/s"),
        ionic_strength_mol_m3=Quantity.measured(10.0, "mol/m^3"),
        divalent_cation_mol_m3=Quantity.measured(0.0, "mol/m^3"),
        feed_conc_mol_m3=Quantity.measured(1.0e-3, "mol/m^3"),
    )
    base.update(overrides)
    return PhysicalState(**base)


def test_fully_measured_charged_state_yields_exact_point_and_activates_correct_gates():
    sim = GatedSequentialSimulator()
    res = sim.simulate(_complete_base_state())

    assert res.abstained is False
    assert res.epistemic_mode == "EXACT_POINT"
    assert res.rejection_exact_pct is not None
    assert res.missing_uncertainty_pp == {}
    assert res.active_regime == "R3_charged_DSPM_DE"

    by_id = {g.eq_id: g for g in res.gates}
    assert by_id["G1.1"].status == GateStatus.ACTIVE_EXACT          # T measured
    assert by_id["G4.1"].selected_equation == "EQ-4.1a_leveque_laminar"  # Re < 2100
    assert by_id["G4.2"].status == GateStatus.ACTIVE_EXACT          # I = 10 mM > 5 mM
    assert by_id["G6.3"].status == GateStatus.ACTIVE_EXACT          # Donnan active
    assert by_id["G6.4"].status == GateStatus.ACTIVE_EXACT          # Born active
    assert by_id["G6.1"].status == GateStatus.INACTIVE              # Not dense RO neutral
    assert by_id["G3.4"].status == GateStatus.INACTIVE              # Ca2+ = 0 -> bridging inactive


def test_missing_ionic_strength_and_crossflow_never_guesses_point_propagates_interval():
    """Core theoretical rule: unmeasured I and u -> INTERVAL_BOUNDED with per-input pp attribution!"""
    sim = GatedSequentialSimulator()
    s = _complete_base_state(
        ionic_strength_mol_m3=Quantity.missing("mol/m^3"),
        crossflow_u_m_s=Quantity.missing("m/s"),
    )
    res = sim.simulate(s)

    assert res.abstained is False
    assert res.epistemic_mode == "INTERVAL_BOUNDED"
    assert res.rejection_exact_pct is None   # Refuses to pretend it has an exact point!
    lo, hi = res.rejection_interval_pct
    assert hi > lo
    assert "ionic_strength_mol_m3" in res.missing_uncertainty_pp
    assert "k_mt_m_s" in res.missing_uncertainty_pp
    assert res.missing_uncertainty_pp["ionic_strength_mol_m3"] > 0.0


def test_neutral_solute_turns_off_all_electrostatics_and_ignores_missing_ionic_strength():
    """For a neutral solute, missing I MUST NOT trigger Donnan/Debye uncertainty!"""
    sim = GatedSequentialSimulator()
    s = _complete_base_state(
        compound_name="Glucose",
        smiles="OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
        pka1=Quantity.missing("pKa"),
        reported_charge=Quantity.measured(0.0, "e"),
        log_kow=Quantity.measured(-3.2, "log10"),
        ionic_strength_mol_m3=Quantity.missing("mol/m^3"),  # Missing I!
    )
    res = sim.simulate(s)

    assert res.epistemic_mode == "EXACT_POINT"  # Neutral doesn't need I -> STILL EXACT!
    assert res.active_regime == "R2_steric_hindered_NF"
    by_id = {g.eq_id: g for g in res.gates}
    assert by_id["G2.4"].status == GateStatus.INACTIVE
    assert by_id["G3.3"].status == GateStatus.INACTIVE
    assert by_id["G6.3"].status == GateStatus.INACTIVE
    assert by_id["G6.4"].status == GateStatus.INACTIVE


def test_zwitterion_turns_off_donnan_but_keeps_born_dielectric_active():
    """Zwitterion (pKa1=2.2, pKa2=9.1 at pH 6): net z_bar~0 disables Donnan, z_rms~1 keeps Born ON!"""
    sim = GatedSequentialSimulator()
    s = _complete_base_state(
        compound_name="Phenylalanine",
        smiles="N[C@@H](Cc1ccccc1)C(=O)O",
        pka1=Quantity.measured(2.2, "pKa"),
        pka2=Quantity.measured(9.1, "pKa"),
        reported_charge=Quantity.measured(0.0, "e"),
        ph=Quantity.measured(6.0, "pH"),
        log_kow=Quantity.measured(-1.4, "log10"),
    )
    res = sim.simulate(s)

    assert res.active_regime == "R5_zwitterion_Born_ENP"
    by_id = {g.eq_id: g for g in res.gates}
    assert by_id["G6.3"].status == GateStatus.INACTIVE      # Net-charge Donnan OFF
    assert by_id["G6.4"].status == GateStatus.ACTIVE_EXACT  # Born on z_rms ON!


def test_turbulent_crossflow_switches_sherwood_from_leveque_to_dittus_boelter():
    sim = GatedSequentialSimulator()
    # High crossflow u = 2.0 m/s in d_h = 1.5 mm -> Re ~ 3360 >= 2100 -> Dittus-Boelter!
    res = sim.simulate(_complete_base_state(crossflow_u_m_s=Quantity.measured(2.0, "m/s")))
    by_id = {g.eq_id: g for g in res.gates}
    assert by_id["G4.1"].selected_equation == "EQ-4.1d_dittus_boelter_turbulent"


def test_high_divalent_calcium_and_low_salinity_activate_bridging_and_image_force():
    sim = GatedSequentialSimulator()
    res = sim.simulate(
        _complete_base_state(
            ionic_strength_mol_m3=Quantity.measured(4.0, "mol/m^3"),  # < 10 mM -> image force ON, <= 5 mM -> osmotic OFF
            divalent_cation_mol_m3=Quantity.measured(1.5, "mol/m^3"), # > 0.05 mM -> Ca2+ bridging ON
        )
    )
    by_id = {g.eq_id: g for g in res.gates}
    assert by_id["G3.4"].status == GateStatus.ACTIVE_EXACT  # Ca2+ bridging ON
    assert by_id["G4.2"].status == GateStatus.INACTIVE      # I=4 mM <= 5 mM -> osmotic OFF
    assert by_id["G6.5"].status == GateStatus.ACTIVE_EXACT  # I=4 mM < 10 mM -> image force ON


def test_invalid_operating_bounds_or_missing_driving_force_strictly_abstain():
    sim = GatedSequentialSimulator()
    res_bad_ph = sim.simulate(_complete_base_state(ph=Quantity.measured(16.0, "pH")))
    assert res_bad_ph.abstained is True
    assert res_bad_ph.epistemic_mode == "ABSTAIN"

    res_no_drive = sim.simulate(
        _complete_base_state(
            pressure_pa=Quantity.missing("Pa"),
            flux_measured_m_s=Quantity.missing("m/s"),
        )
    )
    assert res_no_drive.abstained is True
    assert res_no_drive.active_regime == "R0_ABSTAIN"
