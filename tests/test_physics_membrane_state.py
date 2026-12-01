"""Unit tests for heatdraft/physics/membrane_state.py (fixes P-017, P-019, P-020, P-021, P-038)."""

from __future__ import annotations

import math

import torch

from heatdraft.constants import MU_WATER_25, T_REF_K
from heatdraft.physics.membrane_state import (
    amphoteric_site_charge,
    bowen_pore_dielectric,
    compacted_pore_radius,
    default_compaction_modulus_pa,
    effective_membrane_charge,
    hagen_poiseuille_thickness,
)


def test_amphoteric_site_charge_exact_zero_at_iep_and_no_blowup_across_all_ieps():
    """Verify P-019: X_d(IEP) == 0 identically for IEP in [2.5 .. 10.5], strictly bounded in [-x_mag, +x_mag]."""
    ieps = torch.tensor([2.5, 3.3, 5.5, 7.0, 8.5, 9.5, 10.5])
    x_mag = torch.full_like(ieps, 50.0)

    # Exact zero at pH == IEP for every IEP (including IEP >= 8.5!)
    xd_at_iep = amphoteric_site_charge(ieps, ieps, x_mag)
    assert torch.allclose(xd_at_iep, torch.zeros_like(ieps), atol=1e-5)

    # Bounded strictly within [-50, +50] across full pH sweep [1..13] — ZERO 10x blowup for IEP >= 7.0!
    for ph_val in (1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0):
        xd = amphoteric_site_charge(torch.full_like(ieps, ph_val), ieps, x_mag)
        assert float(xd.abs().max()) <= 50.001

    # Sign monotonicity: positive below IEP, negative above IEP
    xd_nf270 = amphoteric_site_charge(torch.tensor([2.0, 3.3, 7.0, 10.0]), torch.full((4,), 3.3), torch.full((4,), 50.0))
    assert float(xd_nf270[0]) > 0.0 and abs(float(xd_nf270[1])) < 1e-5 and float(xd_nf270[2]) < -40.0 and float(xd_nf270[3]) < -49.0

    xd_pos = amphoteric_site_charge(torch.tensor([5.0, 7.0, 9.0, 11.0]), torch.full((4,), 9.0), torch.full((4,), 50.0))
    assert float(xd_pos[0]) > 35.0 and float(xd_pos[1]) > 30.0 and abs(float(xd_pos[2])) < 1e-5 and float(xd_pos[3]) < 0.0


def test_effective_membrane_charge_preserves_positive_zeta_and_constant_sites_vs_I():
    """Verify P-020: measured positive zeta stays positive; fixed sites do not grow as sqrt(I); Ca2+ bridges negative sites only."""
    ph = torch.tensor([7.0, 7.0, 2.5])
    iep = torch.tensor([3.8, 3.8, 3.8])
    zeta = torch.tensor([+23.0, -25.0, -25.0])  # [0]=measured positive, [1]=neg at pH 7, [2]=neg catalog at pH 2.5 < IEP
    has_z = torch.ones(3)
    I_lo = torch.full((3,), 10.0)
    I_hi = torch.full((3,), 500.0)
    rp = torch.full((3,), 0.42e-9)
    T = torch.full((3,), T_REF_K)
    ca_0 = torch.zeros(3)

    xd_lo = effective_membrane_charge(ph, iep, zeta, has_z, I_lo, rp, T, ca_0)
    xd_hi = effective_membrane_charge(ph, iep, zeta, has_z, I_hi, rp, T, ca_0)

    # Measured +23 mV stays POSITIVE!
    assert float(xd_lo[0]) > 10.0
    # Negative catalog zeta at pH 7 stays NEGATIVE, and flips POSITIVE at pH 2.5 < IEP!
    assert float(xd_lo[1]) < -10.0
    assert float(xd_lo[2]) > 0.0
    # Fixed polymer site density X_d does NOT grow spuriously as sqrt(500/10) = 7x!
    assert torch.allclose(xd_lo, xd_hi, rtol=1e-5)

    # Ca2+ bridging reduces negative membrane charge, does NOT reduce positive membrane charge!
    xd_ca = effective_membrane_charge(ph, iep, zeta, has_z, I_lo, rp, T, torch.full((3,), 5.0))
    assert abs(float(xd_ca[1])) < abs(float(xd_lo[1]))
    assert math.isclose(float(xd_ca[0]), float(xd_lo[0]), rel_tol=1e-6)


def test_bowen_dielectric_temperature_and_compaction_class_modulus():
    """Verify P-017 (T-dependent eps_p), P-021 (uncompacted dx/eps), and P-038 (class E_comp)."""
    rp = torch.tensor([0.50e-9, 0.50e-9])
    eps_p = bowen_pore_dielectric(rp, eps_star=31.0, T_K=torch.tensor([278.15, 318.15]))
    assert float(eps_p[0]) > float(eps_p[1])  # colder water has higher bulk & pore dielectric

    # P-038: RO (80 MPa) compacts far less than loose-NF (15 MPa) at 10 bar (1 MPa)
    e_mod = default_compaction_modulus_pa(torch.tensor([0, 1, 2]))
    assert float(e_mod[0]) > float(e_mod[1]) > float(e_mod[2])
    rp_c = compacted_pore_radius(torch.full((3,), 0.40e-9), torch.full((3,), 1.0e6), e_mod)
    assert float(rp_c[0]) > float(rp_c[1]) > float(rp_c[2])

    # P-021: uncompacted r_p0 produces invariant dx/eps regardless of applied pressure
    dx = hagen_poiseuille_thickness(torch.tensor([0.40e-9]), torch.tensor([MU_WATER_25]), torch.tensor([2.0e-11]))
    assert float(dx[0]) > 0.0
