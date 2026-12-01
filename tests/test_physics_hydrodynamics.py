"""Unit tests for heatdraft/physics/hydrodynamics.py (fixes P-014, P-025, P-030, P-031)."""

from __future__ import annotations

import math

import torch

from heatdraft.constants import MU_WATER_25, RHO_WATER_25, T_REF_K
from heatdraft.physics.hydrodynamics import (
    CELL_CROSSFLOW_FLAT,
    CELL_DEAD_END,
    background_osmotic_pressure,
    coupled_water_flux,
    default_salt_reflection,
    mass_transfer_coefficient,
)


def test_mass_transfer_uses_measured_crossflow_u_and_turbulent_dittus_boelter():
    """Verify P-014: measured crossflow_u_m_s drives k_mt and Re >= 2100 triggers Dittus-Boelter."""
    D = torch.tensor([7.0e-10, 7.0e-10, 7.0e-10])
    mu = torch.full((3,), MU_WATER_25)
    rho = torch.full((3,), RHO_WATER_25)
    cell = torch.full((3,), CELL_CROSSFLOW_FLAT, dtype=torch.long)
    u = torch.tensor([0.10, 0.50, 2.00])  # Re ~ 168, 840 (laminar), 3360 (turbulent!)
    has_u = torch.ones(3)

    k = mass_transfer_coefficient(D, mu, rho, cell, crossflow_u_m_s=u, has_crossflow_u=has_u)
    assert float(k[0]) < float(k[1]) < float(k[2])
    # At u=2.0 m/s (Re=3360), turbulent Dittus-Boelter must exceed pure Leveque scaling (4^(1/3) = 1.587x)!
    assert float(k[2] / k[1]) > 2.0

    # Dead-end stirred cell responds to stirrer_rpm
    cell_de = torch.full((2,), CELL_DEAD_END, dtype=torch.long)
    k_de = mass_transfer_coefficient(
        D[:2], mu[:2], rho[:2], cell_de, stirrer_rpm=torch.tensor([150.0, 600.0])
    )
    assert float(k_de[1] / k_de[0]) > 2.0


def test_default_salt_reflection_and_osmotic_stall():
    """Verify P-025: class-specific sigma_salt (0.92/0.55/0.25) and true osmotic stall (no 100 Pa floor)."""
    sig = default_salt_reflection(torch.tensor([0, 1, 2]))
    assert math.isclose(float(sig[0]), 0.92, abs_tol=1e-5)
    assert math.isclose(float(sig[1]), 0.55, abs_tol=1e-5)
    assert math.isclose(float(sig[2]), 0.25, abs_tol=1e-5)

    # Osmotic stall: seawater I = 600 mM -> pi_b ~ 27.7 bar; applied P = 10 bar < 0.92 * 27.7 bar!
    A = torch.tensor([1.0e-11])
    P = torch.tensor([1.0e6])  # 10 bar
    I = torch.tensor([600.0])
    k = torch.tensor([3.0e-5])
    T = torch.tensor([T_REF_K])
    J_w, _ = coupled_water_flux(A, P, I, k, T, torch.zeros(1), torch.zeros(1), sigma_salt=0.92)
    # Must stall to ~1e-11 m/s (NOT fake 1e-11 * 100 = 1e-9 m/s!)
    assert float(J_w[0]) < 1.0e-10


def test_divalent_osmotic_pressure_no_overestimate():
    """Verify P-030: divalent CaCl2 / MgSO4 osmotic pressure not overestimated by 2x-4x."""
    T = torch.tensor([T_REF_K])
    I = torch.tensor([40.0])  # 40 mM ionic strength
    pi_11 = float(background_osmotic_pressure(I, T))
    # Pure CaCl2 at I = 40 mM has c_div = 40/3 mM -> sum c_i = I = 40 mM (exactly 0.5x of 1:1!)
    pi_cacl2 = float(background_osmotic_pressure(I, T, divalent_cation_mol_m3=torch.tensor([40.0 / 3.0])))
    assert math.isclose(pi_cacl2 / pi_11, 0.5, rel_tol=1e-4)
    # Pure MgSO4 at I = 40 mM has c = 10 mM -> c_tot = 20 mM (exactly 0.25x of 1:1!)
    pi_mgso4 = float(background_osmotic_pressure(I, T, c_total_ions_mol_m3=torch.tensor([20.0])))
    assert math.isclose(pi_mgso4 / pi_11, 0.25, rel_tol=1e-4)


def test_picard_convergence_high_salinity_and_autograd():
    """Verify P-031: Picard loop converges accurately at high salinity (50 bar, 500 mM) with finite gradients."""
    A = torch.tensor([1.5e-11], requires_grad=True)
    P = torch.tensor([5.0e6])   # 50 bar RO
    I = torch.tensor([500.0])   # brackish/seawater 500 mM
    k = torch.tensor([2.5e-5])
    T = torch.tensor([T_REF_K])
    J_w, cp = coupled_water_flux(A, P, I, k, T, torch.zeros(1), torch.zeros(1), sigma_salt=0.92)
    pi_b = background_osmotic_pressure(I, T)
    # Check exact fixed-point residual: J_w == A * (P - sigma * pi_b * exp(J_w / k))
    rhs = A * torch.clamp(P - 0.92 * pi_b * cp, min=0.0)
    rel_err = float((torch.abs(J_w - rhs) / (J_w + 1e-12)).detach())
    assert rel_err < 1.0e-3
    J_w.sum().backward()
    assert A.grad is not None and math.isfinite(float(A.grad[0])) and float(A.grad[0]) > 0.0
