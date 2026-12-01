"""Unit tests for heatdraft/physics/fluid_solute.py (fixes P-016, P-017, P-018, P-027, P-028, P-032)."""

from __future__ import annotations

import math

import torch

from heatdraft.constants import T_REF_K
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


def test_effective_entry_radius_zero_leak_on_spheres_and_smooth_for_rods():
    """Verify P-016: IDENTICALLY zero shrinkage for spheres (asphericity <= 1.25), smooth shrinkage for rods."""
    r_s = torch.tensor([0.428e-9, 0.428e-9, 0.50e-9])
    r_min = torch.tensor([0.072e-9, 0.20e-9, 0.25e-9])
    has_min = torch.ones(3)
    asph = torch.tensor([1.0, 1.25, 3.0])

    r_eff = effective_entry_radius(r_s, r_min, has_min, asph, orientation_weight=0.35)
    # Exact zero leak at asphericity == 1.0 and 1.25!
    assert float(r_eff[0]) == float(r_s[0])
    assert float(r_eff[1]) == float(r_s[1])
    # Rod (asphericity == 3.0) gets full 35% blend toward r_min_proj
    expected_rod = 0.65 * 0.50e-9 + 0.35 * 0.25e-9
    assert math.isclose(float(r_eff[2]), expected_rod, rel_tol=1e-6)


def test_pfas_micelle_continuous_no_dead_zone():
    """Verify P-018: no (0.1*CMC, 1.0*CMC] dead zone; continuous pre-micellar onset & monomer at trace c."""
    # PFOS: n_CF2 = 8 -> log10(CMC) = 4.5 - 3.6 = 0.9 -> CMC = 7.943 mol/m^3
    cmc = 10.0 ** (4.5 - 0.45 * 8.0)
    c = torch.tensor([1e-4 * cmc, 0.1 * cmc, 0.5 * cmc, 1.0 * cmc, 5.0 * cmc])
    r0 = torch.full((5,), 0.45e-9)
    n_cf2 = torch.full((5,), 8.0)
    is_pfas = torch.ones(5)

    r_out, f_mono = pfas_micelle_adjusted_radius(r0, n_cf2, c, is_pfas)
    # Trace & 0.1 CMC: pure monomer
    assert float(f_mono[0]) == 1.0 and float(r_out[0]) == float(r0[0])
    assert float(f_mono[1]) == 1.0
    # 0.5 CMC: STRICTLY < 1.0 (dead zone eliminated!) and r_out > r0
    assert 0.85 < float(f_mono[2]) < 1.0 and float(r_out[2]) > float(r0[2])
    # 1.0 CMC: continuous 0.85; 5.0 CMC: micelle dominated
    assert math.isclose(float(f_mono[3]), 0.85, rel_tol=1e-5)
    assert float(f_mono[4]) < 0.20 and float(r_out[4]) > 1.5e-9


def test_water_permeability_smooth_tcf_and_polymer_specific():
    """Verify P-032: exact TCF(298.15)=1, smooth derivative across 298.15 K, polymer-specific CA vs PA."""
    A0 = torch.tensor([1.0e-11])
    # Exact 1.0 at T_REF_K
    assert math.isclose(float(water_permeability_at_T(A0, torch.tensor([T_REF_K]))), 1.0e-11, rel_tol=1e-6)

    # Smooth derivative across 298.15 K (left & right finite differences match closely!)
    eps = 0.01
    a_lo = float(water_permeability_at_T(A0, torch.tensor([T_REF_K - eps])))
    a_0 = float(water_permeability_at_T(A0, torch.tensor([T_REF_K])))
    a_hi = float(water_permeability_at_T(A0, torch.tensor([T_REF_K + eps])))
    d_left = (a_0 - a_lo) / eps
    d_right = (a_hi - a_0) / eps
    assert math.isclose(d_left, d_right, rel_tol=1e-2)

    # Polymer-specific: CA (3) has lower activation temperature than PA (0) -> smaller TCF jump at 40 C
    T_hot = torch.tensor([313.15, 313.15])
    A_both = water_permeability_at_T(torch.full((2,), 1.0e-11), T_hot, mem_material_id=torch.tensor([0, 3]))
    assert float(A_both[0]) > float(A_both[1]) > 1.0e-11


def test_water_density_divalent_and_stokes_thermal_hydration():
    """Verify P-028 (divalent salt density) and P-027 (optional thermal dehydration)."""
    T = torch.tensor([T_REF_K])
    rho_nacl = float(water_density(T, torch.tensor([300.0])))
    rho_cacl2 = float(water_density(T, torch.tensor([300.0]), divalent_cation_mol_m3=torch.tensor([100.0])))
    # 100 mM CaCl2 (11.1 g/L) has LOWER salinity mass than 300 mM NaCl (17.5 g/L)!
    assert rho_cacl2 < rho_nacl

    # P-027: optional thermal dehydration contracts hydrated radius slightly on heating
    T_hot = torch.tensor([318.15])
    mu_hot = water_viscosity(T_hot)
    D_hot = bulk_diffusivity_at_T(torch.tensor([7.0e-10]), T_hot, mu_hot)
    r_const = float(stokes_radius_at_T(D_hot, T_hot, mu_hot, thermal_hydration_coeff_per_k=0.0))
    r_dehyd = float(stokes_radius_at_T(D_hot, T_hot, mu_hot, thermal_hydration_coeff_per_k=1.0e-3))
    assert r_dehyd < r_const
    # P-017 dielectric sanity
    assert float(water_dielectric(T_hot)) < 78.36
