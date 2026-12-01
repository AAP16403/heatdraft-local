"""Unit tests for heatdraft/physics/transport.py (fixes P-017, P-022, P-023, P-024, P-033..P-035, P-040)."""

from __future__ import annotations

import math

import torch

from heatdraft.constants import T_REF_K
from heatdraft.physics.transport import (
    born_dielectric_partition,
    compute_psd_born_grid,
    film_theory_observed_rejection,
    hindered_enp_intrinsic_passage,
    image_force_partition,
    precompute_psd_steric_grid,
    psd_hindered_pore_passage,
    transient_sorption_apparent_rejection,
    two_interface_donnan_transport_factor,
)


def test_psd_hagen_poiseuille_r4_weighting_and_per_node_born():
    """Verify P-022: r^4 flow weights give larger pores heavier weight than r^2; v_rel conserves flux; per-node Born varies across nodes."""
    r_eff = torch.tensor([0.35e-9])
    r_p = torch.tensor([0.42e-9])
    sigma = torch.tensor([1.35])
    grid = precompute_psd_steric_grid(r_eff, r_p, sigma)

    # Check exact volumetric flux conservation: sum(r^2 * w * v_rel) / sum(r^2 * w) == 1.0!
    r2 = grid["r_grid"] ** 2
    # flow_w = r^4 * w -> r^2 * w = flow_w / r^2
    area_w = grid["flow_w"] / r2
    avg_v_rel = float((area_w * grid["v_rel_grid"]).sum() / area_w.sum())
    assert math.isclose(avg_v_rel, 1.0, rel_tol=1e-5)

    # Per-node Born grid: smaller pores have stronger Born exclusion (lower Phi_B) than larger pores!
    phi_b_grid = compute_psd_born_grid(
        torch.tensor([1.0]), torch.tensor([0.35e-9]), grid["r_grid"], torch.tensor([31.0]), torch.tensor([T_REF_K])
    )
    assert float(phi_b_grid[0, 0]) < float(phi_b_grid[0, -1])

    # psd_hindered_pore_passage accepts [B, Q] per-node phi_non_steric cleanly
    p_node = psd_hindered_pore_passage(
        r_eff, r_p, sigma, phi_b_grid, torch.tensor([1.0e-5]), torch.tensor([5.0e-7]), torch.tensor([7.0e-10]),
        mode="enp", psd_cache=grid,
    )
    assert 0.0 < float(p_node[0]) < 1.0


def test_transient_sorption_gates_out_charged_hydrophobic_anions():
    """Verify P-023 & P-034: |z_bar| >= 0.30 blocks neutral hydrophobic sorption; tensor m_mem_per_area works."""
    r_ss = torch.tensor([0.40, 0.40])
    t_meas = torch.tensor([300.0, 300.0])  # early measurement (5 min)
    has_t = torch.ones(2)
    jw = torch.full((2,), 1.0e-5)
    c_f = torch.full((2,), 1.0e-3)
    log_d = torch.tensor([3.5, 3.5])  # strongly hydrophobic
    q_max = torch.full((2,), 0.01)
    k_l = torch.full((2,), 10.0)
    z_bar = torch.tensor([0.0, -1.0])  # [0]=neutral hydrophobic, [1]=charged hydrophobic anion (e.g. PFOS)

    r_app, _ = transient_sorption_apparent_rejection(
        r_ss, t_meas, has_t, jw, c_f, log_d, q_max, k_l,
        m_mem_per_area_kg_m2=torch.tensor([0.05, 0.05]),
        z_bar=z_bar,
    )
    # Neutral hydrophobic gets apparent sorption boost (> 0.40); charged anion stays at steady-state ~0.40!
    assert float(r_app[0]) > 0.70
    assert abs(float(r_app[1]) - 0.40) < 1e-3


def test_negative_rejection_allowed_and_film_theory_non_singular():
    """Verify P-024: counter-ion enrichment can produce P_int > 1 (R_int < 0) and exact film-theory R_obs < 0."""
    # Strong counter-ion enrichment: K_c = 1.2, Phi_tot = 1.3 -> K_c * Phi_tot = 1.56 > 1.0
    p_int = hindered_enp_intrinsic_passage(
        torch.tensor([1.2]),
        torch.tensor([0.8]),
        torch.tensor([1.3]),
        torch.tensor([1.0e-5]),
        torch.tensor([5.0e-7]),
        torch.tensor([7.0e-10]),
        allow_negative_rejection=True,
    )
    assert float(p_int[0]) > 1.0
    r_int = 1.0 - p_int
    assert float(r_int[0]) < 0.0
    r_obs = film_theory_observed_rejection(
        r_int, torch.tensor([1.0e-5]), torch.tensor([3.0e-5]), allow_negative_rejection=True
    )
    assert float(r_int[0]) < float(r_obs[0]) < 0.0


def test_two_interface_donnan_c1_smooth_slope_and_image_force_gate():
    """Verify P-035 (C^1 slope == 1.0 across log_phi=0), P-017 (T-dependent Born/image), P-033 (no double-gate)."""
    eps = 1e-4
    I = torch.tensor([10.0])
    # Small positive and negative X_d near 0 with z = +1 -> log_phi = -asinh(X_d/(2I)) ~ -X_d/(2I)
    xd_neg = torch.tensor([-20.0 * eps])  # log_phi ~ +eps (counter-ion)
    xd_0 = torch.tensor([0.0])
    xd_pos = torch.tensor([+20.0 * eps])  # log_phi ~ -eps (co-ion)
    z = torch.tensor([1.0])
    f_ci = float(two_interface_donnan_transport_factor(z, xd_neg, I, counter_ion_beta=0.6))
    f_0 = float(two_interface_donnan_transport_factor(z, xd_0, I, counter_ion_beta=0.6))
    f_co = float(two_interface_donnan_transport_factor(z, xd_pos, I, counter_ion_beta=0.6))
    slope_right = (f_ci - f_0) / eps
    slope_left = (f_0 - f_co) / eps
    assert math.isclose(slope_right, 1.0, rel_tol=1e-2)
    assert math.isclose(slope_left, 1.0, rel_tol=1e-2)

    # P-033: apply_low_i_gate=False evaluates ungated image force cleanly at I=50 mM
    phi_gated = float(
        image_force_partition(torch.tensor([1.0]), torch.tensor([0.4e-9]), torch.tensor([1.36e-9]),
                              torch.tensor([50.0]), torch.tensor([T_REF_K]), apply_low_i_gate=True)
    )
    phi_ungated = float(
        image_force_partition(torch.tensor([1.0]), torch.tensor([0.4e-9]), torch.tensor([1.36e-9]),
                              torch.tensor([50.0]), torch.tensor([T_REF_K]), apply_low_i_gate=False)
    )
    assert phi_gated > 0.999 and phi_ungated < phi_gated

    # P-017: Born partition uses eps_b(T) when eps_b=None
    pb_cold = float(born_dielectric_partition(torch.tensor([1.0]), torch.tensor([0.35e-9]), torch.tensor([40.0]), torch.tensor([278.15])))
    pb_hot = float(born_dielectric_partition(torch.tensor([1.0]), torch.tensor([0.35e-9]), torch.tensor([40.0]), torch.tensor([318.15])))
    assert pb_cold != pb_hot
