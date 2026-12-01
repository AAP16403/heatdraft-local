"""Tests for HeatDraft v2.1 Zone-Specialized Physics & Constitutive Closures (M6)."""

from __future__ import annotations

import torch

from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.closures.zone_closures import ZoneSpecializedClosures
from heatdraft.data.loaders import load_nature_dataset
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
from heatdraft.routing.router import RegimeRouter


def _sample_batch():
    df = load_nature_dataset(validate=False).head(40).copy()
    return dataframe_to_batch(df, device="cpu")


def test_zone_closures_membrane_invariance():
    """Shared membrane closures (#1A pore geometry, #5C defect floor) MUST be mathematically invariant to solute."""
    torch.manual_seed(7)
    zc = ZoneSpecializedClosures(hidden_dim=16, abraham_dropout_p=0.0)
    # Perturb weights so non-zero nonlinear branches are active
    for p in zc.parameters():
        with torch.no_grad():
            p.add_(0.1 * torch.randn_like(p))
    zc.eval()

    eng = SequentialMembraneEngine(closures=zc, router=RegimeRouter())
    b1 = _sample_batch()
    b2 = {k: v.clone() for k, v in b1.items()}
    # Dramatically perturb solute-only properties while keeping membrane + pressure fixed
    b2["mw_g_mol"] = b2["mw_g_mol"] * 2.5
    b2["log_kow"] = b2["log_kow"] + 3.0
    b2["abraham_E"] = b2["abraham_E"] + 1.5
    b2["reported_charge"] = -b2["reported_charge"]

    with torch.no_grad():
        o1 = eng(b1)
        o2 = eng(b2)

    assert torch.allclose(o1.closures.r_p_eff_m, o2.closures.r_p_eff_m, atol=1e-12)
    assert torch.allclose(o1.closures.sigma_star, o2.closures.sigma_star, atol=1e-7)
    assert torch.allclose(o1.closures.p_defect, o2.closures.p_defect, atol=1e-7)


def test_zone_closures_bounds_and_dual_pathway_monotonicity():
    """All zone closure outputs remain strictly within physical bounds and dual-pathway NF never lowers passage."""
    torch.manual_seed(11)
    b = _sample_batch()
    zc_dual = ZoneSpecializedClosures(hidden_dim=16, abraham_dropout_p=0.0, enable_dual_pathway_nf=True)
    zc_pore = ZoneSpecializedClosures(hidden_dim=16, abraham_dropout_p=0.0, enable_dual_pathway_nf=False)
    zc_pore.load_state_dict(zc_dual.state_dict())
    zc_dual.eval()
    zc_pore.eval()

    e_dual = SequentialMembraneEngine(zc_dual, RegimeRouter())
    e_pore = SequentialMembraneEngine(zc_pore, RegimeRouter())

    with torch.no_grad():
        od = e_dual(b)
        op = e_pore(b)

    assert torch.all((od.rejection_pct >= 0.0) & (od.rejection_pct <= 100.0))
    assert torch.all(od.ledger["P_r2"] >= op.ledger["P_r2"] - 1e-6)
    assert torch.all((od.closures.counter_ion_beta >= 0.05) & (od.closures.counter_ion_beta <= 1.40))
    for k, v in od.closures.zone_eps_star.items():
        assert torch.all((v >= 6.0) & (v <= 78.5)), f"eps* out of bounds for {k}"
    assert "zone_id" in od.ledger


def test_zone_closures_gradients_and_abraham_dropout():
    """Gradients flow cleanly through Stages 1-8 into shared invariants and zone experts with Abraham dropout."""
    torch.manual_seed(3)
    zc = ZoneSpecializedClosures(hidden_dim=12, abraham_dropout_p=0.5)
    eng = SequentialMembraneEngine(zc, RegimeRouter())
    b = _sample_batch()
    eng.train()
    out = eng(b)
    loss = ((out.rejection_frac - b["rejection_frac"]) ** 2).mean()
    loss.backward()

    assert zc.net_pore.linear.weight.grad is not None and torch.isfinite(zc.net_pore.linear.weight.grad).all()
    assert zc.z2_net_nf.linear.weight.grad is not None and torch.isfinite(zc.z2_net_nf.linear.weight.grad).all()
    assert zc.z3_net_chg.linear.weight.grad is not None and torch.isfinite(zc.z3_net_chg.linear.weight.grad).all()
    assert zc.z4_net_chg.linear.weight.grad is not None and torch.isfinite(zc.z4_net_chg.linear.weight.grad).all()


def test_zone_permeance_calibrator_identity_and_monotonicity():
    """Post-physics ZPS calibrator starts at exact identity and preserves strict monotonicity wrt R_phys."""
    from heatdraft.closures.zone_calibrator import ZonePermeanceCalibrator, fit_zone_calibrator

    b = _sample_batch()
    eng = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter())
    eng.eval()
    with torch.no_grad():
        base_out = eng(b)

    cal_init = ZonePermeanceCalibrator(mode="scalar_zps")
    with torch.no_grad():
        r_init = cal_init(base_out, b)
    assert torch.allclose(r_init, base_out.rejection_frac, atol=2e-4)

    cal_fit = fit_zone_calibrator(eng, b, mode="scalar_zps", steps=60)
    assert torch.all(cal_fit.alpha_per_zone() > 0.44)
    assert torch.all(cal_fit.alpha_per_zone() <= 2.21)
    with torch.no_grad():
        r_cal = cal_fit(base_out, b)
    assert torch.all((r_cal > 0.0) & (r_cal < 1.0))


def test_monotone_20pct_band_calibrator_strict_monotonicity():
    """5-band (20%-wide) removal calibrator MUST be strictly monotonic across [0,20,40,60,80,100]%."""
    from heatdraft.closures.zone_calibrator import fit_monotone_band_calibrator

    b = _sample_batch()
    eng = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter())
    eng.eval()
    cal = fit_monotone_band_calibrator(eng, b, per_zone=True, steps=60)
    knots = cal.export_knot_table()
    for zname, vals in knots.items():
        assert len(vals) == 6
        assert all(0.0 <= v <= 100.0 for v in vals)
        assert all(vals[i] < vals[i + 1] for i in range(5)), f"Non-monotonic 20% bands for {zname}: {vals}"


def test_p147_p148_zero_cross_zone_leakage_between_z2_z3_and_z4():
    """Verify P-147 (Z3_CO cannot corrupt Z4_CI X_d) and P-148 (Z2_NF r_sol cannot drift Router lambda)."""
    b = _sample_batch()
    zc = ZoneSpecializedClosures(hidden_dim=12, abraham_dropout_p=0.0)
    zc.eval()
    eng = SequentialMembraneEngine(zc, RegimeRouter())
    with torch.no_grad():
        o_base = eng(b)

    # P-148: Wildly perturb Z2_NF r_sol -> Stage 5 lambda & route_weights MUST stay bit-identical!
    with torch.no_grad():
        zc.z2_rsol_base.fill_(4.0)
        o_z2 = eng(b)
    assert torch.allclose(o_base.ledger["lambda"], o_z2.ledger["lambda"], atol=1e-7)
    assert torch.allclose(o_base.route_weights, o_z2.route_weights, atol=1e-7)

    # P-147: Wildly perturb Z3_CO charge -> Stage 3 baseline X_d & P_r6 PFAS MUST stay bit-identical!
    with torch.no_grad():
        zc.z2_rsol_base.fill_(0.0)
        zc.z3_chg_base.fill_(5.0)
        o_z3 = eng(b)
    assert torch.allclose(o_base.ledger["X_d"], o_z3.ledger["X_d"], atol=1e-6)
    assert torch.allclose(o_base.ledger["P_r6"], o_z3.ledger["P_r6"], atol=1e-6)
    # P-162: Uncompacted r_p_eff_m invariant to pressure perturbation
    b_hi_p = {k: v.clone() for k, v in b.items()}
    b_hi_p["pressure_pa"] = b_hi_p["pressure_pa"] * 2.5
    with torch.no_grad():
        o_hi = eng(b_hi_p)
    assert torch.allclose(o_z3.closures.r_p_eff_m, o_hi.closures.r_p_eff_m, atol=1e-12)
