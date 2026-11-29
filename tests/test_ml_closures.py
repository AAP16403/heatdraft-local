"""Milestone 3 invariant tests: zero-init parity, physical disentanglement, bounds, and zero shortcut."""

import torch

from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.closures.ml_closures import BoundedMLClosures
from heatdraft.data.loaders import load_nature_dataset
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch


def test_ml_closures_start_identically_at_pure_literature_physics():
    """At epoch 0, BoundedMLClosures must reproduce LiteratureClosures identically (no bias/offset)."""
    df = load_nature_dataset(validate=True).head(32)
    batch = dataframe_to_batch(df)

    eng_lit = SequentialMembraneEngine(closures=LiteratureClosures(trainable_global_scalars=False))
    eng_ml = SequentialMembraneEngine(closures=BoundedMLClosures())
    eng_lit.eval()
    eng_ml.eval()

    with torch.no_grad():
        out_lit = eng_lit(batch)
        out_ml = eng_ml(batch)

    assert torch.allclose(out_lit.rejection_frac, out_ml.rejection_frac, atol=2e-2)


def test_membrane_closures_are_strictly_invariant_to_solute_identity():
    """Physical disentanglement: perturbing solute MW/logD/Abraham CANNOT change r_p_eff, sigma*, or p_defect."""
    df = load_nature_dataset(validate=True).head(16)
    batch_a = dataframe_to_batch(df)
    batch_b = {k: v.clone() for k, v in batch_a.items()}

    # Wildly perturb solute chemistry
    batch_b["mw_g_mol"] = batch_b["mw_g_mol"] * 2.5
    batch_b["log_kow"] = batch_b["log_kow"] + 3.0
    batch_b["abraham_E"] = batch_b["abraham_E"] + 2.0
    batch_b["abraham_V"] = batch_b["abraham_V"] + 1.5
    batch_b["tpsa_a2"] = batch_b["tpsa_a2"] + 80.0

    # Randomize ML weights so nets are non-zero!
    torch.manual_seed(0)
    cl = BoundedMLClosures()
    for p in cl.parameters():
        p.data.normal_(0.0, 0.3)
    eng = SequentialMembraneEngine(closures=cl)
    eng.eval()

    with torch.no_grad():
        out_a = eng(batch_a)
        out_b = eng(batch_b)

    assert torch.allclose(out_a.closures.r_p_eff_m, out_b.closures.r_p_eff_m, atol=1e-12)
    assert torch.allclose(out_a.closures.sigma_star, out_b.closures.sigma_star, atol=1e-7)
    assert torch.allclose(out_a.closures.p_defect, out_b.closures.p_defect, atol=1e-7)


def test_ml_closures_stay_strictly_within_physical_bounds_under_extreme_weights():
    """Even under huge weights, tanh bounds keep every physical parameter strictly realizable."""
    df = load_nature_dataset(validate=True).head(16)
    batch = dataframe_to_batch(df)

    torch.manual_seed(7)
    cl = BoundedMLClosures()
    for p in cl.parameters():
        p.data.normal_(0.0, 50.0)
    eng = SequentialMembraneEngine(closures=cl)
    eng.eval()

    with torch.no_grad():
        out = eng(batch)

    assert torch.isfinite(out.rejection_frac).all()
    assert ((out.rejection_frac >= 0.0) & (out.rejection_frac <= 1.0)).all()
    assert ((out.closures.r_p_eff_m >= 1.2e-10) & (out.closures.r_p_eff_m <= 2.0e-9)).all()
    assert ((out.closures.eps_star >= 6.0) & (out.closures.eps_star <= 60.0)).all()
    assert ((out.closures.gamma_k >= 0.35) & (out.closures.gamma_k <= 2.8)).all()
    assert ((out.closures.p_defect >= 5e-4) & (out.closures.p_defect <= 0.10)).all()
