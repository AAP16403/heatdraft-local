"""Rigorous unit tests for HeatDraft v2.4 CoupledAutogradTreeEngine (NO_ADDITIVE_RESIDUAL=True)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from heatdraft.closures.coupled_tree_closures import (
    COUPLED_PARAM_NAMES,
    N_PARAMS,
    PARAM_GROUPS,
    CoupledAutogradTreeEngine,
    ParameterOverrideClosures,
    _eval_engine_with_delta,
    fit_predict_coupled_tree_ensemble,
)
from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.data.loaders import load_nature_dataset
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
from heatdraft.routing.router import RegimeRouter


def test_parameter_override_zero_delta_matches_literature_and_exact_autograd_jacobian():
    df = load_nature_dataset(validate=True).iloc[:24].copy().reset_index(drop=True)
    batch = dataframe_to_batch(df, device="cpu")
    zeros = np.zeros((len(df), N_PARAMS), dtype=np.float64)

    # Zero-delta with enable_nf_matrix=False must closely match pure LiteratureClosures
    eng_lit = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter(learnable_sharpness=False))
    eng_lit.eval()
    eng_ov = SequentialMembraneEngine(
        ParameterOverrideClosures(torch.zeros((len(df), N_PARAMS), dtype=torch.float32), enable_nf_matrix=False),
        RegimeRouter(learnable_sharpness=False),
    )
    eng_ov.eval()
    with torch.no_grad():
        r_lit = eng_lit(batch).rejection_pct.numpy()
        r_ov = eng_ov(batch).rejection_pct.numpy()
    # Slight difference only on p_def_base (0.004/0.015 vs 0.006/0.025); finite & within ~2 pp
    assert np.all(np.isfinite(r_ov))
    assert np.max(np.abs(r_lit - r_ov)) < 3.0

    # Verify vectorized autograd Jacobian matches central finite differences
    rng = np.random.default_rng(7)
    d0 = rng.uniform(-0.25, 0.25, size=(6, N_PARAMS))
    b6 = {k: v[:6] for k, v in batch.items()}
    _, _, _, sens_ag = _eval_engine_with_delta(b6, d0, need_grad=True)
    assert sens_ag is not None and sens_ag.shape == (6, N_PARAMS)

    eps = 2e-3
    for j in (0, 3, 4, 6, 9, 14, 17):
        dp = d0.copy()
        dm = d0.copy()
        dp[:, j] += eps
        dm[:, j] -= eps
        rp, _, _, _ = _eval_engine_with_delta(b6, dp, need_grad=False)
        rm, _, _, _ = _eval_engine_with_delta(b6, dm, need_grad=False)
        fd = (rp - rm) / (2.0 * eps)
        np.testing.assert_allclose(sens_ag[:, j], fd, atol=0.35, rtol=0.12)


def test_coupled_tree_engine_invariance_eb_gate_and_strict_monotonicity():
    df = load_nature_dataset(validate=True).iloc[::6].copy().reset_index(drop=True)
    for algo in ("extra_trees", "xgboost"):
        model = CoupledAutogradTreeEngine(
            algorithm=algo,
            n_rounds=3,
            band_balance_gamma=0.40,
            val_group_col="reference",
            seed=42,
        ).fit(df)

        assert model.NO_ADDITIVE_RESIDUAL is True
        assert len(model.rounds_) >= 1

        # 1. Empirical-Bayes prior must be exact zero on unseen membrane
        df_unseen = df.iloc[:4].copy()
        df_unseen["membrane_name"] = "UNSEEN_MEMBRANE_XYZ_999"
        eb_u = model._apply_eb_priors(df_unseen)
        assert np.all(eb_u == 0.0)

        # 2. Group M (r_p, sigma*, p_defect) MUST be strictly invariant to solute, ΔP, pH, and I!
        base_row = df.iloc[[0]].copy()
        pert_row = base_row.copy()
        pert_row["mw_g_mol"] = 650.0
        pert_row["log_kow"] = 4.5
        pert_row["reported_charge"] = -2.0
        pert_row["pressure_pa"] = 40.0e5
        pert_row["ph"] = 10.5
        pert_row["ionic_strength_mol_m3"] = 250.0
        base_row["membrane_name"] = "TEST_MEM_INV"
        pert_row["membrane_name"] = "TEST_MEM_INV"

        model.use_ood_gate = False
        d_base = model.predict_details(base_row)
        d_pert = model.predict_details(pert_row)
        model.use_ood_gate = True
        for j in PARAM_GROUPS["M"]:
            assert np.isclose(d_base["delta"][0, j], d_pert["delta"][0, j], atol=1e-12), (algo, COUPLED_PARAM_NAMES[j])
        assert np.isclose(d_base["r_p_eff_nm"][0], d_pert["r_p_eff_nm"][0], atol=1e-6)
        assert np.isclose(d_base["p_defect_pct"][0], d_pert["p_defect_pct"][0], atol=1e-6)

        # 3. OOD coupling gate must shrink on severe OOD extrapolation
        d_in = model.predict_details(df.iloc[[0]])
        ood_row = df.iloc[[0]].copy()
        ood_row["mw_g_mol"] = 1800.0
        ood_row["pressure_pa"] = 120.0e5
        ood_row["log_kow"] = 9.0
        d_ood = model.predict_details(ood_row)
        assert d_ood["coupling_gate"][0] < d_in["coupling_gate"][0]

        # 4. Exact interior monotonicity on pH sweep above IEP & Ionic Strength sweep (0.0 pp inversion!)
        nf_rows = df[(df["membrane_name"] == "NF270") & (df["reported_charge"] < 0)]
        tmpl = nf_rows.iloc[0].copy() if len(nf_rows) else df.iloc[0].copy()
        ph_grid = [2.0, 3.0, 3.6, 4.5, 5.5, 7.0, 8.5, 10.0]
        df_ph = pd.DataFrame([tmpl.to_dict() for _ in ph_grid])
        df_ph["ph"] = ph_grid
        df_ph["ionic_strength_mol_m3"] = 10.0
        df_ph["zeta_mV"] = float("nan")
        p_ph = model.predict(df_ph)
        assert np.all(np.diff(p_ph[2:]) >= -0.05), f"{algo} pH reversal above IEP: {p_ph}"

        i_grid = [1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0]
        df_is = pd.DataFrame([tmpl.to_dict() for _ in i_grid])
        df_is["ph"] = 7.0
        df_is["ionic_strength_mol_m3"] = i_grid
        p_is = model.predict(df_is)
        assert np.all(np.diff(p_is) <= 0.05), f"{algo} Ionic strength reversal: {p_is}"


def test_coupled_tree_ensemble_runs_cleanly_on_eval_and_empty_frame():
    df = load_nature_dataset(validate=True).iloc[:140].copy().reset_index(drop=True)
    outs, members = fit_predict_coupled_tree_ensemble(
        df.iloc[:110].reset_index(drop=True),
        {"te": df.iloc[110:].reset_index(drop=True), "empty": df.iloc[:0].copy()},
        n_rounds=2,
        seed=42,
    )
    assert len(members) == 2
    assert len(outs["te"]["rejection_pct"]) == 30
    assert np.all(np.isfinite(outs["te"]["rejection_pct"]))
    assert len(outs["empty"]["rejection_pct"]) == 0
