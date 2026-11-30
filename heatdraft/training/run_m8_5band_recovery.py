"""Milestone 8: Surgical 5-Band (0-20%, 20-40%, 40-60%, 60-80%, 80-100%) Low-Removal Recovery.

Directly addresses the exact structural failure modes diagnosed in the low-removal bands:
  1. Uncapped parallel NF matrix leakage (removed artificial f_mat = 0.45 floor)
  2. Confined dielectric eps* allowed to reach bulk water (78.0) in loose/wide pores
  3. Wide-pore #1A membrane scaling (up to 2.5 nm) + Z6 PFAS permeability/DOC/charge attenuation
  4. Strict training-fold-only 5-band inverse-frequency weighting (gamma sweep: 0.0, 0.50, 0.75)
  5. 100% FAIR apples-to-apples comparison against XGBoost, XGBoost (5-band weighted),
     Random Forest, Black-Box MLP, and Unconstrained Hybrid on the EXACT SAME 4,962-row
     corpus WITH r_bare and Single_salt!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.closures.zone_calibrator import (
    REMOVAL_BANDS_20PCT,
    compute_20pct_band_diagnostics,
    fit_zone_calibrator,
)
from heatdraft.data.loaders import load_nature_dataset, load_pfas_external_dataset
from heatdraft.data.open_loaders import (
    load_est_inorg_ions_dataset,
    load_est_single_salt_dataset,
    load_unified_troc_corpus,
    load_zenodo_2025_dataset,
)
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
from heatdraft.eval.evaluate_new_datasets import _ions_to_canonical_frame
from heatdraft.eval.metrics import compute_metrics, make_cv_splits
from heatdraft.routing.router import RegimeRouter
from heatdraft.training.ml_baselines import (
    fit_predict_blackbox_mlp,
    fit_predict_random_forest,
    fit_predict_unconstrained_residual_hybrid,
    fit_predict_xgboost,
)
from heatdraft.training.run_m6_zone_experiments import _ref_disjoint_split
from heatdraft.training.zone_trainer import (
    compute_5band_weights,
    evaluate_by_zone,
    train_zone_specialized_engine,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "runs" / "m8_5band_recovery"
OUT_JSON = OUT_DIR / "metrics.json"


def _eval_5band(
    y_true_pct: np.ndarray,
    y_pred_pct: np.ndarray,
    groups: np.ndarray,
    zone_ids: np.ndarray,
    abstain: np.ndarray | None = None,
) -> dict[str, Any]:
    m = np.isfinite(y_true_pct) & np.isfinite(y_pred_pct)
    if abstain is not None:
        m = m & (~abstain)
    yt, yp, gp, zn = y_true_pct[m], y_pred_pct[m], groups[m], zone_ids[m]
    res = compute_metrics(yt, yp, groups=gp, n_bootstrap=200)
    b20 = compute_20pct_band_diagnostics(yt, yp)
    res["bands_20pct"] = b20
    # Macro-5-Band MAE: unweighted mean across all populated 20% bands (exposes low-removal failure honestly!)
    band_maes = [v["mae"] for v in b20.values() if v["n"] > 0 and v["mae"] is not None]
    res["macro_5band_mae"] = round(float(np.mean(band_maes)), 2) if band_maes else None
    low_maes = [b20[k]["mae"] for k in ("0-20%", "20-40%", "40-60%") if b20[k]["n"] > 0 and b20[k]["mae"] is not None]
    res["low_0_60_macro_mae"] = round(float(np.mean(low_maes)), 2) if low_maes else None
    res["by_zone"] = evaluate_by_zone(yt, yp, zn)
    return res


def _pred(eng: SequentialMembraneEngine, cal: Any | None, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eng.eval()
    b = dataframe_to_batch(df, "cpu")
    with torch.no_grad():
        out = eng(b)
        rp = (100.0 * cal(out, b)).cpu().numpy() if cal is not None else out.rejection_pct.cpu().numpy()
    return rp, out.abstain.cpu().numpy().astype(bool), out.ledger["zone_id"].cpu().numpy().astype(int)


def _print_row(name: str, pack: dict[str, Any]) -> None:
    b = pack["bands_20pct"]
    parts = [f"{lbl}:—" if b[lbl]["n"] == 0 else f"{lbl}:{b[lbl]['mae']:4.1f}({b[lbl]['bias']:+5.1f})" for lbl, _, _ in REMOVAL_BANDS_20PCT]
    print(
        f"  {name:26s} | MAE={pack['mae']:5.2f} Macro5={pack['macro_5band_mae']:5.2f} R2={pack['r2']:+6.3f} | " + " | ".join(parts),
        flush=True,
    )


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_nat = load_nature_dataset(validate=True)
    df_trocs = load_unified_troc_corpus()
    df_pfas = load_pfas_external_dataset()
    df_ions = _ions_to_canonical_frame(load_est_inorg_ions_dataset())
    df_ss = _ions_to_canonical_frame(load_est_single_salt_dataset())
    df_zen = load_zenodo_2025_dataset()

    pfas_tr, pfas_hold = _ref_disjoint_split(df_pfas, holdout_frac=0.30, seed=42)
    ions_tr, ions_hold = _ref_disjoint_split(df_ions, holdout_frac=0.30, seed=42)
    hold_ion_refs = set(ions_hold["reference"].astype(str).str.strip().str.lower())
    ss_clean = df_ss[~df_ss["reference"].astype(str).str.strip().str.lower().isin(hold_ion_refs)].reset_index(drop=True)

    df_train = pd.concat([df_trocs, pfas_tr, ions_tr, ss_clean], ignore_index=True)
    holdouts = {
        "ions_unseen_refs_holdout": ions_hold,
        "pfas_unseen_refs_holdout": pfas_hold,
        "zenodo_2025_untouched": df_zen,
    }
    eval_plus_train = {"TRAIN_IN_SAMPLE": df_train, **holdouts}

    print(f"M8 Fair 5-Band Recovery | train={len(df_train)} (ALL models get exact same 4,962 rows + r_bare!)", flush=True)

    eng_pure = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter(learnable_sharpness=False))

    # 1. Train Physics models with gamma = 0.0, 0.50, 0.75 (5-band coverage sweep)
    phys_models: dict[str, tuple[SequentialMembraneEngine, Any | None]] = {}
    b_tr = dataframe_to_batch(df_train, "cpu")
    for gamma, lbl in ((0.0, "M8_Phys_Uncapped_g0.0"), (0.50, "M8_Phys_5Band_g0.50"), (0.75, "M8_Phys_5Band_g0.75")):
        eng = train_zone_specialized_engine(
            df_train,
            staged=True,
            enable_dual_pathway_nf=True,
            abraham_dropout_p=0.50,
            use_gate_weights=True,
            use_zone_balance=True,
            band_balance_gamma=gamma,
            val_early_stop=True,
            val_group_col="reference",
            mse_blend=0.45,
            hidden_dim=24,
            epochs_p1=110,
            epochs_p2=65,
            epochs_p3=30,
            lr=1.8e-2,
            prior_reg_weight=1.0e-4,
            seed=42,
        )
        phys_models[lbl] = (eng, None)
        if gamma == 0.50:
            cal_zpc = fit_zone_calibrator(eng, b_tr, mode="conditioned_zpc", reg_weight=1.5e-3)
            phys_models["M8_Phys_5Band_g0.50_ZPC"] = (eng, cal_zpc)
        print(f"  Trained {lbl}", flush=True)

    # 2. FAIR APPLES-TO-APPLES ML Baselines on EXACT SAME 4,962 rows + r_bare!
    w_5b_tr = compute_5band_weights(df_train["rejection_frac"].to_numpy(dtype=np.float64), gamma=0.50)
    fair_ml = {
        "FAIR_XGBoost": fit_predict_xgboost(df_train, eval_plus_train, seed=42),
        "FAIR_XGBoost_5BandW": fit_predict_xgboost(df_train, eval_plus_train, seed=42, sample_weight=w_5b_tr),
        "FAIR_RandomForest": fit_predict_random_forest(df_train, eval_plus_train, seed=42),
        "FAIR_BlackBoxMLP": fit_predict_blackbox_mlp(df_train, eval_plus_train, seed=42),
        "FAIR_UnconstrainedHybrid": fit_predict_unconstrained_residual_hybrid(df_train, eval_plus_train, seed=42),
    }

    report: dict[str, Any] = {"multicorpus_fair": {}, "nature_cv_5band": {}}
    for dkey, df_e in eval_plus_train.items():
        yt = 100.0 * df_e["rejection_frac"].to_numpy(dtype=np.float64)
        gp = df_e["inchikey"].to_numpy()
        p_pure, abst, zn = _pred(eng_pure, None, df_e)
        dpack = {"Pure_Physics": _eval_5band(yt, p_pure, gp, zn, abst)}
        for mlbl, (eng, cal) in phys_models.items():
            pm, _, zm = _pred(eng, cal, df_e)
            dpack[mlbl] = _eval_5band(yt, pm, gp, zm, abst)
        for blbl, bdict in fair_ml.items():
            dpack[blbl] = _eval_5band(yt, bdict[dkey], gp, zn, abst)

        print(f"\n================ [{dkey}] (Fair 5-Band Comparison) ================", flush=True)
        for k, v in dpack.items():
            _print_row(k, v)
        report["multicorpus_fair"][dkey] = dpack

    # ==========================================================================
    # PART 2: Nature 5-Fold Molecule-Disjoint & 5-Fold Reference-Disjoint CV (5-Band Sweep)
    # ==========================================================================
    y_all = 100.0 * df_nat["rejection_frac"].to_numpy(dtype=np.float64)
    grp_all = df_nat["inchikey"].to_numpy()
    p_pure_nat, _, zn_pure_nat = _pred(eng_pure, None, df_nat)

    for proto in ("molecule", "reference"):
        splits = make_cv_splits(df_nat, proto)
        gcol = "inchikey" if proto == "molecule" else "reference"
        oof_idx, oof_z = [], []
        oof_m: dict[str, list[np.ndarray]] = {
            "Pure_Physics": [],
            "M8_Phys_Uncapped_g0.0": [],
            "M8_Phys_5Band_g0.50": [],
            "M8_Phys_5Band_g0.75": [],
            "FAIR_XGBoost": [],
            "FAIR_XGBoost_5BandW": [],
        }
        for fi, (tr_idx, te_idx, _) in enumerate(splits):
            df_tr = df_nat.iloc[tr_idx].reset_index(drop=True)
            df_te = df_nat.iloc[te_idx].reset_index(drop=True)
            oof_idx.append(te_idx)
            oof_m["Pure_Physics"].append(p_pure_nat[te_idx])

            for gamma, mlbl in ((0.0, "M8_Phys_Uncapped_g0.0"), (0.50, "M8_Phys_5Band_g0.50"), (0.75, "M8_Phys_5Band_g0.75")):
                eng = train_zone_specialized_engine(
                    df_tr,
                    staged=True,
                    enable_dual_pathway_nf=True,
                    abraham_dropout_p=0.50,
                    use_gate_weights=True,
                    use_zone_balance=True,
                    band_balance_gamma=gamma,
                    val_early_stop=True,
                    val_group_col=gcol,
                    mse_blend=0.45,
                    hidden_dim=24,
                    epochs_p1=80,
                    epochs_p2=45,
                    epochs_p3=20,
                    lr=1.8e-2,
                    prior_reg_weight=1.0e-4,
                    seed=42 + fi,
                )
                pm, _, zm = _pred(eng, None, df_te)
                oof_m[mlbl].append(pm)
                if gamma == 0.50:
                    oof_z.append(zm)

            w5 = compute_5band_weights(df_tr["rejection_frac"].to_numpy(dtype=np.float64), gamma=0.50)
            oof_m["FAIR_XGBoost"].append(fit_predict_xgboost(df_tr, {"te": df_te}, seed=42 + fi)["te"])
            oof_m["FAIR_XGBoost_5BandW"].append(fit_predict_xgboost(df_tr, {"te": df_te}, seed=42 + fi, sample_weight=w5)["te"])

        idx_c = np.concatenate(oof_idx)
        yt_c, gp_c, zn_c = y_all[idx_c], grp_all[idx_c], np.concatenate(oof_z)
        ppack = {mk: _eval_5band(yt_c, np.concatenate(mv), gp_c, zn_c) for mk, mv in oof_m.items()}
        print(f"\n================ Nature CV [{proto}] (5-Band Recovery Sweep) ================", flush=True)
        for k, v in ppack.items():
            _print_row(k, v)
        report["nature_cv_5band"][proto] = ppack

    report["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDONE in {report['elapsed_sec']}s! Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
