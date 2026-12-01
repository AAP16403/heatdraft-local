"""Milestone 8: Surgical 5-Band (0-20%, 20-40%, 40-60%, 60-80%, 80-100%) Low-Removal Recovery.

Directly addresses the exact structural failure modes diagnosed in the low-removal bands:
  1. Uncapped parallel NF matrix leakage (removed artificial f_mat = 0.45 floor)
  2. Confined dielectric eps* allowed to reach bulk water (78.0) in loose/wide pores
  3. Wide-pore #1A membrane scaling (up to 2.5 nm) + Z6 PFAS permeability/DOC/charge attenuation
  4. Strict training-fold-only 5-band inverse-frequency weighting (gamma sweep: 0.0, 0.50, 0.75)
  5. Fair apples-to-apples comparison against XGBoost, XGBoost (5-band weighted),
     Random Forest, Black-Box MLP, and Unconstrained Hybrid on the exact same corpus
     (all baselines now receive full physical features, missingness masks, and T3/NaN filtering).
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
from heatdraft.eval.metrics import CV_GROUP_COLUMNS, compute_metrics, cv_group_labels, make_cv_splits
from heatdraft.routing.router import RegimeRouter
from heatdraft.training.ml_baselines import (
    fit_predict_blackbox_mlp,
    fit_predict_random_forest,
    fit_predict_unconstrained_residual_hybrid,
    fit_predict_xgboost,
)
from heatdraft.training.run_m6_zone_experiments import _norm_ref, _ref_disjoint_split, run_suite_d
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

    # Compute macro-5-band MAE on UNROUNDED per-band errors & flag low-n (<5) bands (fixes P-193)
    raw_band_maes: dict[str, float] = {}
    low_n_bands: list[str] = []
    for lbl, lo, hi in REMOVAL_BANDS_20PCT:
        bm = (yt < hi) if lo <= 0.0 else ((yt >= lo) & (yt < hi))
        n_b = int(np.sum(bm))
        if n_b > 0:
            raw_band_maes[lbl] = float(np.mean(np.abs(yp[bm] - yt[bm])))
            if n_b < 5:
                low_n_bands.append(lbl)

    res["macro_5band_mae"] = round(float(np.mean(list(raw_band_maes.values()))), 2) if raw_band_maes else None
    min5_vals = [raw_band_maes[lbl] for lbl in raw_band_maes if lbl not in low_n_bands]
    res["macro_5band_mae_min5"] = round(float(np.mean(min5_vals)), 2) if min5_vals else None
    res["low_n_bands_lt5"] = low_n_bands
    low_vals = [raw_band_maes[k] for k in ("0-20%", "20-40%", "40-60%") if k in raw_band_maes]
    res["low_0_60_macro_mae"] = round(float(np.mean(low_vals)), 2) if low_vals else None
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
    parts = [
        f"{lbl}:—" if (b[lbl]["n"] == 0 or b[lbl]["mae"] is None or b[lbl]["bias"] is None)
        else f"{lbl}:{b[lbl]['mae']:4.1f}({b[lbl]['bias']:+5.1f})"
        for lbl, _, _ in REMOVAL_BANDS_20PCT
    ]
    mae_s = f"{pack['mae']:5.2f}" if pack.get("mae") is not None else "  N/A"
    m5_s = f"{pack['macro_5band_mae']:5.2f}" if pack.get("macro_5band_mae") is not None else "  N/A"
    r2_s = f"{pack['r2']:+6.3f}" if pack.get("r2") is not None else "   N/A"
    print(
        f"  {name:26s} | MAE={mae_s} Macro5={m5_s} R2={r2_s} | " + " | ".join(parts),
        flush=True,
    )


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_nat = load_nature_dataset(validate=True)
    df_trocs = load_unified_troc_corpus()
    df_pfas = load_pfas_external_dataset(uncensored_only=True, verify_sha256=True, validate=True)
    df_ions = _ions_to_canonical_frame(load_est_inorg_ions_dataset())
    df_ss = _ions_to_canonical_frame(load_est_single_salt_dataset())
    df_zen = load_zenodo_2025_dataset()

    pfas_tr, pfas_hold = _ref_disjoint_split(df_pfas, holdout_frac=0.30, seed=42)
    ions_tr, ions_hold = _ref_disjoint_split(df_ions, holdout_frac=0.30, seed=42)
    # Strict NFKC dedup against BOTH ions_hold and ions_tr (fixes P-194)
    all_ion_refs_nfkc = {
        _norm_ref(r).lower() for r in pd.concat([ions_hold["reference"], ions_tr["reference"]], ignore_index=True)
    }
    ss_refs_nfkc = df_ss["reference"].map(lambda r: _norm_ref(r).lower())
    ss_clean = df_ss[~ss_refs_nfkc.isin(all_ion_refs_nfkc)].reset_index(drop=True)

    df_train = pd.concat([df_trocs, pfas_tr, ions_tr, ss_clean], ignore_index=True)

    # Strict ref-disjoint split inside df_train for OOF ZPC calibration (fixes P-149)
    tr_fit, tr_cal = _ref_disjoint_split(df_trocs, holdout_frac=0.18, seed=43)
    pf_fit, pf_cal = _ref_disjoint_split(pfas_tr, holdout_frac=0.18, seed=43)
    io_fit, io_cal = _ref_disjoint_split(ions_tr, holdout_frac=0.18, seed=43)
    ss_fit, ss_cal = _ref_disjoint_split(ss_clean, holdout_frac=0.18, seed=43)
    df_fit_cal = pd.concat([tr_fit, pf_fit, io_fit, ss_fit], ignore_index=True)
    df_oof_cal = pd.concat([tr_cal, pf_cal, io_cal, ss_cal], ignore_index=True)

    holdouts = {
        "ions_unseen_refs_holdout": ions_hold,
        "pfas_unseen_refs_holdout": pfas_hold,
        "zenodo_2025_untouched": df_zen,
    }
    eval_plus_train = {"TRAIN_POOL_EVAL": df_train, **holdouts}

    print(
        f"M8 Fair 5-Band Recovery | train={len(df_train):,} rows "
        f"(ALL models receive identical {len(df_train):,} rows + full physical features & r_bare)",
        flush=True,
    )

    eng_pure = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter(learnable_sharpness=False))

    # 1. Train Physics models with gamma = 0.0, 0.50, 0.75 (5-band coverage sweep)
    phys_models: dict[str, tuple[SequentialMembraneEngine, Any | None]] = {}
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
        print(f"  Trained {lbl}", flush=True)

    # Fit OOF ZPC strictly on held-out df_oof_cal predictions of eng_fit (zero in-sample leakage, P-149)
    eng_for_zpc = train_zone_specialized_engine(
        df_fit_cal,
        staged=True,
        enable_dual_pathway_nf=True,
        abraham_dropout_p=0.50,
        use_gate_weights=True,
        use_zone_balance=True,
        band_balance_gamma=0.50,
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
    cal_zpc = fit_zone_calibrator(eng_for_zpc, dataframe_to_batch(df_oof_cal, "cpu"), mode="conditioned_zpc", reg_weight=1.5e-3)
    phys_models["M8_Phys_5Band_g0.50_ZPC"] = (eng_for_zpc, cal_zpc)
    print("  Trained M8_Phys_5Band_g0.50_ZPC (strict OOF calibrator fit)", flush=True)

    # Save versioned M8 checkpoint (fixes P-189, P-176)
    torch.save(
        {
            "format_version": 2,
            "architecture": "zone_specialized",
            "closures_kwargs": {
                "hidden_dim": 24,
                "dropout": 0.15,
                "abraham_dropout_p": 0.50,
                "enable_dual_pathway_nf": True,
            },
            "router_kwargs": {"temperature": 0.5, "learnable_sharpness": False},
            "model_state_dict": phys_models["M8_Phys_5Band_g0.50"][0].state_dict(),
        },
        OUT_DIR / "m8_5band_g050.pt",
    )

    # 2. Fair apples-to-apples ML baselines on identical df_train rows
    w_5b_tr = compute_5band_weights(df_train["rejection_frac"].to_numpy(dtype=np.float64), gamma=0.50)
    fair_ml = {
        "FAIR_XGBoost": fit_predict_xgboost(df_train, eval_plus_train, seed=42),
        "FAIR_XGBoost_5BandW": fit_predict_xgboost(df_train, eval_plus_train, seed=42, sample_weight=w_5b_tr),
        "FAIR_RandomForest": fit_predict_random_forest(df_train, eval_plus_train, seed=42),
        "FAIR_BlackBoxMLP": fit_predict_blackbox_mlp(df_train, eval_plus_train, seed=42),
        "FAIR_UnconstrainedHybrid": fit_predict_unconstrained_residual_hybrid(df_train, eval_plus_train, seed=42),
    }

    report: dict[str, Any] = {
        "dataset_notes": {
            "train_rows": int(len(df_train)),
            "train_pool_eval_note": (
                "TRAIN_POOL_EVAL includes 84% gradient-fit + 16% internal early-stopping rows for physics models; "
                "use holdouts for generalization claims."
            ),
            "zenodo_2025_overlap_note": (
                "Zenodo 2025 is excluded from training, but shares 6/12 compounds with Unified TrOCs, "
                "2/12 (PFBS, PFOS) with PFAS, and 3/3 commercial membranes (external-study evaluation, not compound-disjoint)."
            ),
        },
        "multicorpus_fair": {},
        "nature_cv_5band": {},
    }
    for dkey, df_e in eval_plus_train.items():
        yt = 100.0 * df_e["rejection_frac"].to_numpy(dtype=np.float64)
        gp = cv_group_labels(df_e, "inchikey")
        p_pure, abst, zn = _pred(eng_pure, None, df_e)
        # Uniform pure-physics zone_id `zn` across all models in the same table (P-184)
        dpack = {"Pure_Physics": _eval_5band(yt, p_pure, gp, zn, abst)}
        for mlbl, (eng, cal) in phys_models.items():
            pm, _, _ = _pred(eng, cal, df_e)
            dpack[mlbl] = _eval_5band(yt, pm, gp, zn, abst)
        for blbl, bdict in fair_ml.items():
            dpack[blbl] = _eval_5band(yt, bdict[dkey], gp, zn, abst)

        print(f"\n================ [{dkey}] (Fair 5-Band Comparison) ================", flush=True)
        for k, v in dpack.items():
            _print_row(k, v)
        report["multicorpus_fair"][dkey] = dpack

    # Physical monotonicity & 12-membrane r_p audit on M8_Phys_5Band_g0.50 (fixes P-189)
    report["physical_audit_m8_g050"] = run_suite_d(df_nat, phys_models["M8_Phys_5Band_g0.50"][0])

    # ==========================================================================
    # PART 2: Nature Internal CV (Molecule, Membrane LOMO, Reference) — 5-Band Sweep
    # ==========================================================================
    y_all = 100.0 * df_nat["rejection_frac"].to_numpy(dtype=np.float64)
    grp_all = cv_group_labels(df_nat, "inchikey")
    p_pure_nat, _, zn_pure_nat = _pred(eng_pure, None, df_nat)

    for proto in ("molecule", "membrane_lomo", "reference"):
        splits = make_cv_splits(df_nat, proto)
        gcol = CV_GROUP_COLUMNS[proto]
        oof_idx = []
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
                pm, _, _ = _pred(eng, None, df_te)
                oof_m[mlbl].append(pm)

            w5 = compute_5band_weights(df_tr["rejection_frac"].to_numpy(dtype=np.float64), gamma=0.50)
            oof_m["FAIR_XGBoost"].append(fit_predict_xgboost(df_tr, {"te": df_te}, seed=42 + fi)["te"])
            oof_m["FAIR_XGBoost_5BandW"].append(fit_predict_xgboost(df_tr, {"te": df_te}, seed=42 + fi, sample_weight=w5)["te"])

        idx_c = np.concatenate(oof_idx)
        yt_c, gp_c, zn_c = y_all[idx_c], grp_all[idx_c], zn_pure_nat[idx_c]
        ppack = {mk: _eval_5band(yt_c, np.concatenate(mv), gp_c, zn_c) for mk, mv in oof_m.items()}
        print(f"\n================ Nature CV [{proto}] (5-Band Recovery Sweep) ================", flush=True)
        for k, v in ppack.items():
            _print_row(k, v)
        report["nature_cv_5band"][proto] = ppack

    report["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nDONE in {report['elapsed_sec']}s! Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
