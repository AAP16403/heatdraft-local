"""Milestone 6: Comprehensive Q1 Multi-Combination Zone-Wise Physics & ML Benchmark Suite.

Executes 4 controlled scientific suites with zero data leakage and strict untouched holdouts:

  Suite A — Controlled Architecture Ablation & ML Head-to-Head on Nature paper.xlsx
            (5-Fold Molecule-Disjoint, 18-Fold Membrane LOMO, 5-Fold Reference-Disjoint):
            Compares:
              - C0: Constant Median
              - C1: Pure Sequential Physics (0 ML)
              - C2: Global Bounded ML Closures (HeatDraft v2.0)
              - C3a: Zone-Wise Experts Only (no dual-pathway NF, joint training)
              - C3b: Zone-Wise + Parallel NF Matrix SD Leakage (joint training)
              - C3c: Zone-Wise + Dual-Pathway NF + Staged Zone Optimization + Abraham-Dropout (HeatDraft v2.1)
              - B1: Black-Box XGBoost
              - B2: Black-Box Random Forest
              - B3: Black-Box PyTorch MLP
              - B4: Unconstrained Physics + Neural Residual Hybrid (R_phys + f_ML)

  Suite B — Pure Organic-Trained Zero-Shot Cross-Domain Transfer
            (Trained ONLY on Deduplicated Unified TrOCs = ES&T 2024 + Nature, 2,231 rows
             with real measured T, J_w, u, A — ZERO PFAS & ZERO Inorganic Ions in training!):
            Evaluated zero-shot on ALL 2,167 PFAS, ALL 941 Inorganic Ions, ALL 120 Zenodo 2025 CECs
            vs Pure Physics, Global ML v2.0, XGBoost, Random Forest, Black-Box MLP, Unconstrained Hybrid.

  Suite C — Full Multi-Corpus Gate-Conditioned Zone-Wise Training (HeatDraft v2.2)
            Trained on Unified TrOCs + 70% Ref-Disjoint ES&T 2023 Ions + 70% Ref-Disjoint Tomsovic PFAS.
            Evaluated on STRICT UNTOUCHED HOLDOUTS:
              1. Unseen-Reference PFAS Holdout (30% unseen labs/papers)
              2. Unseen-Reference Inorganic Ions Holdout (30% unseen labs/papers)
              3. 100% Untouched Zenodo 2025 CECs (120 rows, never in any training pool)
            Includes Zone-by-Zone (Z1-Z7) metrics + Zone-Calibrated 80% Split Conformal Intervals
            + Head-to-Head comparison against Multi-Corpus XGBoost, RF, MLP, and Unconstrained Hybrid.

  Suite D — Physical Sanity, Monotonicity & Learned Microstructure Verification
            (pH crossing IEP, Ionic Strength Donnan screening, Pressure/Flux rollover,
             and learned r_p_eff vs independent literature radii for 12 commercial membranes).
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
from heatdraft.closures.ml_closures import BoundedMLClosures
from heatdraft.closures.zone_closures import ZoneSpecializedClosures
from heatdraft.data.loaders import load_nature_dataset, load_pfas_external_dataset
from heatdraft.data.membrane_registry import lookup_membrane
from heatdraft.data.open_loaders import (
    load_est_inorg_ions_dataset,
    load_unified_troc_corpus,
    load_zenodo_2025_dataset,
)
from heatdraft.engine import ZONE_NAMES, SequentialMembraneEngine, dataframe_to_batch
from heatdraft.eval.evaluate_new_datasets import _ions_to_canonical_frame
from heatdraft.eval.metrics import compute_metrics, constant_baseline_oof, make_cv_splits
from heatdraft.routing.router import RegimeRouter
from heatdraft.training.ml_baselines import (
    fit_predict_blackbox_mlp,
    fit_predict_random_forest,
    fit_predict_unconstrained_residual_hybrid,
    fit_predict_xgboost,
)
from heatdraft.training.run_m3_ml_closures import train_ml_closures_fold
from heatdraft.training.zone_trainer import (
    calibrate_zone_conformal,
    evaluate_by_zone,
    evaluate_zone_conformal,
    train_zone_specialized_engine,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "runs" / "m6_zone_experiments"


def _predict_engine(engine: SequentialMembraneEngine, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    engine.eval()
    batch = dataframe_to_batch(df, device="cpu")
    with torch.no_grad():
        out = engine(batch)
    return (
        out.rejection_pct.cpu().numpy(),
        out.abstain.cpu().numpy().astype(bool),
        out.ledger["zone_id"].cpu().numpy().astype(int),
    )


def _metric_pack(
    y_true_pct: np.ndarray,
    y_pred_pct: np.ndarray,
    groups: np.ndarray,
    zone_ids: np.ndarray,
    abstain: np.ndarray | None = None,
) -> dict[str, Any]:
    mask = np.isfinite(y_true_pct) & np.isfinite(y_pred_pct)
    if abstain is not None:
        mask = mask & (~abstain)
    yt = y_true_pct[mask]
    yp = y_pred_pct[mask]
    gp = groups[mask]
    zn = zone_ids[mask]
    m = compute_metrics(yt, yp, groups=gp, n_bootstrap=300)
    m["by_zone"] = evaluate_by_zone(yt, yp, zn)
    return m


def _ref_disjoint_split(df: pd.DataFrame, holdout_frac: float = 0.30, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic paper/reference-disjoint split (zero shared references between train and holdout)."""
    refs = sorted(df["reference"].astype(str).str.strip().unique())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(refs))
    n_hold = max(1, int(round(len(refs) * holdout_frac)))
    hold_refs = {refs[i] for i in perm[:n_hold]}
    is_hold = df["reference"].astype(str).str.strip().isin(hold_refs)
    return df[~is_hold].reset_index(drop=True), df[is_hold].reset_index(drop=True)


def _compact_summary(m: dict[str, Any]) -> str:
    b0 = (m.get("bands") or {}).get("0-20%", {}).get("bias", float("nan"))
    return f"MAE={m['mae']:5.2f} CI=[{m['mae_ci95'][0]:4.1f},{m['mae_ci95'][1]:4.1f}] bias={m['bias']:+5.2f} R2={m['r2']:+6.3f} <=20pp={m['within_20pp']:4.1f}% b0-20={b0:+5.1f}"


# ==============================================================================
# SUITE A: Controlled Architecture Ablation + ML Baselines on Nature CV
# ==============================================================================
def run_suite_a(df_nat: pd.DataFrame, seed: int = 42) -> dict[str, Any]:
    print("\n================ SUITE A: Nature Internal CV (Ablation + ML Baselines) ================", flush=True)
    y_all = 100.0 * df_nat["rejection_frac"].to_numpy(dtype=np.float64)
    grp_all = df_nat["inchikey"].to_numpy()
    eng_pure = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter(learnable_sharpness=False))
    pure_pred_all, pure_abs_all, pure_zones_all = _predict_engine(eng_pure, df_nat)

    suite_a: dict[str, Any] = {}
    for proto in ("molecule", "membrane_lomo", "reference"):
        splits = make_cv_splits(df_nat, proto)
        print(f"\n--- Suite A [{proto}] ({len(splits)} folds) ---", flush=True)
        yt_c, yp_med, grp_c = constant_baseline_oof(df_nat, splits, stat="median")

        model_names = (
            "C1_pure_physics",
            "C2_global_ml_v20",
            "C3a_zone_joint_no_dual",
            "C3b_zone_dual_joint",
            "C3c_zone_dual_staged_v21",
            "B1_xgboost",
            "B2_random_forest",
            "B3_blackbox_mlp",
            "B4_unconstrained_hybrid",
        )
        oof_preds: dict[str, list[np.ndarray]] = {k: [] for k in model_names}
        oof_true: list[np.ndarray] = []
        oof_grp: list[np.ndarray] = []
        oof_zone: list[np.ndarray] = []

        # Keep 18-fold LOMO runtime crisp while still full-ablation on 5-fold Molecule & Reference
        run_ablations = proto != "membrane_lomo"
        ep_scale = 0.65 if proto == "membrane_lomo" else 0.85
        active_models = model_names if run_ablations else (
            "C1_pure_physics",
            "C2_global_ml_v20",
            "C3c_zone_dual_staged_v21",
            "B1_xgboost",
            "B2_random_forest",
            "B3_blackbox_mlp",
            "B4_unconstrained_hybrid",
        )
        for fi, (tr_idx, te_idx, _fname) in enumerate(splits):
            tf0 = time.time()
            df_tr = df_nat.iloc[tr_idx].reset_index(drop=True)
            df_te = df_nat.iloc[te_idx].reset_index(drop=True)
            oof_true.append(y_all[te_idx])
            oof_grp.append(grp_all[te_idx])
            oof_zone.append(pure_zones_all[te_idx])

            # C1 Pure Physics
            oof_preds["C1_pure_physics"].append(pure_pred_all[te_idx])

            # C2 Global BoundedMLClosures (v2.0)
            tr_batch = dataframe_to_batch(df_tr, "cpu")
            eng_c2 = train_ml_closures_fold(
                tr_batch, df_tr["inchikey"].to_numpy(), epochs=int(64 * ep_scale), seed=seed + fi
            )
            oof_preds["C2_global_ml_v20"].append(_predict_engine(eng_c2, df_te)[0])

            if run_ablations:
                # C3a Zone Experts Only (no dual-pathway NF, joint)
                eng_c3a = train_zone_specialized_engine(
                    df_tr,
                    staged=False,
                    enable_dual_pathway_nf=False,
                    abraham_dropout_p=0.50,
                    epochs_p1=int(50 * ep_scale),
                    epochs_p2=int(20 * ep_scale),
                    seed=seed + fi,
                )
                oof_preds["C3a_zone_joint_no_dual"].append(_predict_engine(eng_c3a, df_te)[0])

                # C3b Zone + Dual-Pathway NF (joint)
                eng_c3b = train_zone_specialized_engine(
                    df_tr,
                    staged=False,
                    enable_dual_pathway_nf=True,
                    abraham_dropout_p=0.50,
                    epochs_p1=int(50 * ep_scale),
                    epochs_p2=int(20 * ep_scale),
                    seed=seed + fi,
                )
                oof_preds["C3b_zone_dual_joint"].append(_predict_engine(eng_c3b, df_te)[0])

            # C3c Full HeatDraft v2.1 (Zone + Dual-Pathway NF + Staged Zone Refinement + Abraham Dropout)
            eng_c3c = train_zone_specialized_engine(
                df_tr,
                staged=True,
                enable_dual_pathway_nf=True,
                abraham_dropout_p=0.50,
                epochs_p1=int(50 * ep_scale),
                epochs_p2=int(28 * ep_scale),
                epochs_p3=int(14 * ep_scale),
                seed=seed + fi,
            )
            oof_preds["C3c_zone_dual_staged_v21"].append(_predict_engine(eng_c3c, df_te)[0])

            # B1-B4 Black-Box & Unconstrained Hybrid ML Baselines
            ev_map = {"te": df_te}
            oof_preds["B1_xgboost"].append(fit_predict_xgboost(df_tr, ev_map, seed=seed + fi)["te"])
            oof_preds["B2_random_forest"].append(fit_predict_random_forest(df_tr, ev_map, seed=seed + fi)["te"])
            oof_preds["B3_blackbox_mlp"].append(fit_predict_blackbox_mlp(df_tr, ev_map, seed=seed + fi)["te"])
            oof_preds["B4_unconstrained_hybrid"].append(
                fit_predict_unconstrained_residual_hybrid(df_tr, ev_map, seed=seed + fi)["te"]
            )
            if (fi + 1) % 3 == 0 or (fi + 1) == len(splits) or fi == 0:
                print(f"    [{proto}] fold {fi + 1}/{len(splits)} done ({time.time() - tf0:.1f}s)", flush=True)

        yt_cat = np.concatenate(oof_true)
        gp_cat = np.concatenate(oof_grp)
        zn_cat = np.concatenate(oof_zone)

        proto_res: dict[str, Any] = {
            "C0_constant_median": _metric_pack(yt_c, yp_med, grp_c, zn_cat),
        }
        print(f"  {'C0_constant_median':26s}: {_compact_summary(proto_res['C0_constant_median'])}", flush=True)
        for mname in active_models:
            yp_cat = np.concatenate(oof_preds[mname])
            proto_res[mname] = _metric_pack(yt_cat, yp_cat, gp_cat, zn_cat)
            print(f"  {mname:26s}: {_compact_summary(proto_res[mname])}", flush=True)

        suite_a[proto] = proto_res
    return suite_a


# ==============================================================================
# SUITE B: Pure Organic-Trained Zero-Shot OOD Transfer (Unified TrOCs -> All OOD)
# ==============================================================================
def run_suite_b(
    df_trocs: pd.DataFrame,
    df_pfas: pd.DataFrame,
    df_ions_canon: pd.DataFrame,
    df_zen: pd.DataFrame,
    seed: int = 42,
) -> dict[str, Any]:
    print("\n================ SUITE B: Pure Organic-Trained Zero-Shot OOD Transfer ================", flush=True)
    eval_sets = {
        "tomsovic_2026_pfas_all": df_pfas,
        "est_2023_inorg_ions_all": df_ions_canon,
        "zenodo_2025_cecs_all": df_zen,
    }

    # Train all models STRICTLY on deduplicated Unified TrOCs (2,231 organic rows; 0 PFAS, 0 inorganic ions)
    eng_pure = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter(learnable_sharpness=False))
    eng_c2 = train_ml_closures_fold(
        dataframe_to_batch(df_trocs, "cpu"), df_trocs["inchikey"].to_numpy(), epochs=100, seed=seed
    )
    eng_c4 = train_zone_specialized_engine(
        df_trocs,
        staged=True,
        enable_dual_pathway_nf=True,
        abraham_dropout_p=0.50,
        use_gate_weights=True,
        use_zone_balance=True,
        epochs_p1=90,
        epochs_p2=55,
        epochs_p3=25,
        seed=seed,
    )

    xgb_p = fit_predict_xgboost(df_trocs, eval_sets, seed=seed)
    rf_p = fit_predict_random_forest(df_trocs, eval_sets, seed=seed)
    mlp_p = fit_predict_blackbox_mlp(df_trocs, eval_sets, seed=seed)
    hyb_p = fit_predict_unconstrained_residual_hybrid(df_trocs, eval_sets, seed=seed)

    suite_b: dict[str, Any] = {}
    for dkey, df_e in eval_sets.items():
        yt = 100.0 * df_e["rejection_frac"].to_numpy(dtype=np.float64)
        gp = df_e["inchikey"].to_numpy()
        p_pure, abst, zn = _predict_engine(eng_pure, df_e)
        p_c2, _, _ = _predict_engine(eng_c2, df_e)
        p_c4, _, zn_c4 = _predict_engine(eng_c4, df_e)

        valid = (~abst) & np.isfinite(yt)
        oracle_med = np.full_like(yt, float(np.median(yt[valid])))

        d_res = {
            "n_total": int(len(df_e)),
            "n_scored": int(np.sum(valid)),
            "C0_oracle_median": _metric_pack(yt, oracle_med, gp, zn, abst),
            "C1_pure_physics": _metric_pack(yt, p_pure, gp, zn, abst),
            "C2_global_ml_v20": _metric_pack(yt, p_c2, gp, zn, abst),
            "C4_zone_staged_organics": _metric_pack(yt, p_c4, gp, zn_c4, abst),
            "B1_xgboost": _metric_pack(yt, xgb_p[dkey], gp, zn, abst),
            "B2_random_forest": _metric_pack(yt, rf_p[dkey], gp, zn, abst),
            "B3_blackbox_mlp": _metric_pack(yt, mlp_p[dkey], gp, zn, abst),
            "B4_unconstrained_hybrid": _metric_pack(yt, hyb_p[dkey], gp, zn, abst),
        }
        print(f"\n--- Suite B Zero-Shot [{dkey}] (scored={d_res['n_scored']}/{d_res['n_total']}) ---", flush=True)
        for mk in (
            "C0_oracle_median",
            "C1_pure_physics",
            "C2_global_ml_v20",
            "C4_zone_staged_organics",
            "B1_xgboost",
            "B2_random_forest",
            "B3_blackbox_mlp",
            "B4_unconstrained_hybrid",
        ):
            print(f"  {mk:26s}: {_compact_summary(d_res[mk])}", flush=True)
        suite_b[dkey] = d_res

    return suite_b


# ==============================================================================
# SUITE C: Full Multi-Corpus Gate-Conditioned Zone-Wise Training (HeatDraft v2.2)
# ==============================================================================
def run_suite_c(
    df_trocs: pd.DataFrame,
    df_pfas: pd.DataFrame,
    df_ions_canon: pd.DataFrame,
    df_zen: pd.DataFrame,
    seed: int = 42,
) -> tuple[dict[str, Any], SequentialMembraneEngine]:
    print("\n================ SUITE C: Multi-Corpus Gate-Conditioned Zone-Wise Training (v2.2) ================", flush=True)
    # Strict paper/reference-disjoint 70/30 holdouts on PFAS & Inorganic Ions; Zenodo 2025 100% untouched!
    pfas_tr, pfas_hold = _ref_disjoint_split(df_pfas, holdout_frac=0.30, seed=seed)
    ions_tr, ions_hold = _ref_disjoint_split(df_ions_canon, holdout_frac=0.30, seed=seed)

    # Also reserve a clean 18% ref-disjoint calibration slice inside training for honest zone conformal intervals!
    trocs_fit, trocs_cal = _ref_disjoint_split(df_trocs, holdout_frac=0.18, seed=seed + 1)
    pfas_fit, pfas_cal = _ref_disjoint_split(pfas_tr, holdout_frac=0.18, seed=seed + 1)
    ions_fit, ions_cal = _ref_disjoint_split(ions_tr, holdout_frac=0.18, seed=seed + 1)

    df_fit = pd.concat([trocs_fit, pfas_fit, ions_fit], ignore_index=True)
    df_cal = pd.concat([trocs_cal, pfas_cal, ions_cal], ignore_index=True)
    df_train_full = pd.concat([df_trocs, pfas_tr, ions_tr], ignore_index=True)

    print(
        f"Multi-corpus train_full={len(df_train_full)} (TrOCs={len(df_trocs)}, PFAS_tr={len(pfas_tr)}, Ions_tr={len(ions_tr)})",
        flush=True,
    )
    print(
        f"Strict untouched holdouts: PFAS_unseen_refs={len(pfas_hold)}, Ions_unseen_refs={len(ions_hold)}, Zenodo_2025={len(df_zen)}",
        flush=True,
    )

    holdouts = {
        "pfas_unseen_refs_holdout": pfas_hold,
        "ions_unseen_refs_holdout": ions_hold,
        "zenodo_2025_untouched": df_zen,
    }

    # 1. Calibrate honest zone-wise split conformal intervals using fit -> cal split (zero holdout leakage!)
    eng_cal_model = train_zone_specialized_engine(
        df_fit,
        staged=True,
        enable_dual_pathway_nf=True,
        abraham_dropout_p=0.50,
        use_gate_weights=True,
        use_zone_balance=True,
        epochs_p1=85,
        epochs_p2=55,
        epochs_p3=25,
        seed=seed,
    )
    p_cal, abs_cal, z_cal = _predict_engine(eng_cal_model, df_cal)
    y_cal = 100.0 * df_cal["rejection_frac"].to_numpy(dtype=np.float64)
    v_cal = (~abs_cal) & np.isfinite(y_cal)
    zone_conformal_cal = calibrate_zone_conformal(y_cal[v_cal], p_cal[v_cal], z_cal[v_cal], alpha=0.20)
    print("Calibrated Zone 80% Conformal Half-Widths:", zone_conformal_cal["per_zone_half_width_pp"], flush=True)

    # 2. Train final models on df_train_full (still ZERO Zenodo, ZERO holdout PFAS refs, ZERO holdout Ion refs!)
    eng_pure = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter(learnable_sharpness=False))
    eng_c2_mc = train_ml_closures_fold(
        dataframe_to_batch(df_train_full, "cpu"), df_train_full["inchikey"].to_numpy(), epochs=100, seed=seed
    )
    eng_c5_v22 = train_zone_specialized_engine(
        df_train_full,
        staged=True,
        enable_dual_pathway_nf=True,
        abraham_dropout_p=0.50,
        use_gate_weights=True,
        use_zone_balance=True,
        epochs_p1=95,
        epochs_p2=60,
        epochs_p3=30,
        seed=seed,
    )

    xgb_p = fit_predict_xgboost(df_train_full, holdouts, seed=seed)
    rf_p = fit_predict_random_forest(df_train_full, holdouts, seed=seed)
    mlp_p = fit_predict_blackbox_mlp(df_train_full, holdouts, seed=seed)
    hyb_p = fit_predict_unconstrained_residual_hybrid(df_train_full, holdouts, seed=seed)

    suite_c: dict[str, Any] = {
        "split_sizes": {
            "train_total": int(len(df_train_full)),
            "train_trocs": int(len(df_trocs)),
            "train_pfas_refs": int(pfas_tr["reference"].nunique()),
            "train_ions_refs": int(ions_tr["reference"].nunique()),
            "holdout_pfas_rows": int(len(pfas_hold)),
            "holdout_pfas_refs": int(pfas_hold["reference"].nunique()),
            "holdout_ions_rows": int(len(ions_hold)),
            "holdout_ions_refs": int(ions_hold["reference"].nunique()),
            "holdout_zenodo_rows": int(len(df_zen)),
        },
        "zone_conformal_calibration_80pct": zone_conformal_cal,
        "holdouts": {},
    }

    for hkey, df_h in holdouts.items():
        yt = 100.0 * df_h["rejection_frac"].to_numpy(dtype=np.float64)
        gp = df_h["inchikey"].to_numpy()
        p_pure, abst, zn = _predict_engine(eng_pure, df_h)
        p_c2, _, _ = _predict_engine(eng_c2_mc, df_h)
        p_c5, _, zn_c5 = _predict_engine(eng_c5_v22, df_h)

        valid = (~abst) & np.isfinite(yt)
        oracle_med = np.full_like(yt, float(np.median(yt[valid])))

        h_res = {
            "n_total": int(len(df_h)),
            "n_scored": int(np.sum(valid)),
            "C0_oracle_median": _metric_pack(yt, oracle_med, gp, zn, abst),
            "C1_pure_physics": _metric_pack(yt, p_pure, gp, zn, abst),
            "C2_global_ml_multicorpus": _metric_pack(yt, p_c2, gp, zn, abst),
            "C5_zone_staged_v22": _metric_pack(yt, p_c5, gp, zn_c5, abst),
            "B1_xgboost": _metric_pack(yt, xgb_p[hkey], gp, zn, abst),
            "B2_random_forest": _metric_pack(yt, rf_p[hkey], gp, zn, abst),
            "B3_blackbox_mlp": _metric_pack(yt, mlp_p[hkey], gp, zn, abst),
            "B4_unconstrained_hybrid": _metric_pack(yt, hyb_p[hkey], gp, zn, abst),
            "zone_conformal_eval_80pct": evaluate_zone_conformal(
                yt[valid], p_c5[valid], zn_c5[valid], zone_conformal_cal
            ),
        }
        print(f"\n--- Suite C Untouched Holdout [{hkey}] (scored={h_res['n_scored']}/{h_res['n_total']}) ---", flush=True)
        for mk in (
            "C0_oracle_median",
            "C1_pure_physics",
            "C2_global_ml_multicorpus",
            "C5_zone_staged_v22",
            "B1_xgboost",
            "B2_random_forest",
            "B3_blackbox_mlp",
            "B4_unconstrained_hybrid",
        ):
            print(f"  {mk:26s}: {_compact_summary(h_res[mk])}", flush=True)
        zc_eval = h_res["zone_conformal_eval_80pct"]
        print(
            f"  Zone Conformal 80%: emp_cov={zc_eval['empirical_coverage_pct']}% | mean_hw=+/-{zc_eval['mean_half_width_pp']} pp",
            flush=True,
        )
        suite_c["holdouts"][hkey] = h_res

    return suite_c, eng_c5_v22


# ==============================================================================
# SUITE D: Physical Interpretability, Monotonicity & Learned Pore Radii Audit
# ==============================================================================
def run_suite_d(df_nat: pd.DataFrame, eng_v22: SequentialMembraneEngine) -> dict[str, Any]:
    print("\n================ SUITE D: Physical Sanity & Learned Microstructure Verification ================", flush=True)
    eng_v22.eval()

    # Pick a clean anionic NF template row (e.g., Ibuprofen / Diclofenac / Bromoacetic acid on NF270)
    nf_rows = df_nat[(df_nat["membrane_name"] == "NF270") & (df_nat["reported_charge"] < 0)]
    template = nf_rows.iloc[0].copy() if len(nf_rows) else df_nat.iloc[0].copy()

    # 1. pH Sweep across NF270 IEP (~3.6)
    ph_grid = [2.0, 3.0, 3.6, 4.5, 5.5, 7.0, 8.5, 10.0]
    df_ph = pd.DataFrame([template.to_dict() for _ in ph_grid])
    df_ph["ph"] = ph_grid
    df_ph["ionic_strength_mol_m3"] = 10.0
    p_ph, _, _ = _predict_engine(eng_v22, df_ph)

    # 2. Ionic Strength Sweep (Donnan screening at pH 7.0)
    i_grid = [1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0]
    df_is = pd.DataFrame([template.to_dict() for _ in i_grid])
    df_is["ph"] = 7.0
    df_is["ionic_strength_mol_m3"] = i_grid
    p_is, _, _ = _predict_engine(eng_v22, df_is)

    # 3. Pressure Sweep (2 -> 40 bar)
    p_grid = [2.0, 5.0, 10.0, 15.0, 25.0, 40.0]
    df_pr = pd.DataFrame([template.to_dict() for _ in p_grid])
    df_pr["ph"] = 7.0
    df_pr["ionic_strength_mol_m3"] = 10.0
    df_pr["pressure_pa"] = [x * 1e5 for x in p_grid]
    df_pr["flux_measured_m_s"] = float("nan")
    p_pr, _, _ = _predict_engine(eng_v22, df_pr)

    # 4. Learned effective pore radii vs independent literature registry across 12 commercial membranes
    flagship = ["SW30HR", "BW30", "XLE", "ESPA2", "NF90", "NF270", "Desal-5 DK", "HL", "TS80", "NTR-7450", "UTC-60", "ESNA1-LF"]
    mem_rows = []
    for mname in flagship:
        spec, _ = lookup_membrane(mname)
        row = template.to_dict()
        row["membrane_name"] = spec.canonical_name
        row["membrane_class"] = spec.membrane_class
        row["membrane_material"] = spec.material
        row["mwco_da"] = spec.mwco_da
        row["a_pwp_25_m_pa_s"] = spec.a_pwp_si
        row["rp_registry_m"] = spec.rp_m
        row["sigma_star_prior"] = spec.sigma_star
        row["iep_prior"] = spec.iep
        row["pressure_pa"] = 10.0e5
        mem_rows.append(row)
    df_mem = pd.DataFrame(mem_rows)
    with torch.no_grad():
        out_m = eng_v22(dataframe_to_batch(df_mem, "cpu"))
    rp_reg_nm = df_mem["rp_registry_m"].to_numpy() * 1e9
    rp_lrn_nm = out_m.closures.r_p_eff_m.cpu().numpy() * 1e9
    p_def_lrn = out_m.closures.p_defect.cpu().numpy() * 100.0

    mem_audit = []
    for i, mname in enumerate(flagship):
        mem_audit.append({
            "membrane": mname,
            "class": df_mem.iloc[i]["membrane_class"],
            "mwco_da": float(df_mem.iloc[i]["mwco_da"]),
            "rp_registry_nm": round(float(rp_reg_nm[i]), 3),
            "rp_learned_nm": round(float(rp_lrn_nm[i]), 3),
            "ratio_learned_over_reg": round(float(rp_lrn_nm[i] / rp_reg_nm[i]), 3),
            "p_defect_pct": round(float(p_def_lrn[i]), 3),
        })
        print(
            f"  {mname:12s} ({df_mem.iloc[i]['membrane_class']:8s}): r_p_reg={rp_reg_nm[i]:.3f} nm -> r_p_learned={rp_lrn_nm[i]:.3f} nm | p_def={p_def_lrn[i]:.2f}%",
            flush=True,
        )

    # Check Spearman rank correlation between learned r_p and literature r_p
    from scipy.stats import spearmanr

    rho_rp, _ = spearmanr(rp_reg_nm, rp_lrn_nm)
    print(f"  Learned vs Literature r_p Spearman rho = {rho_rp:.3f}", flush=True)
    print(f"  pH sweep ({template['compound_name']} / NF270): pH=2->10 => R={p_ph[0]:.1f}% -> {p_ph[-1]:.1f}%", flush=True)
    print(f"  Ionic Strength sweep (I=1->200 mM): R={p_is[0]:.1f}% -> {p_is[-1]:.1f}%", flush=True)

    return {
        "template_compound": str(template["compound_name"]),
        "template_membrane": "NF270",
        "ph_sweep": [{"ph": ph, "rejection_pct": round(float(r), 2)} for ph, r in zip(ph_grid, p_ph)],
        "ionic_strength_sweep": [{"I_mM": i_v, "rejection_pct": round(float(r), 2)} for i_v, r in zip(i_grid, p_is)],
        "pressure_sweep": [{"P_bar": p_v, "rejection_pct": round(float(r), 2)} for p_v, r in zip(p_grid, p_pr)],
        "membrane_pore_audit": mem_audit,
        "rp_spearman_rho": round(float(rho_rp), 4),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "metrics.json"
    report: dict[str, Any] = {}

    df_nat = load_nature_dataset(validate=True)
    df_trocs = load_unified_troc_corpus()
    df_pfas = load_pfas_external_dataset()
    df_ions_canon = _ions_to_canonical_frame(load_est_inorg_ions_dataset())
    df_zen = load_zenodo_2025_dataset()

    # Run Suite B, C, D first (fast ~90s, saves checkpoint immediately!), then Suite A CV
    suite_b = run_suite_b(df_trocs, df_pfas, df_ions_canon, df_zen, seed=42)
    report["suite_b_organic_zeroshot_ood"] = suite_b
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    suite_c, eng_v22 = run_suite_c(df_trocs, df_pfas, df_ions_canon, df_zen, seed=42)
    report["suite_c_multicorpus_holdouts"] = suite_c

    ckpt_path = OUT_DIR / "zone_model_v22.pt"
    torch.save(
        {
            "state_dict": eng_v22.state_dict(),
            "zone_names": ZONE_NAMES,
            "conformal_80pct": suite_c["zone_conformal_calibration_80pct"],
        },
        ckpt_path,
    )

    suite_d = run_suite_d(df_nat, eng_v22)
    report["suite_d_physical_verification"] = suite_d
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    suite_a = run_suite_a(df_nat, seed=42)
    report["suite_a_nature_cv"] = suite_a
    report["elapsed_sec"] = round(time.time() - t0, 1)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDONE in {report['elapsed_sec']}s! Saved {out_json} and {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
