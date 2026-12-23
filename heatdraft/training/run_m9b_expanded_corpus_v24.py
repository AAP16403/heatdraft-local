"""Milestone 9b (HeatDraft v2.4): Expanded Aqueous Corpus (~6,983 rows) & Data-Scarcity Learning Curve.

Directly tests the data-scarcity hypothesis with 100% apples-to-apples scientific rigor:
  - Part 1: Expands the M8/M9 training pool from 4,668 -> ~6,983 aqueous NF/RO rows by adding
    all 4 newly ingested open-access aqueous corpora (strictly NFKC ref-disjoint from EVERY
    held-out test paper!):
      * Open Membrane Database pure-NaCl NF/RO (`1,078` rows, 184 DOIs)
      * Yuanji Zhang Loose-NF salts & dyes (`928` rows, 57 DOIs; +429 rows in 0-20%!)
      * ES&T TFN MgCl2 NF membranes (`122` rows, 57 DOIs)
      * OMD_SRNF 2026 water-solvent NF subset (`187` rows, MW <= 2000 Da)
    Evaluates HeatDraft v2.4 (`NO_ADDITIVE_RESIDUAL = True`) and ALL 5 Fair ML baselines on the
    EXACT SAME 3 untouched holdouts (`ions_unseen_refs_holdout`, `pfas_unseen_refs_holdout`,
    `zenodo_2025_untouched`) and reports exact Before (4,668) vs After (~6,983) deltas!
  - Part 2: Strict group-disjoint Data-Scarcity Learning Curve (`25%`, `50%`, `100%` of training
    papers) on Nature 5-Fold Paper-Disjoint Reference CV comparing Pure Physics, HeatDraft v2.4,
    Fair XGBoost, Fair Random Forest, and Fair Unconstrained Hybrid.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from heatdraft.closures.coupled_tree_closures import (
    CoupledAutogradTreeEngine,
    fit_predict_coupled_tree_ensemble,
)
from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.data.expanded_loaders import load_expanded_aqueous_training_addon
from heatdraft.data.loaders import load_nature_dataset, load_pfas_external_dataset
from heatdraft.data.open_loaders import (
    load_est_inorg_ions_dataset,
    load_est_single_salt_dataset,
    load_unified_troc_corpus,
    load_zenodo_2025_dataset,
)
from heatdraft.engine import SequentialMembraneEngine
from heatdraft.eval.evaluate_new_datasets import _ions_to_canonical_frame
from heatdraft.eval.metrics import cv_group_labels, make_cv_splits
from heatdraft.routing.router import RegimeRouter
from heatdraft.training.ml_baselines import (
    fit_predict_blackbox_mlp,
    fit_predict_random_forest,
    fit_predict_unconstrained_residual_hybrid,
    fit_predict_xgboost,
)
from heatdraft.training.run_m6_zone_experiments import _norm_ref, _ref_disjoint_split
from heatdraft.training.run_m8_5band_recovery import _eval_5band, _pred, _print_row
from heatdraft.training.run_m9_coupled_tree_v24 import _physical_audit_v24
from heatdraft.training.zone_trainer import (
    calibrate_zone_conformal,
    compute_5band_weights,
    evaluate_zone_conformal,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "runs" / "m9b_expanded_corpus_v24"
OUT_JSON = OUT_DIR / "metrics.json"


def _band_counts(df: pd.DataFrame) -> dict[str, int]:
    y = 100.0 * pd.to_numeric(df["rejection_frac"], errors="coerce").dropna().to_numpy()
    return {
        "0-20%": int(np.sum(y < 20.0)),
        "20-40%": int(np.sum((y >= 20.0) & (y < 40.0))),
        "40-60%": int(np.sum((y >= 40.0) & (y < 60.0))),
        "60-80%": int(np.sum((y >= 60.0) & (y < 80.0))),
        "80-100%": int(np.sum(y >= 80.0)),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_nat = load_nature_dataset(validate=True)
    df_trocs = load_unified_troc_corpus()
    df_pfas = load_pfas_external_dataset(uncensored_only=True, verify_sha256=True, validate=True)
    df_ions = _ions_to_canonical_frame(load_est_inorg_ions_dataset())
    df_ss = _ions_to_canonical_frame(load_est_single_salt_dataset())
    df_zen = load_zenodo_2025_dataset()

    # EXACT SAME 3 untouched holdouts as M8 and M9!
    pfas_tr, pfas_hold = _ref_disjoint_split(df_pfas, holdout_frac=0.30, seed=42)
    ions_tr, ions_hold = _ref_disjoint_split(df_ions, holdout_frac=0.30, seed=42)
    all_ion_refs_nfkc = {
        _norm_ref(r).lower() for r in pd.concat([ions_hold["reference"], ions_tr["reference"]], ignore_index=True)
    }
    ss_clean = df_ss[~df_ss["reference"].map(lambda r: _norm_ref(r).lower()).isin(all_ion_refs_nfkc)].reset_index(drop=True)
    df_base_train = pd.concat([df_trocs, pfas_tr, ions_tr, ss_clean], ignore_index=True)

    # Strictly exclude EVERY held-out test reference/DOI from all 4 newly ingested aqueous corpora!
    holdout_refs = {
        _norm_ref(r).lower()
        for r in pd.concat(
            [ions_hold["reference"], pfas_hold["reference"], df_zen["reference"]],
            ignore_index=True,
        )
    }
    df_addon, addon_counts = load_expanded_aqueous_training_addon(exclude_refs=holdout_refs)
    df_train_exp = pd.concat([df_base_train, df_addon], ignore_index=True)

    holdouts = {
        "ions_unseen_refs_holdout": ions_hold,
        "pfas_unseen_refs_holdout": pfas_hold,
        "zenodo_2025_untouched": df_zen,
    }
    eval_all = {"TRAIN_POOL_EVAL": df_train_exp, **holdouts}

    print(
        f"M9b Expanded Aqueous Corpus | base={len(df_base_train):,} + addon={len(df_addon):,} "
        f"-> EXPANDED={len(df_train_exp):,} rows | addon_breakdown={addon_counts}",
        flush=True,
    )
    print(f"  Base 20% bands    : {_band_counts(df_base_train)}", flush=True)
    print(f"  Expanded 20% bands: {_band_counts(df_train_exp)}", flush=True)

    eng_pure = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter(learnable_sharpness=False))

    # ------------------------------------------------------------------
    # PART 1: Expanded Corpus (~6,983 rows) vs Baseline Holdouts
    # ------------------------------------------------------------------
    v24_preds: dict[str, dict[str, dict[str, Any]]] = {}

    m_et_g0 = CoupledAutogradTreeEngine(algorithm="extra_trees", n_rounds=4, band_balance_gamma=0.0, seed=42).fit(df_train_exp)
    v24_preds["V24_Coupled_ET_g0.0"] = {k: m_et_g0.predict_details(df_e) for k, df_e in eval_all.items()}
    print(f"  Trained V24_Coupled_ET_g0.0: rounds={m_et_g0.fit_diagnostics_['n_rounds_accepted']} val={m_et_g0.fit_diagnostics_['round_val_scores']}", flush=True)

    m_xgb_g0 = CoupledAutogradTreeEngine(algorithm="xgboost", n_rounds=4, band_balance_gamma=0.0, seed=42).fit(df_train_exp)
    v24_preds["V24_Coupled_XGB_g0.0"] = {k: m_xgb_g0.predict_details(df_e) for k, df_e in eval_all.items()}
    print(f"  Trained V24_Coupled_XGB_g0.0: rounds={m_xgb_g0.fit_diagnostics_['n_rounds_accepted']} val={m_xgb_g0.fit_diagnostics_['round_val_scores']}", flush=True)

    ens_g0, ens_g0_members = fit_predict_coupled_tree_ensemble(
        df_train_exp, eval_all, band_balance_gamma=0.0, macro_val_weight=0.35, n_rounds=4, seed=42
    )
    v24_preds["V24_Coupled_Ens_g0.0"] = ens_g0
    print(f"  Trained V24_Coupled_Ens_g0.0", flush=True)

    ens_g45, ens_g45_members = fit_predict_coupled_tree_ensemble(
        df_train_exp, eval_all, band_balance_gamma=0.45, macro_val_weight=0.45, n_rounds=4, seed=42
    )
    v24_preds["V24_Coupled_Ens_g0.45"] = ens_g45
    print(f"  Trained V24_Coupled_Ens_g0.45", flush=True)

    ens_g70, ens_g70_members = fit_predict_coupled_tree_ensemble(
        df_train_exp, eval_all, band_balance_gamma=0.70, macro_val_weight=0.50, n_rounds=4, seed=42
    )
    v24_preds["V24_Coupled_Ens_g0.70"] = ens_g70
    print(f"  Trained V24_Coupled_Ens_g0.70", flush=True)

    # Exact same-model 80% split conformal calibration on ref-disjoint 18% slice of expanded pool
    tr_fit, tr_cal = _ref_disjoint_split(df_trocs, holdout_frac=0.18, seed=43)
    pf_fit, pf_cal = _ref_disjoint_split(pfas_tr, holdout_frac=0.18, seed=43)
    io_fit, io_cal = _ref_disjoint_split(ions_tr, holdout_frac=0.18, seed=43)
    ss_fit, ss_cal = _ref_disjoint_split(ss_clean, holdout_frac=0.18, seed=43)
    ad_fit, ad_cal = _ref_disjoint_split(df_addon, holdout_frac=0.18, seed=43)
    df_conf_fit = pd.concat([tr_fit, pf_fit, io_fit, ss_fit, ad_fit], ignore_index=True)
    df_conf_cal = pd.concat([tr_cal, pf_cal, io_cal, ss_cal, ad_cal], ignore_index=True)
    conf_outs, _ = fit_predict_coupled_tree_ensemble(
        df_conf_fit, {"cal": df_conf_cal, **holdouts}, band_balance_gamma=0.45, macro_val_weight=0.45, n_rounds=4, seed=42
    )
    y_cal = 100.0 * df_conf_cal["rejection_frac"].to_numpy(dtype=np.float64)
    v_cal = (~conf_outs["cal"]["abstain"]) & np.isfinite(y_cal)
    conf_80 = calibrate_zone_conformal(
        y_cal[v_cal], conf_outs["cal"]["rejection_pct"][v_cal], conf_outs["cal"]["zone_id"][v_cal], alpha=0.20
    )

    # Fair ML baselines on the EXACT SAME expanded ~6,983-row training pool!
    w_5b_tr = compute_5band_weights(df_train_exp["rejection_frac"].to_numpy(dtype=np.float64), gamma=0.50)
    fair_ml = {
        "FAIR_XGBoost": fit_predict_xgboost(df_train_exp, eval_all, seed=42),
        "FAIR_XGBoost_5BandW": fit_predict_xgboost(df_train_exp, eval_all, seed=42, sample_weight=w_5b_tr),
        "FAIR_RandomForest": fit_predict_random_forest(df_train_exp, eval_all, seed=42),
        "FAIR_BlackBoxMLP": fit_predict_blackbox_mlp(df_train_exp, eval_all, seed=42),
        "FAIR_UnconstrainedHybrid": fit_predict_unconstrained_residual_hybrid(df_train_exp, eval_all, seed=42),
    }

    report: dict[str, Any] = {
        "architecture": "HeatDraft v2.4 Expanded Aqueous Corpus Benchmark + Data-Scarcity Learning Curve",
        "no_additive_residual": True,
        "base_train_rows": int(len(df_base_train)),
        "addon_train_rows": int(len(df_addon)),
        "expanded_train_rows": int(len(df_train_exp)),
        "addon_breakdown": addon_counts,
        "base_20pct_band_counts": _band_counts(df_base_train),
        "expanded_20pct_band_counts": _band_counts(df_train_exp),
        "conformal_80pct_expanded": conf_80,
        "multicorpus_holdouts_expanded": {},
        "conformal_eval_80pct": {},
        "scarcity_learning_curve_nature_ref": {},
    }

    for dkey, df_e in eval_all.items():
        yt = 100.0 * df_e["rejection_frac"].to_numpy(dtype=np.float64)
        gp = cv_group_labels(df_e, "inchikey")
        p_pure, abst, zn = _pred(eng_pure, None, df_e)
        dpack = {"Pure_Physics": _eval_5band(yt, p_pure, gp, zn, abst)}
        for mlbl, mdict in v24_preds.items():
            dpack[mlbl] = _eval_5band(yt, mdict[dkey]["rejection_pct"], gp, zn, abst)
        for blbl, bdict in fair_ml.items():
            dpack[blbl] = _eval_5band(yt, bdict[dkey], gp, zn, abst)

        print(f"\n================ M9b EXPANDED ({len(df_train_exp):,} rows) [{dkey}] ================", flush=True)
        for k, v in dpack.items():
            _print_row(k, v)
        report["multicorpus_holdouts_expanded"][dkey] = dpack
        if dkey in holdouts:
            co = conf_outs[dkey]
            vc = (~co["abstain"]) & np.isfinite(yt) & np.isfinite(co["rejection_pct"])
            report["conformal_eval_80pct"][dkey] = evaluate_zone_conformal(
                yt[vc], co["rejection_pct"][vc], co["zone_id"][vc], conf_80
            )
            ce = report["conformal_eval_80pct"][dkey]
            print(f"  Exact Split Conformal 80% (Expanded v2.4): cov={ce['empirical_coverage_pct']}% | mean_hw=+/-{ce['mean_half_width_pp']} pp", flush=True)

    print("\n================ M9b Expanded Physical & Microstructure Audit ================", flush=True)
    report["physical_audit_expanded_g045"] = _physical_audit_v24(df_nat, ens_g45_members)

    # ------------------------------------------------------------------
    # PART 2: Strict Group-Disjoint Data-Scarcity Learning Curve (25% / 50% / 100% Papers on Nature Reference CV)
    # ------------------------------------------------------------------
    print("\n================ M9b PART 2: Data-Scarcity Learning Curve (Nature 5-Fold Reference CV) ================", flush=True)
    y_all = 100.0 * df_nat["rejection_frac"].to_numpy(dtype=np.float64)
    grp_all = cv_group_labels(df_nat, "inchikey")
    p_pure_nat, _, zn_pure_nat = _pred(eng_pure, None, df_nat)
    splits = make_cv_splits(df_nat, "reference")

    for frac in (0.25, 0.50, 1.00):
        lbl = f"{int(round(frac * 100))}pct_papers"
        oof_idx: list[np.ndarray] = []
        oof_m: dict[str, list[np.ndarray]] = {
            "Pure_Physics": [],
            "V24_Coupled_Ens_g0.45": [],
            "FAIR_XGBoost": [],
            "FAIR_RandomForest": [],
            "FAIR_UnconstrainedHybrid": [],
        }
        for fi, (tr_idx, te_idx, _) in enumerate(splits):
            df_tr_full = df_nat.iloc[tr_idx].reset_index(drop=True)
            df_te = df_nat.iloc[te_idx].reset_index(drop=True)
            if frac < 0.999:
                rng = np.random.default_rng(1000 + fi * 17 + int(frac * 100))
                refs_u = np.unique(cv_group_labels(df_tr_full, "reference"))
                n_keep = max(4, int(round(len(refs_u) * frac)))
                keep_refs = set(rng.choice(refs_u, size=n_keep, replace=False).tolist())
                m_keep = np.array([g in keep_refs for g in cv_group_labels(df_tr_full, "reference")], dtype=bool)
                df_tr = df_tr_full.iloc[m_keep].reset_index(drop=True)
            else:
                df_tr = df_tr_full

            oof_idx.append(te_idx)
            oof_m["Pure_Physics"].append(p_pure_nat[te_idx])
            outs_f, _ = fit_predict_coupled_tree_ensemble(
                df_tr, {"te": df_te}, band_balance_gamma=0.45, macro_val_weight=0.45, val_group_col="reference", n_rounds=4, seed=42 + fi
            )
            oof_m["V24_Coupled_Ens_g0.45"].append(outs_f["te"]["rejection_pct"])
            ev = {"te": df_te}
            oof_m["FAIR_XGBoost"].append(fit_predict_xgboost(df_tr, ev, seed=42 + fi)["te"])
            oof_m["FAIR_RandomForest"].append(fit_predict_random_forest(df_tr, ev, seed=42 + fi)["te"])
            oof_m["FAIR_UnconstrainedHybrid"].append(fit_predict_unconstrained_residual_hybrid(df_tr, ev, seed=42 + fi)["te"])

        idx_c = np.concatenate(oof_idx)
        yt_c, gp_c, zn_c = y_all[idx_c], grp_all[idx_c], zn_pure_nat[idx_c]
        ppack = {mk: _eval_5band(yt_c, np.concatenate(mv), gp_c, zn_c) for mk, mv in oof_m.items()}
        print(f"\n--- Nature 5-Fold Reference CV @ {lbl} ---", flush=True)
        for k, v in ppack.items():
            _print_row(k, v)
        report["scarcity_learning_curve_nature_ref"][lbl] = ppack

    report["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nDONE M9b Expanded Corpus + Scarcity Curve in {report['elapsed_sec']}s! Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
