"""Milestone 9 (HeatDraft v2.4): Coupled Autograd-Sensitivity Tree Closures + OOD Gate + Empirical-Bayes Priors.

Strict architectural contract:
  - NO_ADDITIVE_RESIDUAL = True: every prediction is a full forward pass of
    SequentialMembraneEngine(ParameterOverrideClosures(delta)).
  - Group M (r_p, sigma*, p_defect) is strictly membrane-only (zero solute / ΔP / pH / I).
  - Groups S, E, T receive zero raw pH or I splits so Stage 2/3/6 analytical physics
    preserves exact interior monotonicity on pH & ionic-strength sweeps.
  - Evaluated on the EXACT SAME clean post-audit splits as M8 (identical 4,668-row
    multi-corpus train split + unseen-ref Ions / PFAS / Zenodo holdouts + all 3 Nature
    CV protocols: 5-Fold Molecule, 19-Fold Unseen-Membrane LOMO, 5-Fold Reference).
  - Includes exact same-model 80% zone split conformal calibration (strictly ref-disjoint)
    and full Suite D physical monotonicity + 12-membrane r_p + identifiability audit.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from heatdraft.closures.coupled_tree_closures import (
    CoupledAutogradTreeEngine,
    fit_predict_coupled_tree_ensemble,
)
from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.closures.zone_calibrator import REMOVAL_BANDS_20PCT
from heatdraft.data.loaders import load_nature_dataset, load_pfas_external_dataset
from heatdraft.data.membrane_registry import lookup_membrane
from heatdraft.data.open_loaders import (
    load_est_inorg_ions_dataset,
    load_est_single_salt_dataset,
    load_unified_troc_corpus,
    load_zenodo_2025_dataset,
)
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
from heatdraft.eval.evaluate_new_datasets import _ions_to_canonical_frame
from heatdraft.eval.metrics import CV_GROUP_COLUMNS, cv_group_labels, make_cv_splits
from heatdraft.routing.router import RegimeRouter
from heatdraft.training.ml_baselines import (
    fit_predict_blackbox_mlp,
    fit_predict_random_forest,
    fit_predict_unconstrained_residual_hybrid,
    fit_predict_xgboost,
)
from heatdraft.training.run_m6_zone_experiments import (
    _norm_ref,
    _own_membrane_surface_props,
    _ref_disjoint_split,
)
from heatdraft.training.run_m8_5band_recovery import _eval_5band, _pred, _print_row
from heatdraft.training.zone_trainer import (
    calibrate_zone_conformal,
    compute_5band_weights,
    evaluate_zone_conformal,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "runs" / "m9_coupled_tree_v24"
OUT_JSON = OUT_DIR / "metrics.json"


def _physical_audit_v24(
    df_nat: pd.DataFrame,
    ens_members: list[CoupledAutogradTreeEngine],
) -> dict[str, Any]:
    """Run Suite D physical sanity, interior monotonicity, 12-membrane r_p, and identifiability audit."""
    nf_rows = df_nat[(df_nat["membrane_name"] == "NF270") & (df_nat["reported_charge"] < 0)]
    template = nf_rows.iloc[0].copy() if len(nf_rows) else df_nat.iloc[0].copy()

    def _ens_predict(df_q: pd.DataFrame) -> dict[str, Any]:
        from heatdraft.closures.coupled_tree_closures import PARAM_LIMITS, ParameterOverrideClosures

        dets = [m.predict_details(df_q) for m in ens_members]
        delta_ens = np.clip(np.mean([d["delta"] for d in dets], axis=0), -PARAM_LIMITS, PARAM_LIMITS)
        g_ens = np.mean([d["coupling_gate"] for d in dets], axis=0)
        b = dataframe_to_batch(df_q, device="cpu")
        eng = SequentialMembraneEngine(
            closures=ParameterOverrideClosures(torch.tensor(delta_ens, dtype=torch.float32), enable_nf_matrix=True),
            router=RegimeRouter(learnable_sharpness=False),
        )
        eng.eval()
        with torch.no_grad():
            out = eng(b)
        return {
            "rejection_pct": out.rejection_pct.cpu().numpy().astype(np.float64),
            "r_p_eff_nm": (out.closures.r_p_eff_m.cpu().numpy().astype(np.float64)) * 1e9,
            "p_defect_pct": (out.closures.p_defect.cpu().numpy().astype(np.float64)) * 100.0,
            "coupling_gate": g_ens,
        }

    # 1. pH sweep (zeta_mV=NaN so amphoteric IEP physics governs pH < IEP)
    ph_grid = [2.0, 3.0, 3.6, 4.5, 5.5, 7.0, 8.5, 10.0]
    df_ph = pd.DataFrame([template.to_dict() for _ in ph_grid])
    df_ph["ph"] = ph_grid
    df_ph["ionic_strength_mol_m3"] = 10.0
    df_ph["zeta_mV"] = float("nan")
    p_ph = _ens_predict(df_ph)["rejection_pct"]

    # 2. Ionic strength sweep (Donnan screening at pH 7.0)
    i_grid = [1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0]
    df_is = pd.DataFrame([template.to_dict() for _ in i_grid])
    df_is["ph"] = 7.0
    df_is["ionic_strength_mol_m3"] = i_grid
    p_is = _ens_predict(df_is)["rejection_pct"]

    # 3. Pressure sweep (2 -> 40 bar)
    p_grid = [2.0, 5.0, 10.0, 15.0, 25.0, 40.0]
    df_pr = pd.DataFrame([template.to_dict() for _ in p_grid])
    df_pr["ph"] = 7.0
    df_pr["ionic_strength_mol_m3"] = 10.0
    df_pr["pressure_pa"] = [x * 1e5 for x in p_grid]
    df_pr["flux_measured_m_s"] = float("nan")
    p_pr = _ens_predict(df_pr)["rejection_pct"]

    ph_diffs_above_iep = np.diff(p_ph[2:])
    is_diffs = np.diff(p_is)
    pr_diffs_low_mid = np.diff(p_pr[:4])
    mono_audit = {
        "ph_net_rise_pp": round(float(p_ph[-1] - p_ph[0]), 2),
        "ph_interior_monotone_above_iep": bool(np.all(ph_diffs_above_iep >= -0.05)),
        "ph_max_inversion_above_iep_pp": round(float(max(0.0, -np.min(ph_diffs_above_iep))), 3),
        "ionic_strength_net_drop_pp": round(float(p_is[0] - p_is[-1]), 2),
        "ionic_strength_interior_monotone_nonincreasing": bool(np.all(is_diffs <= 0.05)),
        "ionic_strength_max_inversion_pp": round(float(max(0.0, np.max(is_diffs))), 3),
        "pressure_low_to_mid_monotone_nondecreasing": bool(np.all(pr_diffs_low_mid >= -0.5)),
    }

    # 4. 12 commercial membranes with each membrane's OWN surface properties (zero NF270 cloning!)
    flagship = ["SW30HR", "BW30", "XLE", "ESPA2", "NF90", "NF270", "Desal-5 DK", "HL", "TS80", "NTR-7450", "UTC-60", "ESNA1-LF"]
    mem_rows = []
    for mname in flagship:
        spec, _ = lookup_membrane(mname)
        own_surf = _own_membrane_surface_props(df_nat, spec.canonical_name)
        row = template.to_dict()
        row.update({
            "membrane_name": spec.canonical_name,
            "membrane_class": spec.membrane_class,
            "membrane_material": spec.material,
            "mwco_da": spec.mwco_da,
            "a_pwp_25_m_pa_s": spec.a_pwp_si,
            "rp_registry_m": spec.rp_m,
            "sigma_star_prior": spec.sigma_star,
            "delta_m_prior_m": spec.delta_m_m,
            "iep_prior": spec.iep,
            "contact_angle_deg": own_surf["contact_angle_deg"],
            "roughness_nm": own_surf["roughness_nm"],
            "zeta_mV": own_surf["zeta_mV"],
            "surface_energy_j_m2": own_surf["surface_energy_j_m2"],
            "pressure_pa": 10.0e5,
            "flux_measured_m_s": float("nan"),
        })
        mem_rows.append(row)
    df_mem = pd.DataFrame(mem_rows)
    mem_out = _ens_predict(df_mem)
    rp_reg_nm = df_mem["rp_registry_m"].to_numpy() * 1e9
    rp_lrn_nm = mem_out["r_p_eff_nm"]
    p_def_lrn = mem_out["p_defect_pct"]
    rho_rp, _ = spearmanr(rp_reg_nm, rp_lrn_nm)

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
            f"  {mname:12s} ({df_mem.iloc[i]['membrane_class']:8s}): "
            f"r_p_reg={rp_reg_nm[i]:.3f} nm -> r_p_learned={rp_lrn_nm[i]:.3f} nm | p_def={p_def_lrn[i]:.2f}%",
            flush=True,
        )

    print(f"  v2.4 Learned vs Literature r_p Spearman rho = {rho_rp:.4f}", flush=True)
    print(f"  v2.4 pH sweep (2->10): {p_ph[0]:.1f}% -> {p_ph[-1]:.1f}% | I sweep (1->200 mM): {p_is[0]:.1f}% -> {p_is[-1]:.1f}%", flush=True)
    print(f"  v2.4 Monotonicity audit: {mono_audit}", flush=True)

    return {
        "template_compound": str(template["compound_name"]),
        "template_membrane": "NF270",
        "ph_sweep": [{"ph": ph, "rejection_pct": round(float(r), 2)} for ph, r in zip(ph_grid, p_ph)],
        "ionic_strength_sweep": [{"I_mM": i_v, "rejection_pct": round(float(r), 2)} for i_v, r in zip(i_grid, p_is)],
        "pressure_sweep": [{"P_bar": p_v, "rejection_pct": round(float(r), 2)} for p_v, r in zip(p_grid, p_pr)],
        "monotonicity_audit": mono_audit,
        "membrane_pore_audit": mem_audit,
        "rp_spearman_rho": round(float(rho_rp), 4) if np.isfinite(rho_rp) else None,
        "fit_diagnostics": [m.fit_diagnostics_ for m in ens_members],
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

    # EXACT SAME NFKC ref-disjoint 70/30 holdouts & Single_salt dedup as M8!
    pfas_tr, pfas_hold = _ref_disjoint_split(df_pfas, holdout_frac=0.30, seed=42)
    ions_tr, ions_hold = _ref_disjoint_split(df_ions, holdout_frac=0.30, seed=42)
    all_ion_refs_nfkc = {
        _norm_ref(r).lower() for r in pd.concat([ions_hold["reference"], ions_tr["reference"]], ignore_index=True)
    }
    ss_refs_nfkc = df_ss["reference"].map(lambda r: _norm_ref(r).lower())
    ss_clean = df_ss[~ss_refs_nfkc.isin(all_ion_refs_nfkc)].reset_index(drop=True)

    df_train = pd.concat([df_trocs, pfas_tr, ions_tr, ss_clean], ignore_index=True)
    holdouts = {
        "ions_unseen_refs_holdout": ions_hold,
        "pfas_unseen_refs_holdout": pfas_hold,
        "zenodo_2025_untouched": df_zen,
    }
    eval_all = {"TRAIN_POOL_EVAL": df_train, **holdouts}

    print(
        f"M9 HeatDraft v2.4 Coupled Autograd-Sensitivity Tree Closures | "
        f"train={len(df_train):,} rows (identical to M8) | NO_ADDITIVE_RESIDUAL=True",
        flush=True,
    )

    eng_pure = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter(learnable_sharpness=False))

    # ------------------------------------------------------------------
    # PART 1: Multi-Corpus Holdouts (v2.4 ET, XGB, Ensemble + gamma sweep vs Fair ML Baselines)
    # ------------------------------------------------------------------
    v24_preds: dict[str, dict[str, dict[str, Any]]] = {}

    m_et_g0 = CoupledAutogradTreeEngine(algorithm="extra_trees", n_rounds=4, band_balance_gamma=0.0, seed=42).fit(df_train)
    v24_preds["V24_Coupled_ET_g0.0"] = {k: m_et_g0.predict_details(df_e) for k, df_e in eval_all.items()}
    print(f"  Trained V24_Coupled_ET_g0.0: rounds={m_et_g0.fit_diagnostics_['n_rounds_accepted']} val={m_et_g0.fit_diagnostics_['round_val_scores']}", flush=True)

    m_xgb_g0 = CoupledAutogradTreeEngine(algorithm="xgboost", n_rounds=4, band_balance_gamma=0.0, seed=42).fit(df_train)
    v24_preds["V24_Coupled_XGB_g0.0"] = {k: m_xgb_g0.predict_details(df_e) for k, df_e in eval_all.items()}
    print(f"  Trained V24_Coupled_XGB_g0.0: rounds={m_xgb_g0.fit_diagnostics_['n_rounds_accepted']} val={m_xgb_g0.fit_diagnostics_['round_val_scores']}", flush=True)

    ens_g0, ens_g0_members = fit_predict_coupled_tree_ensemble(
        df_train, eval_all, band_balance_gamma=0.0, macro_val_weight=0.35, n_rounds=4, seed=42
    )
    v24_preds["V24_Coupled_Ens_g0.0"] = ens_g0
    print(
        f"  Trained V24_Coupled_Ens_g0.0: ET={ens_g0_members[0].fit_diagnostics_['round_val_scores']} "
        f"| XGB={ens_g0_members[1].fit_diagnostics_['round_val_scores']}",
        flush=True,
    )

    ens_g45, ens_g45_members = fit_predict_coupled_tree_ensemble(
        df_train, eval_all, band_balance_gamma=0.45, macro_val_weight=0.45, n_rounds=4, seed=42
    )
    v24_preds["V24_Coupled_Ens_g0.45"] = ens_g45
    print(
        f"  Trained V24_Coupled_Ens_g0.45: ET={ens_g45_members[0].fit_diagnostics_['round_val_scores']} "
        f"| XGB={ens_g45_members[1].fit_diagnostics_['round_val_scores']}",
        flush=True,
    )

    ens_g70, ens_g70_members = fit_predict_coupled_tree_ensemble(
        df_train, eval_all, band_balance_gamma=0.70, macro_val_weight=0.50, n_rounds=4, seed=42
    )
    v24_preds["V24_Coupled_Ens_g0.70"] = ens_g70
    print(
        f"  Trained V24_Coupled_Ens_g0.70: ET={ens_g70_members[0].fit_diagnostics_['round_val_scores']} "
        f"| XGB={ens_g70_members[1].fit_diagnostics_['round_val_scores']}",
        flush=True,
    )

    # Exact same-model 80% split conformal calibration on strictly held-out 18% ref-disjoint slice!
    tr_fit, tr_cal = _ref_disjoint_split(df_trocs, holdout_frac=0.18, seed=43)
    pf_fit, pf_cal = _ref_disjoint_split(pfas_tr, holdout_frac=0.18, seed=43)
    io_fit, io_cal = _ref_disjoint_split(ions_tr, holdout_frac=0.18, seed=43)
    ss_fit, ss_cal = _ref_disjoint_split(ss_clean, holdout_frac=0.18, seed=43)
    df_conf_fit = pd.concat([tr_fit, pf_fit, io_fit, ss_fit], ignore_index=True)
    df_conf_cal = pd.concat([tr_cal, pf_cal, io_cal, ss_cal], ignore_index=True)
    conf_outs, _ = fit_predict_coupled_tree_ensemble(
        df_conf_fit, {"cal": df_conf_cal, **holdouts}, band_balance_gamma=0.45, macro_val_weight=0.45, n_rounds=4, seed=42
    )
    y_cal = 100.0 * df_conf_cal["rejection_frac"].to_numpy(dtype=np.float64)
    v_cal = (~conf_outs["cal"]["abstain"]) & np.isfinite(y_cal)
    conf_80 = calibrate_zone_conformal(
        y_cal[v_cal], conf_outs["cal"]["rejection_pct"][v_cal], conf_outs["cal"]["zone_id"][v_cal], alpha=0.20
    )
    print("  Calibrated v2.4 80% Zone Conformal Half-Widths:", conf_80["per_zone_half_width_pp"], flush=True)

    # Fair ML baselines on the exact same split
    w_5b_tr = compute_5band_weights(df_train["rejection_frac"].to_numpy(dtype=np.float64), gamma=0.50)
    fair_ml = {
        "FAIR_XGBoost": fit_predict_xgboost(df_train, eval_all, seed=42),
        "FAIR_XGBoost_5BandW": fit_predict_xgboost(df_train, eval_all, seed=42, sample_weight=w_5b_tr),
        "FAIR_RandomForest": fit_predict_random_forest(df_train, eval_all, seed=42),
        "FAIR_BlackBoxMLP": fit_predict_blackbox_mlp(df_train, eval_all, seed=42),
        "FAIR_UnconstrainedHybrid": fit_predict_unconstrained_residual_hybrid(df_train, eval_all, seed=42),
    }

    report: dict[str, Any] = {
        "architecture": "HeatDraft v2.4 Coupled Autograd-Sensitivity Tree Closures + OOD Gate + Empirical-Bayes Membrane Priors",
        "no_additive_residual": True,
        "train_rows": int(len(df_train)),
        "conformal_80pct_v24": conf_80,
        "multicorpus_holdouts": {},
        "conformal_eval_80pct": {},
        "coupling_gate_audit": {},
        "nature_cv_5band": {},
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

        print(f"\n================ M9 v2.4 [{dkey}] (Fair 5-Band Comparison) ================", flush=True)
        for k, v in dpack.items():
            _print_row(k, v)
        report["multicorpus_holdouts"][dkey] = dpack
        report["coupling_gate_audit"][dkey] = {
            "mean_G_couple": round(float(np.mean(v24_preds["V24_Coupled_Ens_g0.45"][dkey]["coupling_gate"])), 4),
            "min_G_couple": round(float(np.min(v24_preds["V24_Coupled_Ens_g0.45"][dkey]["coupling_gate"])), 4),
        }
        if dkey in holdouts:
            co = conf_outs[dkey]
            vc = (~co["abstain"]) & np.isfinite(yt) & np.isfinite(co["rejection_pct"])
            report["conformal_eval_80pct"][dkey] = evaluate_zone_conformal(
                yt[vc], co["rejection_pct"][vc], co["zone_id"][vc], conf_80
            )
            ce = report["conformal_eval_80pct"][dkey]
            print(f"  Exact Split Conformal 80% (v2.4): cov={ce['empirical_coverage_pct']}% | mean_hw=+/-{ce['mean_half_width_pp']} pp", flush=True)

    # Save v2.4 model artifact
    joblib.dump(
        {"members_g045": ens_g45_members, "members_g0": ens_g0_members, "conformal_80pct": conf_80},
        OUT_DIR / "coupled_tree_v24.joblib",
    )

    # ------------------------------------------------------------------
    # PART 2: Physical Sanity, Interior Monotonicity & 12-Membrane r_p Audit
    # ------------------------------------------------------------------
    print("\n================ M9 v2.4 Physical & Microstructure Audit ================", flush=True)
    report["physical_audit_v24_g045"] = _physical_audit_v24(df_nat, ens_g45_members)

    # ------------------------------------------------------------------
    # PART 3: Nature Internal CV — ALL 3 Protocols (Molecule, 19-Fold LOMO, Reference)
    # ------------------------------------------------------------------
    y_all = 100.0 * df_nat["rejection_frac"].to_numpy(dtype=np.float64)
    grp_all = cv_group_labels(df_nat, "inchikey")
    p_pure_nat, _, zn_pure_nat = _pred(eng_pure, None, df_nat)

    for proto in ("molecule", "membrane_lomo", "reference"):
        splits = make_cv_splits(df_nat, proto)
        gcol = CV_GROUP_COLUMNS[proto]
        oof_idx: list[np.ndarray] = []
        oof_m: dict[str, list[np.ndarray]] = {
            "Pure_Physics": [],
            "V24_Coupled_Ens_g0.0": [],
            "V24_Coupled_Ens_g0.45": [],
            "FAIR_XGBoost": [],
            "FAIR_XGBoost_5BandW": [],
            "FAIR_RandomForest": [],
            "FAIR_UnconstrainedHybrid": [],
        }
        print(f"\n--- Running M9 v2.4 Nature CV [{proto}] ({len(splits)} folds) ---", flush=True)
        for fi, (tr_idx, te_idx, _) in enumerate(splits):
            df_tr = df_nat.iloc[tr_idx].reset_index(drop=True)
            df_te = df_nat.iloc[te_idx].reset_index(drop=True)
            oof_idx.append(te_idx)
            oof_m["Pure_Physics"].append(p_pure_nat[te_idx])

            for gamma, mlbl, mw in (
                (0.0, "V24_Coupled_Ens_g0.0", 0.35),
                (0.45, "V24_Coupled_Ens_g0.45", 0.45),
            ):
                outs_f, _ = fit_predict_coupled_tree_ensemble(
                    df_tr,
                    {"te": df_te},
                    band_balance_gamma=gamma,
                    macro_val_weight=mw,
                    val_group_col=gcol,
                    n_rounds=4,
                    seed=42 + fi,
                )
                oof_m[mlbl].append(outs_f["te"]["rejection_pct"])

            w5 = compute_5band_weights(df_tr["rejection_frac"].to_numpy(dtype=np.float64), gamma=0.50)
            ev = {"te": df_te}
            oof_m["FAIR_XGBoost"].append(fit_predict_xgboost(df_tr, ev, seed=42 + fi)["te"])
            oof_m["FAIR_XGBoost_5BandW"].append(fit_predict_xgboost(df_tr, ev, seed=42 + fi, sample_weight=w5)["te"])
            oof_m["FAIR_RandomForest"].append(fit_predict_random_forest(df_tr, ev, seed=42 + fi)["te"])
            oof_m["FAIR_UnconstrainedHybrid"].append(fit_predict_unconstrained_residual_hybrid(df_tr, ev, seed=42 + fi)["te"])
            if (fi + 1) % max(1, len(splits) // 5) == 0 or (fi + 1) == len(splits):
                print(f"  [{proto}] fold {fi + 1}/{len(splits)} complete ({time.time() - t0:.0f}s elapsed)", flush=True)

        idx_c = np.concatenate(oof_idx)
        yt_c, gp_c, zn_c = y_all[idx_c], grp_all[idx_c], zn_pure_nat[idx_c]
        ppack = {mk: _eval_5band(yt_c, np.concatenate(mv), gp_c, zn_c) for mk, mv in oof_m.items()}
        print(f"\n================ M9 v2.4 Nature CV [{proto}] ({len(splits)} folds) ================", flush=True)
        for k, v in ppack.items():
            _print_row(k, v)
        report["nature_cv_5band"][proto] = ppack

    report["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nDONE M9 v2.4 in {report['elapsed_sec']}s! Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
