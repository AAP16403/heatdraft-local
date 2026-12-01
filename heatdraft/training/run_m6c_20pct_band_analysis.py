"""M6c: 5-Band (20%-Wide) Removal-Rate Calibration & Forensic Struggle Analysis.

Divides removal rate into 5 equal 20%-wide bands:
  0-20%  |  20-40%  |  40-60%  |  60-80%  |  80-100%

Evaluates:
  1. Strictly monotonic 5-band (20%-wide) piecewise removal-rate calibration:
       - Global 20%-Band Monotone Spline
       - Physical-Zone x 20%-Band Monotone Spline (7 zones x 5 bands)
     alongside Pure Physics, Raw Zone v2.2, +ZPS, +ZPC, XGBoost, RF, MLP, and Unconstrained Hybrid.
  2. Exact 5-band investigative metrics (n, MAE, Bias, RMSE, within-10pp, within-20pp, mean_true, mean_pred)
     across Multi-Corpus Holdouts (Unseen-Ref Ions, Unseen-Ref PFAS, Untouched Zenodo 2025) AND
     Nature Internal CV (5-Fold Molecule, 18-Fold LOMO, 5-Fold Reference).
  3. Forensic Root-Cause Investigation of struggling bands (0-20%, 20-40%, 40-60%):
     top failing compound/membrane cases, dominant zone share, and missing-input diagnostics.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit

from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.closures.zone_calibrator import (
    REMOVAL_BANDS_20PCT,
    compute_20pct_band_diagnostics,
    fit_monotone_band_calibrator,
    fit_zone_calibrator,
)
from heatdraft.data.loaders import load_nature_dataset, load_pfas_external_dataset
from heatdraft.data.open_loaders import (
    load_est_inorg_ions_dataset,
    load_unified_troc_corpus,
    load_zenodo_2025_dataset,
)
from heatdraft.engine import ZONE_NAMES, SequentialMembraneEngine, dataframe_to_batch
from heatdraft.eval.evaluate_new_datasets import _ions_to_canonical_frame
from heatdraft.eval.metrics import compute_metrics, cv_group_labels, make_cv_splits
from heatdraft.routing.router import RegimeRouter
from heatdraft.training.ml_baselines import (
    fit_predict_blackbox_mlp,
    fit_predict_random_forest,
    fit_predict_unconstrained_residual_hybrid,
    fit_predict_xgboost,
)
from heatdraft.training.run_m6_zone_experiments import _ref_disjoint_split
from heatdraft.training.zone_trainer import evaluate_by_zone, train_zone_specialized_engine

ROOT = Path(__file__).resolve().parents[2]
M6_DIR = ROOT / "runs" / "m6_zone_experiments"
OUT_JSON = M6_DIR / "metrics_m6c_20pct_bands.json"


def _eval_pack_20pct(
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
    res = compute_metrics(yt, yp, groups=gp, n_bootstrap=250)
    res["bands_20pct"] = compute_20pct_band_diagnostics(yt, yp)
    res["by_zone"] = evaluate_by_zone(yt, yp, zn)
    return res


def _predict(engine: SequentialMembraneEngine, cal: Any | None, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    engine.eval()
    batch = dataframe_to_batch(df, "cpu")
    with torch.no_grad():
        out = engine(batch)
        rp = (100.0 * cal(out, batch)).cpu().numpy() if cal is not None else out.rejection_pct.cpu().numpy()
    extra = {
        "lambda": out.ledger["lambda"].cpu().numpy(),
        "z_bar": out.ledger["z_bar"].cpu().numpy(),
        "log_d": out.ledger["log_d_ph"].cpu().numpy(),
    }
    return rp, out.abstain.cpu().numpy().astype(bool), out.ledger["zone_id"].cpu().numpy().astype(int), extra


def _forensic_struggle_audit(
    df: pd.DataFrame,
    y_true_pct: np.ndarray,
    y_pred_pct: np.ndarray,
    zone_ids: np.ndarray,
    extra: dict[str, np.ndarray],
    abstain: np.ndarray | None = None,
) -> dict[str, Any]:
    """Identify exactly WHERE & WHY the model struggles inside each 20% removal band."""
    valid = np.isfinite(y_true_pct) & np.isfinite(y_pred_pct)
    if abstain is not None:
        valid = valid & (~abstain)

    out: dict[str, Any] = {}
    for label, lo, hi in REMOVAL_BANDS_20PCT:
        if lo <= 0.0:
            idx = np.flatnonzero(valid & (y_true_pct < hi))
        else:
            idx = np.flatnonzero(valid & (y_true_pct >= lo) & (y_true_pct < hi))
        if len(idx) == 0:
            out[label] = {"n": 0, "zone_breakdown": {}, "top_worst_cases": []}
            continue
        errs = y_pred_pct[idx] - y_true_pct[idx]
        abs_errs = np.abs(errs)

        # Zone breakdown inside this 20% band
        z_bd: dict[str, dict[str, Any]] = {}
        for zid, zname in enumerate(ZONE_NAMES):
            zm = zone_ids[idx] == zid
            if int(np.sum(zm)) > 0:
                z_bd[zname] = {
                    "n": int(np.sum(zm)),
                    "share_pct": round(float(100.0 * np.mean(zm)), 1),
                    "mae": round(float(np.mean(abs_errs[zm])), 2),
                    "bias": round(float(np.mean(errs[zm])), 2),
                }

        # Top 5 worst-error examples inside this 20% band
        order = np.argsort(-abs_errs)[:5]
        worst = []
        for k in order:
            ri = int(idx[k])
            row = df.iloc[ri]
            worst.append({
                "compound": str(row.get("compound_name", "")),
                "membrane": str(row.get("membrane_name", "")),
                "mem_class": str(row.get("membrane_class", "")),
                "zone": ZONE_NAMES[int(zone_ids[ri])],
                "true_pct": round(float(y_true_pct[ri]), 1),
                "pred_pct": round(float(y_pred_pct[ri]), 1),
                "err_pp": round(float(errs[k]), 1),
                "lambda": round(float(extra["lambda"][ri]), 2),
                "z_bar": round(float(extra["z_bar"][ri]), 2),
                "log_d": round(float(extra["log_d"][ri]), 2),
                "ph": round(float(row.get("ph", float("nan"))), 2) if pd.notna(row.get("ph")) else None,
            })

        out[label] = {
            "n": int(len(idx)),
            "mae": round(float(np.mean(abs_errs)), 2),
            "bias": round(float(np.mean(errs)), 2),
            "zone_breakdown": z_bd,
            "top_worst_cases": worst,
        }
    return out


def _print_band_line(name: str, pack: dict[str, Any]) -> None:
    b = pack["bands_20pct"]
    parts = []
    for lbl, _, _ in REMOVAL_BANDS_20PCT:
        v = b[lbl]
        if v["n"] == 0 or v["mae"] is None or v["bias"] is None:
            parts.append(f"{lbl}:—")
        else:
            parts.append(f"{lbl}:{v['mae']:4.1f}({v['bias']:+5.1f})")
    mae_s = f"{pack['mae']:5.2f}" if pack.get("mae") is not None else "  N/A"
    r2_s = f"{pack['r2']:+6.3f}" if pack.get("r2") is not None else "   N/A"
    print(f"  {name:24s} | MAE={mae_s} R2={r2_s} | " + " | ".join(parts), flush=True)


def main() -> None:
    t0 = time.time()
    M6_DIR.mkdir(parents=True, exist_ok=True)
    df_nat = load_nature_dataset(validate=True)
    df_trocs = load_unified_troc_corpus()
    df_pfas = load_pfas_external_dataset(uncensored_only=True, verify_sha256=True, validate=True)
    df_ions = _ions_to_canonical_frame(load_est_inorg_ions_dataset())
    df_zen = load_zenodo_2025_dataset()

    eng_pure = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter(learnable_sharpness=False))
    report: dict[str, Any] = {}

    # ==========================================================================
    # PART 1: Multi-Corpus Holdouts (strict ref-disjoint fit / OOF-cal -> holdouts)
    # ==========================================================================
    print("\n================ M6c PART 1: Multi-Corpus Holdouts — 5 Equal 20% Bands ================", flush=True)
    pfas_tr, pfas_hold = _ref_disjoint_split(df_pfas, holdout_frac=0.30, seed=42)
    ions_tr, ions_hold = _ref_disjoint_split(df_ions, holdout_frac=0.30, seed=42)
    df_train_full = pd.concat([df_trocs, pfas_tr, ions_tr], ignore_index=True)

    # Strict ref-disjoint fit / OOF-cal split so calibrators NEVER fit in-sample (fixes P-149, P-176)
    trocs_fit, trocs_cal = _ref_disjoint_split(df_trocs, holdout_frac=0.18, seed=43)
    pfas_fit, pfas_cal = _ref_disjoint_split(pfas_tr, holdout_frac=0.18, seed=43)
    ions_fit, ions_cal = _ref_disjoint_split(ions_tr, holdout_frac=0.18, seed=43)
    df_fit = pd.concat([trocs_fit, pfas_fit, ions_fit], ignore_index=True)
    df_cal_oof = pd.concat([trocs_cal, pfas_cal, ions_cal], ignore_index=True)

    eng_v22 = train_zone_specialized_engine(
        df_fit,
        staged=True,
        enable_dual_pathway_nf=True,
        abraham_dropout_p=0.50,
        use_gate_weights=True,
        use_zone_balance=True,
        epochs_p1=85,
        epochs_p2=55,
        epochs_p3=25,
        seed=42,
    )
    eng_v22.eval()

    b_cal_oof = dataframe_to_batch(df_cal_oof, "cpu")
    cal_zps = fit_zone_calibrator(eng_v22, b_cal_oof, mode="scalar_zps")
    cal_zpc = fit_zone_calibrator(eng_v22, b_cal_oof, mode="conditioned_zpc")
    cal_b5_glob = fit_monotone_band_calibrator(eng_v22, b_cal_oof, per_zone=False, reg_weight=3.0e-3)
    cal_b5_zone = fit_monotone_band_calibrator(eng_v22, b_cal_oof, per_zone=True, reg_weight=4.0e-3)

    print("Global 20%-Band Monotone Knots [0,20,40,60,80,100]% (OOF):", cal_b5_glob.export_knot_table(), flush=True)
    print("Zone x 20%-Band Monotone Knots [0,20,40,60,80,100]% (OOF):", json.dumps(cal_b5_zone.export_knot_table()), flush=True)

    holdouts = {
        "ions_unseen_refs_holdout": ions_hold,
        "pfas_unseen_refs_holdout": pfas_hold,
        "zenodo_2025_untouched": df_zen,
    }
    xgb_p = fit_predict_xgboost(df_train_full, holdouts, seed=42)
    rf_p = fit_predict_random_forest(df_train_full, holdouts, seed=42)
    mlp_p = fit_predict_blackbox_mlp(df_train_full, holdouts, seed=42)
    hyb_p = fit_predict_unconstrained_residual_hybrid(df_train_full, holdouts, seed=42)

    mc_out: dict[str, Any] = {
        "global_20pct_knots": cal_b5_glob.export_knot_table(),
        "zone_20pct_knots": cal_b5_zone.export_knot_table(),
        "holdouts": {},
        "forensic_audit_raw_physics": {},
        "forensic_audit": {},
    }
    for hkey, df_h in holdouts.items():
        yt = 100.0 * df_h["rejection_frac"].to_numpy(dtype=np.float64)
        gp = cv_group_labels(df_h, "inchikey")
        p_pure, abst, zn, _ = _predict(eng_pure, None, df_h)
        p_raw, _, _, extra_v = _predict(eng_v22, None, df_h)
        p_zps, _, _, _ = _predict(eng_v22, cal_zps, df_h)
        p_zpc, _, _, _ = _predict(eng_v22, cal_zpc, df_h)
        p_b5g, _, _, _ = _predict(eng_v22, cal_b5_glob, df_h)
        p_b5z, _, _, _ = _predict(eng_v22, cal_b5_zone, df_h)

        # Uniform pure-physics zone_id `zn` across all models (P-184)
        hpack = {
            "Pure_Physics": _eval_pack_20pct(yt, p_pure, gp, zn, abst),
            "Zone_v22_Raw": _eval_pack_20pct(yt, p_raw, gp, zn, abst),
            "Zone_v22_plus_ZPS": _eval_pack_20pct(yt, p_zps, gp, zn, abst),
            "Zone_v22_plus_ZPC": _eval_pack_20pct(yt, p_zpc, gp, zn, abst),
            "Zone_v22_20pct_Global": _eval_pack_20pct(yt, p_b5g, gp, zn, abst),
            "Zone_v22_20pct_PerZone": _eval_pack_20pct(yt, p_b5z, gp, zn, abst),
            "XGBoost": _eval_pack_20pct(yt, xgb_p[hkey], gp, zn, abst),
            "Random_Forest": _eval_pack_20pct(yt, rf_p[hkey], gp, zn, abst),
            "BlackBox_MLP": _eval_pack_20pct(yt, mlp_p[hkey], gp, zn, abst),
            "Unconstrained_Hybrid": _eval_pack_20pct(yt, hyb_p[hkey], gp, zn, abst),
        }
        print(f"\n--- Multi-Corpus Holdout [{hkey}] (MAE(Bias) per 20% band) ---", flush=True)
        for mk, mv in hpack.items():
            _print_band_line(mk, mv)

        mc_out["holdouts"][hkey] = hpack
        # Audit BOTH raw physics predictions and calibrated spline predictions (P-206)
        mc_out["forensic_audit_raw_physics"][hkey] = _forensic_struggle_audit(df_h, yt, p_raw, zn, extra_v, abst)
        mc_out["forensic_audit"][hkey] = _forensic_struggle_audit(df_h, yt, p_b5z, zn, extra_v, abst)
    report["multicorpus_holdouts"] = mc_out

    # ==========================================================================
    # PART 2: Nature Internal CV — Fold-Safe 5-Band (20%-Wide) Calibration & Forensics
    # ==========================================================================
    print("\n================ M6c PART 2: Nature Internal CV — 5 Equal 20% Bands ================", flush=True)
    y_all = 100.0 * df_nat["rejection_frac"].to_numpy(dtype=np.float64)
    grp_all = cv_group_labels(df_nat, "inchikey")
    p_pure_all, _, zn_pure_all, _ = _predict(eng_pure, None, df_nat)

    cv_out: dict[str, Any] = {}
    cv_forensics_raw: dict[str, Any] = {}
    cv_forensics: dict[str, Any] = {}
    proto_group_col = {
        "molecule": "inchikey",
        "membrane_lomo": "membrane_name",
        "reference": "reference",
    }

    for proto in ("molecule", "membrane_lomo", "reference"):
        splits = make_cv_splits(df_nat, proto)
        # Uniform protocol-agnostic training mode (no post-hoc protocol cherry-picking, P-177!)
        use_staged = True
        ep_scale = 0.65 if proto == "membrane_lomo" else 0.85

        oof_idx, oof_z = [], []
        oof_m: dict[str, list[np.ndarray]] = {
            "Pure_Physics": [],
            "Zone_Physics_Raw": [],
            "Zone_plus_ZPS": [],
            "Zone_20pct_Global": [],
            "Zone_20pct_PerZone": [],
            "XGBoost": [],
            "Unconstrained_Hybrid": [],
        }
        oof_extra = {"lambda": [], "z_bar": [], "log_d": []}

        for fi, (tr_idx, te_idx, _) in enumerate(splits):
            df_tr = df_nat.iloc[tr_idx].reset_index(drop=True)
            df_te = df_nat.iloc[te_idx].reset_index(drop=True)

            # Group-disjoint inner split so calibrators fit strictly on OOF predictions (P-149)
            g_inner = cv_group_labels(df_tr, proto_group_col[proto])
            gss = GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=42 + fi)
            sub_fit, sub_cal = next(gss.split(np.arange(len(df_tr)), groups=g_inner))
            df_sub_fit = df_tr.iloc[sub_fit].reset_index(drop=True)
            df_sub_cal = df_tr.iloc[sub_cal].reset_index(drop=True)

            eng = train_zone_specialized_engine(
                df_sub_fit,
                staged=use_staged,
                enable_dual_pathway_nf=True,
                abraham_dropout_p=0.50,
                epochs_p1=int(55 * ep_scale),
                epochs_p2=int(25 * ep_scale),
                epochs_p3=int(14 * ep_scale),
                seed=42 + fi,
            )
            b_cal = dataframe_to_batch(df_sub_cal, "cpu")
            c_zps = fit_zone_calibrator(eng, b_cal, mode="scalar_zps", reg_weight=2.0e-3)
            c_b5g = fit_monotone_band_calibrator(eng, b_cal, per_zone=False, reg_weight=4.0e-3)
            c_b5z = fit_monotone_band_calibrator(eng, b_cal, per_zone=True, reg_weight=6.0e-3)

            pr, _, _, ex = _predict(eng, None, df_te)
            pz, _, _, _ = _predict(eng, c_zps, df_te)
            p5g, _, _, _ = _predict(eng, c_b5g, df_te)
            p5z, _, _, _ = _predict(eng, c_b5z, df_te)

            ev = {"te": df_te}
            pxgb = fit_predict_xgboost(df_tr, ev, seed=42 + fi)["te"]
            phyb = fit_predict_unconstrained_residual_hybrid(df_tr, ev, seed=42 + fi)["te"]

            oof_idx.append(te_idx)
            oof_z.append(zn_pure_all[te_idx])
            oof_m["Pure_Physics"].append(p_pure_all[te_idx])
            oof_m["Zone_Physics_Raw"].append(pr)
            oof_m["Zone_plus_ZPS"].append(pz)
            oof_m["Zone_20pct_Global"].append(p5g)
            oof_m["Zone_20pct_PerZone"].append(p5z)
            oof_m["XGBoost"].append(pxgb)
            oof_m["Unconstrained_Hybrid"].append(phyb)
            for k in oof_extra:
                oof_extra[k].append(ex[k])

        idx_cat = np.concatenate(oof_idx)
        yt_cat = y_all[idx_cat]
        gp_cat = grp_all[idx_cat]
        zn_cat = np.concatenate(oof_z)
        ex_cat = {k: np.concatenate(v) for k, v in oof_extra.items()}

        ppack = {mk: _eval_pack_20pct(yt_cat, np.concatenate(mv), gp_cat, zn_cat) for mk, mv in oof_m.items()}
        print(f"\n--- Nature CV [{proto}] (MAE(Bias) per 20% band) ---", flush=True)
        for mk, mv in ppack.items():
            _print_band_line(mk, mv)

        cv_out[proto] = ppack
        df_cat = df_nat.iloc[idx_cat].reset_index(drop=True)
        cv_forensics_raw[proto] = _forensic_struggle_audit(
            df_cat, yt_cat, np.concatenate(oof_m["Zone_Physics_Raw"]), zn_cat, ex_cat
        )
        cv_forensics[proto] = _forensic_struggle_audit(
            df_cat, yt_cat, np.concatenate(oof_m["Zone_20pct_PerZone"]), zn_cat, ex_cat
        )

    report["nature_cv"] = cv_out
    report["nature_cv_forensics_raw_physics"] = cv_forensics_raw
    report["nature_cv_forensics"] = cv_forensics

    # ==========================================================================
    # PART 3: Monotonicity Verification After 20%-Band Calibration
    # ==========================================================================
    nf_rows = df_nat[(df_nat["membrane_name"] == "NF270") & (df_nat["reported_charge"] < 0)]
    template = nf_rows.iloc[0].copy() if len(nf_rows) else df_nat.iloc[0].copy()
    ph_grid = [2.0, 3.0, 3.6, 4.5, 5.5, 7.0, 8.5, 10.0]
    df_ph = pd.DataFrame([template.to_dict() for _ in ph_grid])
    df_ph["ph"] = ph_grid
    df_ph["ionic_strength_mol_m3"] = 10.0
    df_ph["zeta_mV"] = float("nan")  # Allow amphoteric IEP physics across pH < IEP (P-192)
    i_grid = [1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0]
    df_is = pd.DataFrame([template.to_dict() for _ in i_grid])
    df_is["ph"] = 7.0
    df_is["ionic_strength_mol_m3"] = i_grid

    ph_b5z, _, _, _ = _predict(eng_v22, cal_b5_zone, df_ph)
    is_b5z, _, _, _ = _predict(eng_v22, cal_b5_zone, df_is)
    print(f"\nMonotonicity (+Zone x 20%-Band): pH 2->10 = {ph_b5z[0]:.1f}% -> {ph_b5z[-1]:.1f}% | I 1->200 mM = {is_b5z[0]:.1f}% -> {is_b5z[-1]:.1f}%", flush=True)
    report["monotonicity_20pct"] = {
        "ph_sweep": [round(float(x), 2) for x in ph_b5z],
        "is_sweep": [round(float(x), 2) for x in is_b5z],
        "ph_interior_monotone_above_iep": bool(np.all(np.diff(ph_b5z[2:]) >= -0.5)),
        "is_interior_monotone_nonincreasing": bool(np.all(np.diff(is_b5z) <= 0.5)),
    }

    report["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nDONE in {report['elapsed_sec']}s! Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
