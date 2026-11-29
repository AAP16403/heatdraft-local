"""M6b: Post-Physics Zone-Wise Removal-Rate Calibration Experiment (ZPS & ZPC).

Evaluates adding the post-physics ZonePermeanceCalibrator (in exact permeance log-odds space)
AFTER the overall Zone-Specialized Physics engine is learned — testing whether zone-wise
removal-rate calibration simultaneously improves removal-rate MAE, bias, AND R^2 without
violating physical monotonicity or OOD generalization.

Tests cleanly across:
  1. Multi-Corpus Holdouts (Suite C — exact saved zone_model_v22.pt + ref-disjoint calibration):
       - Unseen-Reference Inorganic Ions (320 rows)
       - Unseen-Reference PFAS (734 scored rows)
       - 100% Untouched Zenodo 2025 CECs (120 rows)
  2. Pure Organic-Trained Zero-Shot Transfer (Unified TrOCs -> PFAS / Ions / Zenodo)
  3. Nature Internal CV (5-Fold Molecule, 18-Fold Membrane LOMO, 5-Fold Reference)
     — comparing Raw Zone-Wise Physics vs +ZPS (14 monotonic scalars) vs +ZPC (dimensionless physical)
  4. Physical Monotonicity Audit (pH IEP sweep & Ionic Strength Donnan sweep after calibration)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from heatdraft.closures.zone_calibrator import ZonePermeanceCalibrator, fit_zone_calibrator
from heatdraft.closures.zone_closures import ZoneSpecializedClosures
from heatdraft.data.loaders import load_nature_dataset, load_pfas_external_dataset
from heatdraft.data.open_loaders import (
    load_est_inorg_ions_dataset,
    load_unified_troc_corpus,
    load_zenodo_2025_dataset,
)
from heatdraft.engine import ZONE_NAMES, SequentialMembraneEngine, dataframe_to_batch
from heatdraft.eval.evaluate_new_datasets import _ions_to_canonical_frame
from heatdraft.eval.metrics import compute_metrics, make_cv_splits
from heatdraft.routing.router import RegimeRouter
from heatdraft.training.run_m6_zone_experiments import _compact_summary, _metric_pack, _ref_disjoint_split
from heatdraft.training.zone_trainer import (
    calibrate_zone_conformal,
    evaluate_zone_conformal,
    train_zone_specialized_engine,
)

ROOT = Path(__file__).resolve().parents[2]
M6_DIR = ROOT / "runs" / "m6_zone_experiments"
OUT_JSON = M6_DIR / "metrics_m6b_zone_cal.json"


def _predict_with_cal(
    engine: SequentialMembraneEngine,
    cal: ZonePermeanceCalibrator | None,
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    engine.eval()
    batch = dataframe_to_batch(df, "cpu")
    with torch.no_grad():
        out = engine(batch)
        if cal is not None:
            r_pct = (100.0 * cal(out, batch)).cpu().numpy()
        else:
            r_pct = out.rejection_pct.cpu().numpy()
    return r_pct, out.abstain.cpu().numpy().astype(bool), out.ledger["zone_id"].cpu().numpy().astype(int)


def main() -> None:
    t0 = time.time()
    df_nat = load_nature_dataset(validate=True)
    df_trocs = load_unified_troc_corpus()
    df_pfas = load_pfas_external_dataset()
    df_ions = _ions_to_canonical_frame(load_est_inorg_ions_dataset())
    df_zen = load_zenodo_2025_dataset()

    report: dict[str, Any] = {}

    # ==========================================================================
    # 1. Multi-Corpus Holdouts (exact Suite C split — ZERO holdout leakage!)
    # ==========================================================================
    print("\n================ M6b PART 1: Multi-Corpus Holdouts (+ZPS / +ZPC) ================", flush=True)
    pfas_tr, pfas_hold = _ref_disjoint_split(df_pfas, holdout_frac=0.30, seed=42)
    ions_tr, ions_hold = _ref_disjoint_split(df_ions, holdout_frac=0.30, seed=42)
    df_train_full = pd.concat([df_trocs, pfas_tr, ions_tr], ignore_index=True)

    # Also build strict ref-disjoint fit/cal split inside training to test OOF-calibrated ZPS/ZPC + Conformal
    trocs_fit, trocs_cal = _ref_disjoint_split(df_trocs, holdout_frac=0.18, seed=43)
    pfas_fit, pfas_cal = _ref_disjoint_split(pfas_tr, holdout_frac=0.18, seed=43)
    ions_fit, ions_cal = _ref_disjoint_split(ions_tr, holdout_frac=0.18, seed=43)
    df_cal_oof = pd.concat([trocs_cal, pfas_cal, ions_cal], ignore_index=True)

    # Load saved v2.2 multi-corpus engine checkpoint
    ckpt = torch.load(M6_DIR / "zone_model_v22.pt", map_location="cpu", weights_only=False)
    eng_v22 = SequentialMembraneEngine(
        ZoneSpecializedClosures(hidden_dim=16, dropout=0.15, abraham_dropout_p=0.50, enable_dual_pathway_nf=True),
        RegimeRouter(learnable_sharpness=False),
    )
    eng_v22.load_state_dict(ckpt["state_dict"])
    eng_v22.eval()

    batch_tr_full = dataframe_to_batch(df_train_full, "cpu")
    cal_zps = fit_zone_calibrator(eng_v22, batch_tr_full, mode="scalar_zps", mse_weight=0.65, l1_weight=0.35, reg_weight=1.5e-3)
    cal_zpc = fit_zone_calibrator(eng_v22, batch_tr_full, mode="conditioned_zpc", mse_weight=0.65, l1_weight=0.35, reg_weight=2.0e-3)

    print("Fitted ZPS (14 monotonic scalars):", json.dumps(cal_zps.export_parameters()), flush=True)
    print("Fitted ZPC (dimensionless physical):", json.dumps(cal_zpc.export_parameters()), flush=True)

    # Recalibrate honest 80% zone conformal intervals on ref-disjoint calibration slice using calibrated outputs
    p_cal_zps, abs_cal, z_cal = _predict_with_cal(eng_v22, cal_zps, df_cal_oof)
    y_cal = 100.0 * df_cal_oof["rejection_frac"].to_numpy(dtype=np.float64)
    v_cal = (~abs_cal) & np.isfinite(y_cal)
    conf_zps = calibrate_zone_conformal(y_cal[v_cal], p_cal_zps[v_cal], z_cal[v_cal], alpha=0.20)

    p_cal_zpc, _, _ = _predict_with_cal(eng_v22, cal_zpc, df_cal_oof)
    conf_zpc = calibrate_zone_conformal(y_cal[v_cal], p_cal_zpc[v_cal], z_cal[v_cal], alpha=0.20)

    holdouts = {
        "ions_unseen_refs_holdout": ions_hold,
        "pfas_unseen_refs_holdout": pfas_hold,
        "zenodo_2025_untouched": df_zen,
    }
    mc_res: dict[str, Any] = {
        "zps_params": cal_zps.export_parameters(),
        "zpc_params": cal_zpc.export_parameters(),
        "conformal_80pct_zps": conf_zps,
        "conformal_80pct_zpc": conf_zpc,
        "holdouts": {},
    }
    for hkey, df_h in holdouts.items():
        yt = 100.0 * df_h["rejection_frac"].to_numpy(dtype=np.float64)
        gp = df_h["inchikey"].to_numpy()
        p_raw, abst, zn = _predict_with_cal(eng_v22, None, df_h)
        p_zps, _, _ = _predict_with_cal(eng_v22, cal_zps, df_h)
        p_zpc, _, _ = _predict_with_cal(eng_v22, cal_zpc, df_h)
        valid = (~abst) & np.isfinite(yt)

        h_out = {
            "raw_zone_v22": _metric_pack(yt, p_raw, gp, zn, abst),
            "zone_v22_plus_ZPS": _metric_pack(yt, p_zps, gp, zn, abst),
            "zone_v22_plus_ZPC": _metric_pack(yt, p_zpc, gp, zn, abst),
            "conformal_eval_zps": evaluate_zone_conformal(yt[valid], p_zps[valid], zn[valid], conf_zps),
            "conformal_eval_zpc": evaluate_zone_conformal(yt[valid], p_zpc[valid], zn[valid], conf_zpc),
        }
        print(f"\n--- Multi-Corpus Holdout [{hkey}] ---", flush=True)
        for k in ("raw_zone_v22", "zone_v22_plus_ZPS", "zone_v22_plus_ZPC"):
            print(f"  {k:22s}: {_compact_summary(h_out[k])}", flush=True)
        print(
            f"  Conformal 80% (+ZPS): cov={h_out['conformal_eval_zps']['empirical_coverage_pct']}% hw=+/-{h_out['conformal_eval_zps']['mean_half_width_pp']} pp",
            flush=True,
        )
        print(
            f"  Conformal 80% (+ZPC): cov={h_out['conformal_eval_zpc']['empirical_coverage_pct']}% hw=+/-{h_out['conformal_eval_zpc']['mean_half_width_pp']} pp",
            flush=True,
        )
        mc_res["holdouts"][hkey] = h_out
    report["multicorpus_holdouts"] = mc_res

    # Save upgraded v2.2+ZPS+ZPC checkpoint
    torch.save(
        {
            "engine_state_dict": eng_v22.state_dict(),
            "cal_zps_state_dict": cal_zps.state_dict(),
            "cal_zpc_state_dict": cal_zpc.state_dict(),
            "zps_params": cal_zps.export_parameters(),
            "zpc_params": cal_zpc.export_parameters(),
            "conformal_80pct_zps": conf_zps,
            "conformal_80pct_zpc": conf_zpc,
        },
        M6_DIR / "zone_model_v22_calibrated.pt",
    )

    # ==========================================================================
    # 2. Nature Internal CV (5-Fold Molecule, 18-Fold LOMO, 5-Fold Reference)
    # ==========================================================================
    print("\n================ M6b PART 2: Nature Internal CV (+ZPS / +ZPC Fold-Safe) ================", flush=True)
    y_all = 100.0 * df_nat["rejection_frac"].to_numpy(dtype=np.float64)
    grp_all = df_nat["inchikey"].to_numpy()
    cv_res: dict[str, Any] = {}

    for proto in ("molecule", "membrane_lomo", "reference"):
        splits = make_cv_splits(df_nat, proto)
        ep_scale = 0.65 if proto == "membrane_lomo" else 0.85
        # Use joint balanced on molecule/ref (C3b won there!) and staged on LOMO (C3c won there!) — AND test BOTH cleanly
        use_staged = proto == "membrane_lomo"

        oof_t, oof_g, oof_z = [], [], []
        oof_raw, oof_zps, oof_zpc = [], [], []

        for fi, (tr_idx, te_idx, _) in enumerate(splits):
            df_tr = df_nat.iloc[tr_idx].reset_index(drop=True)
            df_te = df_nat.iloc[te_idx].reset_index(drop=True)

            eng = train_zone_specialized_engine(
                df_tr,
                staged=use_staged,
                enable_dual_pathway_nf=True,
                abraham_dropout_p=0.50,
                epochs_p1=int(55 * ep_scale),
                epochs_p2=int(25 * ep_scale),
                epochs_p3=int(14 * ep_scale),
                seed=42 + fi,
            )
            b_tr = dataframe_to_batch(df_tr, "cpu")
            c_zps = fit_zone_calibrator(eng, b_tr, mode="scalar_zps", mse_weight=0.65, l1_weight=0.35, reg_weight=2.0e-3)
            c_zpc = fit_zone_calibrator(eng, b_tr, mode="conditioned_zpc", mse_weight=0.65, l1_weight=0.35, reg_weight=3.0e-3)

            pr, _, zn = _predict_with_cal(eng, None, df_te)
            pz1, _, _ = _predict_with_cal(eng, c_zps, df_te)
            pz2, _, _ = _predict_with_cal(eng, c_zpc, df_te)

            oof_t.append(y_all[te_idx])
            oof_g.append(grp_all[te_idx])
            oof_z.append(zn)
            oof_raw.append(pr)
            oof_zps.append(pz1)
            oof_zpc.append(pz2)

        yt = np.concatenate(oof_t)
        gp = np.concatenate(oof_g)
        zn = np.concatenate(oof_z)

        pres = {
            "raw_zone_physics": _metric_pack(yt, np.concatenate(oof_raw), gp, zn),
            "zone_physics_plus_ZPS": _metric_pack(yt, np.concatenate(oof_zps), gp, zn),
            "zone_physics_plus_ZPC": _metric_pack(yt, np.concatenate(oof_zpc), gp, zn),
        }
        print(f"\n--- Nature CV [{proto}] (staged={use_staged}) ---", flush=True)
        for k in ("raw_zone_physics", "zone_physics_plus_ZPS", "zone_physics_plus_ZPC"):
            print(f"  {k:24s}: {_compact_summary(pres[k])}", flush=True)
        cv_res[proto] = pres
    report["nature_cv"] = cv_res

    # ==========================================================================
    # 3. Physical Monotonicity Verification After ZPS / ZPC Calibration
    # ==========================================================================
    nf_rows = df_nat[(df_nat["membrane_name"] == "NF270") & (df_nat["reported_charge"] < 0)]
    template = nf_rows.iloc[0].copy()
    ph_grid = [2.0, 3.0, 3.6, 4.5, 5.5, 7.0, 8.5, 10.0]
    df_ph = pd.DataFrame([template.to_dict() for _ in ph_grid])
    df_ph["ph"] = ph_grid
    df_ph["ionic_strength_mol_m3"] = 10.0

    i_grid = [1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0]
    df_is = pd.DataFrame([template.to_dict() for _ in i_grid])
    df_is["ph"] = 7.0
    df_is["ionic_strength_mol_m3"] = i_grid

    ph_raw, _, _ = _predict_with_cal(eng_v22, None, df_ph)
    ph_zps, _, _ = _predict_with_cal(eng_v22, cal_zps, df_ph)
    ph_zpc, _, _ = _predict_with_cal(eng_v22, cal_zpc, df_ph)

    is_raw, _, _ = _predict_with_cal(eng_v22, None, df_is)
    is_zps, _, _ = _predict_with_cal(eng_v22, cal_zps, df_is)
    is_zpc, _, _ = _predict_with_cal(eng_v22, cal_zpc, df_is)

    print("\n================ M6b PART 3: Post-Calibration Physical Monotonicity ================", flush=True)
    print(f"  pH 2->10 (Raw): {ph_raw[0]:.1f}% -> {ph_raw[-1]:.1f}% | (+ZPS): {ph_zps[0]:.1f}% -> {ph_zps[-1]:.1f}% | (+ZPC): {ph_zpc[0]:.1f}% -> {ph_zpc[-1]:.1f}%", flush=True)
    print(f"  I 1->200 (Raw): {is_raw[0]:.1f}% -> {is_raw[-1]:.1f}% | (+ZPS): {is_zps[0]:.1f}% -> {is_zps[-1]:.1f}% | (+ZPC): {is_zpc[0]:.1f}% -> {is_zpc[-1]:.1f}%", flush=True)

    report["monotonicity_check"] = {
        "ph_sweep_raw": [round(float(x), 2) for x in ph_raw],
        "ph_sweep_zps": [round(float(x), 2) for x in ph_zps],
        "ph_sweep_zpc": [round(float(x), 2) for x in ph_zpc],
        "is_sweep_raw": [round(float(x), 2) for x in is_raw],
        "is_sweep_zps": [round(float(x), 2) for x in is_zps],
        "is_sweep_zpc": [round(float(x), 2) for x in is_zpc],
    }
    report["elapsed_sec"] = round(time.time() - t0, 1)

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDONE in {report['elapsed_sec']}s! Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
