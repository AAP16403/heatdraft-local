"""M6b: Post-Physics Zone-Wise Removal-Rate Calibration Experiment (ZPS & ZPC).

Evaluates adding the post-physics ZonePermeanceCalibrator (in exact permeance log-odds space)
AFTER the Zone-Specialized Physics engine is learned — strictly fitting calibrators on
held-out out-of-sample predictions and calibrating split-conformal intervals on an independent
reference-disjoint slice (zero in-sample leakage, fixes P-149, P-171, P-176, P-177, P-190).

Tests cleanly across:
  1. Multi-Corpus Holdouts (3-way ref-disjoint fit / cal / conformal split -> untouched holdouts):
       - Unseen-Reference Inorganic Ions
       - Unseen-Reference PFAS
       - Untouched Zenodo 2025 CECs
  2. Nature Internal CV (5-Fold Molecule, Membrane LOMO, 5-Fold Reference — uniform staged=True)
     — comparing Raw Zone-Wise Physics vs +ZPS (14 monotonic scalars) vs +ZPC (dimensionless physical)
  3. Physical Monotonicity Audit (pH IEP sweep with zeta_mV=NaN & Ionic Strength Donnan sweep)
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

from heatdraft.closures.zone_calibrator import ZonePermeanceCalibrator, fit_zone_calibrator
from heatdraft.data.loaders import load_nature_dataset, load_pfas_external_dataset
from heatdraft.data.open_loaders import (
    load_est_inorg_ions_dataset,
    load_unified_troc_corpus,
    load_zenodo_2025_dataset,
)
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
from heatdraft.eval.evaluate_new_datasets import _ions_to_canonical_frame
from heatdraft.eval.metrics import cv_group_labels, make_cv_splits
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


def _three_way_ref_split(
    df: pd.DataFrame,
    cal_frac: float = 0.15,
    conf_frac: float = 0.15,
    seed: int = 43,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Strict 3-way NFKC reference-disjoint split: fit (~70%) / calibrator (~15%) / conformal (~15%)."""
    df_fit, df_rest = _ref_disjoint_split(df, holdout_frac=cal_frac + conf_frac, seed=seed)
    rel_conf = conf_frac / max(cal_frac + conf_frac, 1e-6)
    df_cal, df_conf = _ref_disjoint_split(df_rest, holdout_frac=rel_conf, seed=seed + 1)
    return df_fit, df_cal, df_conf


def main() -> None:
    t0 = time.time()
    M6_DIR.mkdir(parents=True, exist_ok=True)
    df_nat = load_nature_dataset(validate=True)
    df_trocs = load_unified_troc_corpus()
    df_pfas = load_pfas_external_dataset(uncensored_only=True, verify_sha256=True, validate=True)
    df_ions = _ions_to_canonical_frame(load_est_inorg_ions_dataset())
    df_zen = load_zenodo_2025_dataset()

    report: dict[str, Any] = {}

    # ==========================================================================
    # 1. Multi-Corpus Holdouts (strict 3-way ref-disjoint split — ZERO leakage!)
    # ==========================================================================
    print("\n================ M6b PART 1: Multi-Corpus Holdouts (+ZPS / +ZPC) ================", flush=True)
    pfas_tr, pfas_hold = _ref_disjoint_split(df_pfas, holdout_frac=0.30, seed=42)
    ions_tr, ions_hold = _ref_disjoint_split(df_ions, holdout_frac=0.30, seed=42)

    # Strict 3-way ref-disjoint partition inside training: fit -> cal (OOF ZPS/ZPC) -> conf (exact split conformal)
    trocs_fit, trocs_cal, trocs_conf = _three_way_ref_split(df_trocs, cal_frac=0.15, conf_frac=0.15, seed=43)
    pfas_fit, pfas_cal, pfas_conf = _three_way_ref_split(pfas_tr, cal_frac=0.15, conf_frac=0.15, seed=43)
    ions_fit, ions_cal, ions_conf = _three_way_ref_split(ions_tr, cal_frac=0.15, conf_frac=0.15, seed=43)

    df_fit = pd.concat([trocs_fit, pfas_fit, ions_fit], ignore_index=True)
    df_cal_oof = pd.concat([trocs_cal, pfas_cal, ions_cal], ignore_index=True)
    df_conf_oof = pd.concat([trocs_conf, pfas_conf, ions_conf], ignore_index=True)

    # Train base engine strictly on df_fit (100% disjoint from df_cal_oof and df_conf_oof; fixes P-149, P-171, P-176)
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

    # Fit ZPS & ZPC strictly on HELD-OUT df_cal_oof predictions (zero in-sample overfitting, P-149)
    batch_cal_oof = dataframe_to_batch(df_cal_oof, "cpu")
    cal_zps = fit_zone_calibrator(eng_v22, batch_cal_oof, mode="scalar_zps", mse_weight=0.65, l1_weight=0.35, reg_weight=1.5e-3)
    cal_zpc = fit_zone_calibrator(eng_v22, batch_cal_oof, mode="conditioned_zpc", mse_weight=0.65, l1_weight=0.35, reg_weight=2.0e-3)

    print("Fitted ZPS (14 monotonic scalars, OOF):", json.dumps(cal_zps.export_parameters()), flush=True)
    print("Fitted ZPC (dimensionless physical, OOF):", json.dumps(cal_zpc.export_parameters()), flush=True)

    # Calibrate exact split-conformal 80% intervals on strictly independent df_conf_oof (fixes P-171!)
    p_conf_zps, abs_conf, z_conf = _predict_with_cal(eng_v22, cal_zps, df_conf_oof)
    y_conf = 100.0 * df_conf_oof["rejection_frac"].to_numpy(dtype=np.float64)
    v_conf = (~abs_conf) & np.isfinite(y_conf)
    conf_zps = calibrate_zone_conformal(y_conf[v_conf], p_conf_zps[v_conf], z_conf[v_conf], alpha=0.20)

    p_conf_zpc, _, _ = _predict_with_cal(eng_v22, cal_zpc, df_conf_oof)
    conf_zpc = calibrate_zone_conformal(y_conf[v_conf], p_conf_zpc[v_conf], z_conf[v_conf], alpha=0.20)

    holdouts = {
        "ions_unseen_refs_holdout": ions_hold,
        "pfas_unseen_refs_holdout": pfas_hold,
        "zenodo_2025_untouched": df_zen,
    }
    mc_res: dict[str, Any] = {
        "split_sizes": {
            "fit_rows": int(len(df_fit)),
            "calibrator_oof_rows": int(len(df_cal_oof)),
            "conformal_oof_rows": int(len(df_conf_oof)),
        },
        "zps_params": cal_zps.export_parameters(),
        "zpc_params": cal_zpc.export_parameters(),
        "conformal_80pct_zps": conf_zps,
        "conformal_80pct_zpc": conf_zpc,
        "holdouts": {},
    }
    for hkey, df_h in holdouts.items():
        yt = 100.0 * df_h["rejection_frac"].to_numpy(dtype=np.float64)
        gp = cv_group_labels(df_h, "inchikey")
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

    # Save ABI-safe versioned checkpoint with full architecture metadata (P-176)
    torch.save(
        {
            "format_version": 2,
            "architecture": "zone_specialized",
            "closures_kwargs": {
                "hidden_dim": 16,
                "dropout": 0.15,
                "abraham_dropout_p": 0.50,
                "enable_dual_pathway_nf": True,
            },
            "router_kwargs": {"temperature": 0.5, "learnable_sharpness": False},
            "model_state_dict": eng_v22.state_dict(),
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
    # 2. Nature Internal CV (uniform protocol-agnostic staged=True; OOF cal fit)
    # ==========================================================================
    print("\n================ M6b PART 2: Nature Internal CV (+ZPS / +ZPC Fold-Safe OOF) ================", flush=True)
    y_all = 100.0 * df_nat["rejection_frac"].to_numpy(dtype=np.float64)
    grp_all = cv_group_labels(df_nat, "inchikey")
    cv_res: dict[str, Any] = {}

    proto_group_col = {
        "molecule": "inchikey",
        "membrane_lomo": "membrane_name",
        "reference": "reference",
    }

    for proto in ("molecule", "membrane_lomo", "reference"):
        splits = make_cv_splits(df_nat, proto)
        ep_scale = 0.65 if proto == "membrane_lomo" else 0.85
        # Uniform protocol-agnostic training mode (no post-hoc protocol cherry-picking, P-177!)
        use_staged = True

        oof_t, oof_g, oof_z = [], [], []
        oof_raw, oof_zps, oof_zpc = [], [], []

        for fi, (tr_idx, te_idx, _) in enumerate(splits):
            df_tr = df_nat.iloc[tr_idx].reset_index(drop=True)
            df_te = df_nat.iloc[te_idx].reset_index(drop=True)

            # Group-disjoint inner split so ZPS/ZPC fit strictly on OOF predictions of eng (P-149)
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
            c_zps = fit_zone_calibrator(eng, b_cal, mode="scalar_zps", mse_weight=0.65, l1_weight=0.35, reg_weight=2.0e-3)
            c_zpc = fit_zone_calibrator(eng, b_cal, mode="conditioned_zpc", mse_weight=0.65, l1_weight=0.35, reg_weight=3.0e-3)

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
        "interior_monotone_above_iep": {
            "raw": bool(np.all(np.diff(ph_raw[2:]) >= -0.5)),
            "zps": bool(np.all(np.diff(ph_zps[2:]) >= -0.5)),
            "zpc": bool(np.all(np.diff(ph_zpc[2:]) >= -0.5)),
        },
        "interior_monotone_ionic_strength": {
            "raw": bool(np.all(np.diff(is_raw) <= 0.5)),
            "zps": bool(np.all(np.diff(is_zps) <= 0.5)),
            "zpc": bool(np.all(np.diff(is_zpc) <= 0.5)),
        },
    }
    report["elapsed_sec"] = round(time.time() - t0, 1)

    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nDONE in {report['elapsed_sec']}s! Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
