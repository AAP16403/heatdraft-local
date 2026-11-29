"""Milestone 4: Final model training, per-route conformal calibration, one-shot frozen PFAS eval,
and full step-by-step physics trace inspector.

IMPORTANT: Only run this AFTER Milestone 3 passes internal CV exit gates!
The frozen external Tomsovic PFAS corpus (2,210 uncensored rows) is evaluated strictly
zero-shot (trained on Nature paper.xlsx ONLY, zero PFAS rows seen during training).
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
from heatdraft.data.loaders import load_nature_dataset, load_pfas_external_dataset
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
from heatdraft.eval.conformal import RouteConformalCalibrator
from heatdraft.eval.metrics import compute_metrics
from heatdraft.routing.router import ACTIVE_ROUTES
from heatdraft.training.run_m3_ml_closures import train_ml_closures_fold


def explain_single_row(engine: SequentialMembraneEngine, row_df: pd.DataFrame) -> dict[str, Any]:
    """Produce a complete, auditable Stage 1->8 physical equation trace for one row."""
    if len(row_df) != 1:
        raise ValueError(f"Expected 1 row, got {len(row_df)}")
    dev = next(engine.parameters()).device
    batch = dataframe_to_batch(row_df, device=dev)
    engine.eval()
    with torch.no_grad():
        out = engine(batch)

    w = out.route_weights[0].detach().cpu().numpy()
    dom = ACTIVE_ROUTES[int(out.dominant_route_idx[0].item())]
    led = {k: float(v[0].item()) for k, v in out.ledger.items()}
    deltas = {k: round(float(v[0].item()), 4) for k, v in out.closures.ml_deltas.items()}

    return {
        "compound": str(row_df["compound_name"].iloc[0]),
        "membrane": str(row_df["membrane_name"].iloc[0]),
        "membrane_class": str(row_df["membrane_class"].iloc[0]),
        "abstain": bool(out.abstain[0].item()),
        "predicted_rejection_pct": None if bool(out.abstain[0].item()) else round(float(out.rejection_pct[0].item()), 2),
        "dominant_route": "R0" if bool(out.abstain[0].item()) else dom,
        "route_weights": {ACTIVE_ROUTES[i]: round(float(w[i]), 3) for i in range(len(ACTIVE_ROUTES))},
        "stage1_fluid_solute": {
            "T_K": float(row_df["temperature_k"].iloc[0]),
            "mu_Pa_s": led["mu_T"],
            "D_T_m2_s": led["D_T"],
            "r_s_nm": round(led["r_s"] * 1e9, 4),
            "r_eff_nm": round(led["r_eff"] * 1e9, 4),
            "A_T_LMH_bar": round(led["A_T"] / 2.77778e-12, 3),
        },
        "stage2_speciation": {
            "pH": float(row_df["ph"].iloc[0]),
            "z_bar": round(led["z_bar"], 3),
            "z_rms": round(led["z_rms"], 3),
            "f_zw": round(led["f_zw"], 3),
            "logD_pH": round(led["log_d_ph"], 3),
            "lambda_D_nm": round(led["lambda_D"] * 1e9, 3),
        },
        "stage3_membrane_state": {
            "r_p_compacted_nm": round(led["r_p"] * 1e9, 4),
            "lambda_rs_over_rp": round(led["lambda"], 3),
            "xi_debye_over_rp": round(led["xi"], 3),
            "X_d_mol_m3": round(led["X_d"], 2),
            "eps_p": round(led["eps_p"], 2),
        },
        "stage4_hydrodynamics": {
            "J_w_LMH": round(led["J_w"] * 3.6e6, 2),
            "k_mt_m_s": led["k_mt"],
            "CP_modulus": round(led["cp_mod"], 3),
        },
        "stage6_to_8_transport": {
            "Phi_D": round(led["Phi_D"], 4),
            "Phi_B": round(led["Phi_B"], 4),
            "Phi_im": round(led["Phi_im"], 4),
            "R_int_pct": round(100.0 * led["R_int"], 2),
            "R_obs_ss_pct": round(100.0 * led["R_obs_ss"], 2),
            "R_final_pct": round(100.0 * led["R_final"], 2),
        },
        "empirical_closure_ml_deltas": deltas,
    }


def run_m4_final(device: str | None = None, seed: int = 42) -> dict[str, Any]:
    dev = torch.device(device or "cpu")
    df_nat = load_nature_dataset(validate=True)
    df_pfas = load_pfas_external_dataset(uncensored_only=True, verify_sha256=True, validate=True)

    # Split Nature into 85% train + 15% molecule-disjoint conformal calibration set
    groups_nat = df_nat["inchikey"].to_numpy()
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    tr_idx, cal_idx = next(gss.split(np.arange(len(df_nat)), groups=groups_nat))

    nat_batch = dataframe_to_batch(df_nat, device=dev)
    tr_batch = {k: v[tr_idx] for k, v in nat_batch.items()}
    cal_batch = {k: v[cal_idx] for k, v in nat_batch.items()}

    # Train final ML-closure model strictly on Nature train split
    engine_ml = train_ml_closures_fold(tr_batch, groups_nat[tr_idx], seed=seed)

    # Fit per-route conformal intervals on molecule-disjoint calibration split
    with torch.no_grad():
        cal_out = engine_ml(cal_batch)
    cal_true_pct = (df_nat["rejection_frac"].to_numpy()[cal_idx]) * 100.0
    cal_pred_pct = cal_out.rejection_pct.detach().cpu().numpy()
    cal_dom = cal_out.dominant_route_idx.detach().cpu().numpy()
    conformal = RouteConformalCalibrator(alpha=0.20).fit(
        cal_true_pct,
        cal_pred_pct,
        cal_dom,
        membrane_classes=df_nat["membrane_class"].to_numpy()[cal_idx],
    )

    # Pure physics baseline (zero ML) on PFAS
    engine_pure = SequentialMembraneEngine(closures=LiteratureClosures(trainable_global_scalars=False)).to(dev)
    engine_pure.eval()

    # ONE-SHOT evaluation on Frozen External Tomsovic PFAS Corpus
    pfas_batch = dataframe_to_batch(df_pfas, device=dev)
    y_pfas_pct = df_pfas["rejection_frac"].to_numpy(dtype=np.float64) * 100.0
    grp_pfas = df_pfas["inchikey"].to_numpy()

    with torch.no_grad():
        out_pure = engine_pure(pfas_batch)
        out_ml = engine_ml(pfas_batch)

    abstain_mask = out_ml.abstain.detach().cpu().numpy()
    valid_mask = ~abstain_mask
    pred_pure = out_pure.rejection_pct.detach().cpu().numpy()
    pred_ml = out_ml.rejection_pct.detach().cpu().numpy()
    dom_pfas = out_ml.dominant_route_idx.detach().cpu().numpy()

    # Honest constant baselines on PFAS (both PFAS-corpus median/mean AND Nature-train median)
    nat_train_med = float(np.median(df_nat["rejection_frac"].to_numpy()[tr_idx]) * 100.0)
    pfas_med = float(np.median(y_pfas_pct[valid_mask]))
    pfas_mean = float(np.mean(y_pfas_pct[valid_mask]))

    conf_summary = conformal.evaluate(y_pfas_pct[valid_mask], pred_ml[valid_mask], dom_pfas[valid_mask])
    sample_trace = explain_single_row(engine_ml, df_pfas.iloc[[0]])

    out_dir = Path(__file__).resolve().parents[2] / "runs" / "m4_final"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(engine_ml.state_dict(), out_dir / "model.pt")

    report = {
        "n_pfas_total_uncensored": int(len(df_pfas)),
        "n_abstained_r0": int(abstain_mask.sum()),
        "n_scored": int(valid_mask.sum()),
        "baselines_on_pfas": {
            "nature_train_median": compute_metrics(
                y_pfas_pct[valid_mask], np.full(valid_mask.sum(), nat_train_med), groups=grp_pfas[valid_mask]
            ),
            "oracle_pfas_corpus_median": compute_metrics(
                y_pfas_pct[valid_mask], np.full(valid_mask.sum(), pfas_med), groups=grp_pfas[valid_mask]
            ),
            "oracle_pfas_corpus_mean": compute_metrics(
                y_pfas_pct[valid_mask], np.full(valid_mask.sum(), pfas_mean), groups=grp_pfas[valid_mask]
            ),
        },
        "pure_textbook_physics_on_pfas": compute_metrics(
            y_pfas_pct[valid_mask], pred_pure[valid_mask], groups=grp_pfas[valid_mask]
        ),
        "ml_empirical_closures_on_pfas": compute_metrics(
            y_pfas_pct[valid_mask], pred_ml[valid_mask], groups=grp_pfas[valid_mask]
        ),
        "conformal_80pct_on_pfas": {
            "nominal_coverage": conf_summary.nominal_coverage,
            "empirical_coverage": conf_summary.empirical_coverage,
            "mean_half_width_pp": conf_summary.mean_half_width_pp,
            "per_route_half_width_pp": conf_summary.per_route_half_width_pp,
            "per_route_coverage": conf_summary.per_route_coverage,
        },
        "sample_equation_trace": sample_trace,
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    t0 = time.time()
    rep = run_m4_final()
    print(f"\n=== HeatDraft v2 — Milestone 4 One-Shot Frozen PFAS External Evaluation ({time.time() - t0:.1f}s) ===")
    print(f"Scored {rep['n_scored']} / {rep['n_pfas_total_uncensored']} rows (R0 abstained: {rep['n_abstained_r0']})")
    for label, m in (
        ("Nature-train median", rep["baselines_on_pfas"]["nature_train_median"]),
        ("Oracle PFAS median", rep["baselines_on_pfas"]["oracle_pfas_corpus_median"]),
        ("Pure textbook physics", rep["pure_textbook_physics_on_pfas"]),
        ("ML empirical closures", rep["ml_empirical_closures_on_pfas"]),
    ):
        print(
            f"{label:24s} | MAE={m['mae']:6.2f} CI={m['mae_ci95']} | Bias={m['bias']:+6.2f} | "
            f"R2={m['r2']:+7.3f} | <=20pp={m['within_20pp']:5.1f}%"
        )
    print("Conformal 80% summary:", rep["conformal_80pct_on_pfas"])
