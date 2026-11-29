"""Milestone 2: Honest Pure-Physics Baseline Runner (ZERO ML).

Evaluates:
  1. Constant Median & Constant Mean baselines (fold-safe)
  2. Untuned Textbook Pure Sequential Physics (0 fitted parameters)
  3. Fold-Safe Global-Scalar Calibrated Pure Sequential Physics (7 physical scalars only, 0 ML)

Across all three internal CV protocols:
  - CV-A: 5-fold Molecule-Disjoint (InChIKey)
  - CV-B: Leave-One-Membrane-Out (all membranes >= 20 rows)
  - CV-C: 5-fold Reference-Disjoint (paper-disjoint)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.data.loaders import load_nature_dataset
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
from heatdraft.eval.metrics import (
    compute_metrics,
    constant_baseline_oof,
    make_cv_splits,
)
from heatdraft.routing.router import ACTIVE_ROUTES


def _calibrate_global_scalars(
    train_batch: dict[str, torch.Tensor],
    epochs: int = 60,
    lr: float = 0.06,
) -> SequentialMembraneEngine:
    closures = LiteratureClosures(trainable_global_scalars=True)
    engine = SequentialMembraneEngine(closures=closures).to(train_batch["ph"].device)
    opt = torch.optim.Adam(closures.parameters(), lr=lr)
    y_true = train_batch["rejection_frac"]

    for _ in range(epochs):
        opt.zero_grad()
        out = engine(train_batch)
        # Smooth L1 (Huber) loss on rejection fraction + tiny L2 prior anchor around 0
        loss_data = torch.nn.functional.smooth_l1_loss(out.rejection_frac, y_true, beta=0.05)
        reg = 1e-3 * sum((p ** 2).sum() for p in closures.parameters())
        loss = loss_data + reg
        loss.backward()
        opt.step()
    engine.eval()
    return engine


def run_m2_baseline(device: str | None = None) -> dict:
    dev = torch.device(device or "cpu")
    df = load_nature_dataset(validate=True)
    full_batch = dataframe_to_batch(df, device=dev)
    y_all_pct = (df["rejection_frac"].to_numpy(dtype=np.float64)) * 100.0
    groups_all = df["inchikey"].to_numpy()

    # 1. Untuned textbook pure physics (0 fitted parameters)
    untuned_engine = SequentialMembraneEngine(closures=LiteratureClosures(trainable_global_scalars=False)).to(dev)
    untuned_engine.eval()
    with torch.no_grad():
        untuned_out = untuned_engine(full_batch)
    untuned_pred_pct = untuned_out.rejection_pct.detach().cpu().numpy()
    untuned_metrics = compute_metrics(y_all_pct, untuned_pred_pct, groups=groups_all)

    # Route distribution diagnostic on Nature dataset
    dom_idx = untuned_out.dominant_route_idx.detach().cpu().numpy()
    route_counts = {ACTIVE_ROUTES[i]: int((dom_idx == i).sum()) for i in range(len(ACTIVE_ROUTES))}
    mean_route_w = {
        ACTIVE_ROUTES[i]: round(float(untuned_out.route_weights[:, i].mean().item()), 3)
        for i in range(len(ACTIVE_ROUTES))
    }

    report: dict = {
        "device": str(dev),
        "n_rows": len(df),
        "n_molecules": int(df["inchikey"].nunique()),
        "n_membranes": int(df["membrane_name"].nunique()),
        "n_references": int(df["reference"].nunique()),
        "route_dominant_counts": route_counts,
        "route_mean_weights": mean_route_w,
        "untuned_textbook_physics": untuned_metrics,
        "cv_protocols": {},
    }

    for proto in ("molecule", "membrane_lomo", "reference"):
        splits = make_cv_splits(df, proto)
        print(f"Running M2 protocol '{proto}' ({len(splits)} folds)...", flush=True)
        yt_c, yp_med, grp_c = constant_baseline_oof(df, splits, stat="median")
        _, yp_mean, _ = constant_baseline_oof(df, splits, stat="mean")

        oof_true, oof_untuned, oof_cal, oof_grp = [], [], [], []
        for tr, va, _name in splits:
            tr_batch = {k: v[tr] for k, v in full_batch.items()}
            va_batch = {k: v[va] for k, v in full_batch.items()}

            cal_engine = _calibrate_global_scalars(tr_batch)
            with torch.no_grad():
                pred_cal = cal_engine(va_batch).rejection_pct.detach().cpu().numpy()

            oof_true.append(y_all_pct[va])
            oof_untuned.append(untuned_pred_pct[va])
            oof_cal.append(pred_cal)
            oof_grp.append(groups_all[va])

        yt_all = np.concatenate(oof_true)
        grp_oof = np.concatenate(oof_grp)
        report["cv_protocols"][proto] = {
            "n_folds": len(splits),
            "constant_median": compute_metrics(yt_c, yp_med, groups=grp_c),
            "constant_mean": compute_metrics(yt_c, yp_mean, groups=grp_c),
            "untuned_physics": compute_metrics(yt_all, np.concatenate(oof_untuned), groups=grp_oof),
            "calibrated_global_physics": compute_metrics(yt_all, np.concatenate(oof_cal), groups=grp_oof),
        }

    return report


def _print_summary(report: dict) -> None:
    print(f"\n=== HeatDraft v2 — Milestone 2 Pure Sequential Physics Baseline ({report['device']}) ===")
    print(
        f"Data: {report['n_rows']} rows | {report['n_molecules']} molecules | "
        f"{report['n_membranes']} membranes | {report['n_references']} references"
    )
    print("Dominant route counts:", report["route_dominant_counts"])
    print("Mean route weights:   ", report["route_mean_weights"])

    for proto, res in report["cv_protocols"].items():
        print(f"\n--- Protocol: {proto} ({res['n_folds']} folds) ---")
        print(f"{'Model':28s} | {'MAE':>6s} | {'95% CI':>13s} | {'Bias':>6s} | {'R2':>7s} | {'0-20 bias':>9s} | {'80-100 MAE':>10s}")
        print("-" * 96)
        for name in ("constant_median", "constant_mean", "untuned_physics", "calibrated_global_physics"):
            m = res[name]
            b0 = m["bands"]["0-20%"]["bias"]
            m80 = m["bands"]["80-100%"]["mae"]
            ci = f"[{m['mae_ci95'][0]:.1f}, {m['mae_ci95'][1]:.1f}]"
            print(
                f"{name:28s} | {m['mae']:6.2f} | {ci:>13s} | {m['bias']:+6.2f} | "
                f"{m['r2']:7.3f} | {b0:+9.2f} | {m80:10.2f}"
            )


if __name__ == "__main__":
    t0 = time.time()
    rep = run_m2_baseline()
    _print_summary(rep)
    out_dir = Path(__file__).resolve().parents[2] / "runs" / "m2_pure_physics"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_dir / 'metrics.json'} in {time.time() - t0:.1f}s")
