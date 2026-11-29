"""Milestone 3: Fold-safe end-to-end training of BoundedMLClosures through the sequential physics engine.

Every gradient flows strictly through Stages 1 -> 8 of SequentialMembraneEngine
(NO_ADDITIVE_RESIDUAL = True). Evaluated across:
  - CV-A: 5-fold Molecule-Disjoint (InChIKey)
  - CV-B: Leave-One-Membrane-Out (membranes >= 20 rows)
  - CV-C: 5-fold Reference-Disjoint (paper-disjoint)
and directly compared against BOTH Pure Sequential Physics (M2) and Constant Baselines.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit

from heatdraft.closures.ml_closures import BoundedMLClosures
from heatdraft.data.loaders import load_nature_dataset
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
from heatdraft.eval.metrics import (
    compute_metrics,
    constant_baseline_oof,
    make_cv_splits,
)
from heatdraft.routing.router import RegimeRouter


def train_ml_closures_fold(
    tr_batch: dict[str, torch.Tensor],
    tr_groups: np.ndarray,
    *,
    epochs: int = 90,
    lr: float = 1.2e-2,
    weight_decay: float = 5e-3,
    prior_reg_weight: float = 1e-4,
    hidden_dim: int = 16,
    dropout: float = 0.15,
    seed: int = 42,
) -> SequentialMembraneEngine:
    """Train BoundedMLClosures strictly inside one training fold with internal group early stopping."""
    torch.manual_seed(seed)
    dev = tr_batch["ph"].device

    # Internal group split (82/18 by molecule) for honest early stopping inside the training fold
    n_tr = len(tr_groups)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=seed)
    sub_tr, sub_va = next(gss.split(np.arange(n_tr), groups=tr_groups))
    b_sub_tr = {k: v[sub_tr] for k, v in tr_batch.items()}
    b_sub_va = {k: v[sub_va] for k, v in tr_batch.items()}

    closures = BoundedMLClosures(hidden_dim=hidden_dim, dropout=dropout)
    router = RegimeRouter(temperature=0.5, learnable_sharpness=True)
    engine = SequentialMembraneEngine(closures=closures, router=router).to(dev)

    opt = torch.optim.AdamW(engine.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    y_sub_tr = b_sub_tr["rejection_frac"]
    y_sub_va = b_sub_va["rejection_frac"]

    best_val_mae = float("inf")
    best_state = copy.deepcopy(engine.state_dict())

    for ep in range(epochs):
        engine.train()
        opt.zero_grad()
        out = engine(b_sub_tr)
        # Clean unweighted Smooth-L1 loss + gentle prior anchor toward literature physics
        loss_data = torch.nn.functional.smooth_l1_loss(out.rejection_frac, y_sub_tr, beta=0.025)
        loss_reg = prior_reg_weight * closures.prior_regularization()
        loss = loss_data + loss_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(engine.parameters(), max_norm=2.0)
        opt.step()
        sched.step()

        if (ep + 1) % 4 == 0:
            engine.eval()
            with torch.no_grad():
                va_out = engine(b_sub_va)
                val_mae = float(torch.mean(torch.abs(va_out.rejection_frac - y_sub_va)).item())
            if val_mae < best_val_mae:
                best_val_mae = val_mae
                best_state = copy.deepcopy(engine.state_dict())

    engine.load_state_dict(best_state)
    engine.eval()
    return engine


def run_m3_benchmark(device: str | None = None, seed: int = 42) -> dict:
    dev = torch.device(device or "cpu")
    df = load_nature_dataset(validate=True)
    full_batch = dataframe_to_batch(df, device=dev)
    y_all_pct = (df["rejection_frac"].to_numpy(dtype=np.float64)) * 100.0
    groups_all = df["inchikey"].to_numpy()

    # Load M2 metrics if present for side-by-side comparison
    m2_path = Path(__file__).resolve().parents[2] / "runs" / "m2_pure_physics" / "metrics.json"
    m2_ref = json.loads(m2_path.read_text(encoding="utf-8")) if m2_path.exists() else None

    report: dict = {
        "device": str(dev),
        "n_rows": len(df),
        "cv_protocols": {},
    }

    for proto in ("molecule", "membrane_lomo", "reference"):
        splits = make_cv_splits(df, proto)
        print(f"Running M3 protocol '{proto}' ({len(splits)} folds)...", flush=True)
        yt_c, yp_med, grp_c = constant_baseline_oof(df, splits, stat="median")

        oof_true, oof_pred, oof_grp = [], [], []
        delta_accum: dict[str, list[np.ndarray]] = {}

        for fold_i, (tr, va, _name) in enumerate(splits):
            tr_batch = {k: v[tr] for k, v in full_batch.items()}
            va_batch = {k: v[va] for k, v in full_batch.items()}

            engine = train_ml_closures_fold(tr_batch, groups_all[tr], seed=seed + fold_i)
            with torch.no_grad():
                out = engine(va_batch)
            oof_true.append(y_all_pct[va])
            oof_pred.append(out.rejection_pct.detach().cpu().numpy())
            oof_grp.append(groups_all[va])
            for dk, dv in out.closures.ml_deltas.items():
                delta_accum.setdefault(dk, []).append(np.abs(dv.detach().cpu().numpy()))

        yt_all = np.concatenate(oof_true)
        yp_all = np.concatenate(oof_pred)
        grp_oof = np.concatenate(oof_grp)

        mean_abs_deltas = {
            dk: round(float(np.mean(np.concatenate(vals))), 4)
            for dk, vals in delta_accum.items()
        }

        proto_entry = {
            "n_folds": len(splits),
            "constant_median": compute_metrics(yt_c, yp_med, groups=grp_c),
            "ml_empirical_closures": compute_metrics(yt_all, yp_all, groups=grp_oof),
            "mean_abs_ml_deltas": mean_abs_deltas,
        }
        if m2_ref and proto in m2_ref["cv_protocols"]:
            proto_entry["m2_calibrated_pure_physics"] = m2_ref["cv_protocols"][proto]["calibrated_global_physics"]
        report["cv_protocols"][proto] = proto_entry

    return report


def _print_summary(report: dict) -> None:
    print(f"\n=== HeatDraft v2 — Milestone 3 ML-Tuned Empirical Closures ({report['device']}) ===")
    for proto, res in report["cv_protocols"].items():
        print(f"\n--- Protocol: {proto} ({res['n_folds']} folds) ---")
        print(
            f"{'Model':28s} | {'MAE':>6s} | {'95% CI':>13s} | {'Bias':>6s} | {'R2':>7s} | "
            f"{'0-20 bias':>9s} | {'20-50 MAE':>9s} | {'80-100 MAE':>10s}"
        )
        print("-" * 108)
        for name in ("constant_median", "m2_calibrated_pure_physics", "ml_empirical_closures"):
            if name not in res:
                continue
            m = res[name]
            b0 = m["bands"]["0-20%"]["bias"]
            m20 = m["bands"]["20-50%"]["mae"]
            m80 = m["bands"]["80-100%"]["mae"]
            ci = f"[{m['mae_ci95'][0]:.1f}, {m['mae_ci95'][1]:.1f}]"
            print(
                f"{name:28s} | {m['mae']:6.2f} | {ci:>13s} | {m['bias']:+6.2f} | "
                f"{m['r2']:7.3f} | {b0:+9.2f} | {m20:9.2f} | {m80:10.2f}"
            )
        print("Mean |ML closure delta|:", res["mean_abs_ml_deltas"])


if __name__ == "__main__":
    t0 = time.time()
    rep = run_m3_benchmark()
    _print_summary(rep)
    out_dir = Path(__file__).resolve().parents[2] / "runs" / "m3_ml_closures"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_dir / 'metrics.json'} in {time.time() - t0:.1f}s")
