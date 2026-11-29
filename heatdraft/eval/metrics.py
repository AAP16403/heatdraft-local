"""Honest, leakage-free evaluation harness (HeatDraft v2).

Ground rules enforced on every run:
  1. Always report overall metrics + 4 rejection bands (0-20, 20-50, 50-80, 80-100%).
  2. Always compare against Constant Mean and Constant Median baselines computed strictly
     on training folds.
  3. Three internal CV protocols:
       - CV-A: 5-fold GroupKFold by molecule (InChIKey)
       - CV-B: Leave-One-Membrane-Out (top membranes, >= 20 rows)
       - CV-C: 5-fold GroupKFold by literature Reference (paper-disjoint)
  4. Molecule-cluster bootstrap 95% CI on MAE.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

REJECTION_BANDS: tuple[tuple[str, float, float], ...] = (
    ("0-20%", 0.0, 20.0),
    ("20-50%", 20.0, 50.0),
    ("50-80%", 50.0, 80.0),
    ("80-100%", 80.0, 100.0001),
)


def compute_metrics(
    y_true_pct: np.ndarray,
    y_pred_pct: np.ndarray,
    *,
    groups: np.ndarray | None = None,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute MAE, RMSE, bias, R^2, within-10/20pp, band breakdown, and cluster bootstrap 95% CI."""
    yt = np.asarray(y_true_pct, dtype=np.float64)
    yp = np.asarray(y_pred_pct, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    err = yp - yt
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    bands: dict[str, dict[str, float | int]] = {}
    for label, lo, hi in REJECTION_BANDS:
        m = (yt >= lo) & (yt < hi)
        n = int(m.sum())
        if n > 0:
            bands[label] = {
                "n": n,
                "mae": round(float(np.mean(abs_err[m])), 2),
                "bias": round(float(np.mean(err[m])), 2),
            }
        else:
            bands[label] = {"n": 0, "mae": float("nan"), "bias": float("nan")}

    # Cluster bootstrap 95% CI for MAE (by molecule InChIKey when provided)
    ci_lo, ci_hi = float("nan"), float("nan")
    if len(yt) >= 10:
        rng = np.random.default_rng(seed)
        if groups is not None:
            g = np.asarray(groups)[mask]
            uniq = np.unique(g)
            idx_by_g = [np.flatnonzero(g == u) for u in uniq]
            boot = np.empty(n_bootstrap, dtype=np.float64)
            for b in range(n_bootstrap):
                chosen = rng.integers(0, len(uniq), size=len(uniq))
                sel = np.concatenate([idx_by_g[c] for c in chosen])
                boot[b] = float(np.mean(abs_err[sel]))
        else:
            boot = np.empty(n_bootstrap, dtype=np.float64)
            for b in range(n_bootstrap):
                sel = rng.integers(0, len(yt), size=len(yt))
                boot[b] = float(np.mean(abs_err[sel]))
        ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

    return {
        "n": int(len(yt)),
        "mae": round(mae, 2),
        "mae_ci95": [round(ci_lo, 2), round(ci_hi, 2)],
        "rmse": round(rmse, 2),
        "bias": round(bias, 2),
        "r2": round(r2, 4),
        "within_10pp": round(float(np.mean(abs_err <= 10.0) * 100.0), 2),
        "within_20pp": round(float(np.mean(abs_err <= 20.0) * 100.0), 2),
        "bands": bands,
    }


def make_cv_splits(df: pd.DataFrame, protocol: str, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Generate leakage-free train/val index splits for CV-A (molecule), CV-B (membrane), CV-C (reference)."""
    n = len(df)
    idx = np.arange(n)

    if protocol == "molecule":
        gkf = GroupKFold(n_splits=n_splits)
        groups = df["inchikey"].to_numpy()
        return [(tr, va, f"mol_fold_{k}") for k, (tr, va) in enumerate(gkf.split(idx, groups=groups))]

    if protocol == "reference":
        gkf = GroupKFold(n_splits=n_splits)
        groups = df["reference"].to_numpy()
        return [(tr, va, f"ref_fold_{k}") for k, (tr, va) in enumerate(gkf.split(idx, groups=groups))]

    if protocol == "membrane_lomo":
        # Leave-one-membrane-out over all membranes with >= 20 rows (covers >80% of Nature data)
        counts = df["membrane_name"].value_counts()
        top_mems = counts[counts >= 20].index.tolist()
        splits = []
        mem_arr = df["membrane_name"].to_numpy()
        for m in top_mems:
            va = np.flatnonzero(mem_arr == m)
            tr = np.flatnonzero(mem_arr != m)
            splits.append((tr, va, f"lomo_{m}"))
        return splits

    raise ValueError(f"Unknown CV protocol: {protocol!r}")


def constant_baseline_oof(
    df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray, str]],
    stat: str = "median",
) -> tuple[np.ndarray, np.ndarray]:
    """Fold-safe constant mean/median baseline out-of-fold predictions (in %)."""
    y_pct = (df["rejection_frac"].to_numpy(dtype=np.float64)) * 100.0
    oof_true, oof_pred, oof_grp = [], [], []
    groups = df["inchikey"].to_numpy()
    for tr, va, _ in splits:
        val = float(np.median(y_pct[tr])) if stat == "median" else float(np.mean(y_pct[tr]))
        oof_true.append(y_pct[va])
        oof_pred.append(np.full(len(va), val, dtype=np.float64))
        oof_grp.append(groups[va])
    return np.concatenate(oof_true), np.concatenate(oof_pred), np.concatenate(oof_grp)
