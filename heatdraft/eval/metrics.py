"""Honest, leakage-free evaluation harness (HeatDraft v2).

Ground rules enforced on every run:
  1. Always report overall metrics + rejection bands (incl. negative rejections in lowest band).
  2. Always compare against Constant Mean and Constant Median baselines computed strictly
     on training folds.
  3. Three internal CV protocols:
       - CV-A: 5-fold GroupKFold by 14-char molecule connectivity (InChIKey[:14])
       - CV-B: Leave-One-Membrane-Out (top membranes, >= min_membrane_rows)
       - CV-C: 5-fold GroupKFold by literature Reference (paper-disjoint)
  4. Molecule-cluster bootstrap 95% CI on MAE (valid RFC-8259 JSON: None instead of NaN).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

REJECTION_BANDS: tuple[tuple[str, float, float], ...] = (
    ("0-20%", -100.0001, 20.0),   # Includes negative rejections (< 0%) so zero rows are dropped (fixes P-238)
    ("20-50%", 20.0, 50.0),
    ("50-80%", 50.0, 80.0),
    ("80-100%", 80.0, 100.0001),
)

CV_GROUP_COLUMNS = {"molecule": "inchikey", "membrane_lomo": "membrane_name", "reference": "reference"}


def compute_metrics(
    y_true_pct: np.ndarray,
    y_pred_pct: np.ndarray,
    *,
    groups: np.ndarray | None = None,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute MAE, RMSE, bias, R^2, within-10/20pp, band breakdown, and cluster bootstrap 95% CI (P-237..P-244)."""
    yt_raw = np.asarray(y_true_pct, dtype=np.float64)
    yp_raw = np.asarray(y_pred_pct, dtype=np.float64)
    if yt_raw.ndim > 1 or yp_raw.ndim > 1:
        if yt_raw.shape != yp_raw.shape:
            raise ValueError(f"Shape mismatch in compute_metrics: {yt_raw.shape} vs {yp_raw.shape}")
    yt_1d = yt_raw.ravel()
    yp_1d = yp_raw.ravel()
    if len(yt_1d) != len(yp_1d):
        raise ValueError(f"Length mismatch in compute_metrics: {len(yt_1d)} vs {len(yp_1d)}")
    if groups is not None and len(np.asarray(groups).ravel()) != len(yt_1d):
        raise ValueError(f"Groups length {len(np.asarray(groups).ravel())} != y length {len(yt_1d)}")

    mask = np.isfinite(yt_1d) & np.isfinite(yp_1d)
    yt, yp = yt_1d[mask], yp_1d[mask]
    n_valid = int(len(yt))

    if n_valid == 0:
        return {
            "n": 0,
            "mae": None,
            "mae_ci95": [None, None],
            "rmse": None,
            "bias": None,
            "r2": None,
            "within_10pp": None,
            "within_20pp": None,
            "bands": {label: {"n": 0, "mae": None, "bias": None} for label, _, _ in REJECTION_BANDS},
        }

    err = yp - yt
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    # Guard against near-zero floating-point variance on constant arrays (fixes P-239 -1e27 R^2 blow-up!)
    r2: float | None = round(float(1.0 - ss_res / ss_tot), 4) if ss_tot > 1.0e-12 else None

    bands: dict[str, dict[str, float | int | None]] = {}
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
            bands[label] = {"n": 0, "mae": None, "bias": None}

    # Cluster bootstrap 95% CI for MAE (requires >= 2 clusters & n_bootstrap >= 1; fixes P-244)
    ci_lo: float | None = None
    ci_hi: float | None = None
    if n_valid >= 10 and int(n_bootstrap) >= 1:
        rng = np.random.default_rng(seed)
        if groups is not None:
            g_raw = np.asarray(groups, dtype=object).ravel()[mask]
            # Convert None/NaN safely to string labels so np.unique never crashes on mixed types!
            g_str = np.array(["__MISSING__" if (x is None or (isinstance(x, float) and np.isnan(x))) else str(x) for x in g_raw])
            uniq = np.unique(g_str)
            if len(uniq) >= 2:
                idx_by_g = [np.flatnonzero(g_str == u) for u in uniq]
                boot = np.empty(int(n_bootstrap), dtype=np.float64)
                for b in range(int(n_bootstrap)):
                    chosen = rng.integers(0, len(uniq), size=len(uniq))
                    sel = np.concatenate([idx_by_g[c] for c in chosen])
                    boot[b] = float(np.mean(abs_err[sel]))
                ci_lo = round(float(np.percentile(boot, 2.5)), 2)
                ci_hi = round(float(np.percentile(boot, 97.5)), 2)
        else:
            boot = np.empty(int(n_bootstrap), dtype=np.float64)
            for b in range(int(n_bootstrap)):
                sel = rng.integers(0, n_valid, size=n_valid)
                boot[b] = float(np.mean(abs_err[sel]))
            ci_lo = round(float(np.percentile(boot, 2.5)), 2)
            ci_hi = round(float(np.percentile(boot, 97.5)), 2)

    return {
        "n": n_valid,
        "mae": round(mae, 2),
        "mae_ci95": [ci_lo, ci_hi],
        "rmse": round(rmse, 2),
        "bias": round(bias, 2),
        "r2": r2,
        "within_10pp": round(float(np.mean(abs_err <= 10.0) * 100.0), 2),
        "within_20pp": round(float(np.mean(abs_err <= 20.0) * 100.0), 2),
        "bands": bands,
    }


def cv_group_labels(df: pd.DataFrame, group_col: str) -> np.ndarray:
    """Return the split labels, grouping molecules by InChIKey connectivity."""
    if group_col not in df:
        raise ValueError(f"Missing CV group column {group_col!r}")
    values = df[group_col]
    labels = values.astype(str).str.strip()
    if (values.isna() | labels.eq("")).any():
        raise ValueError(f"CV group column {group_col!r} contains missing labels")
    if group_col == "inchikey":
        labels = labels.where(labels.str.startswith("ION_"), labels.str[:14])
    return labels.to_numpy()


def make_cv_splits(
    df: pd.DataFrame,
    protocol: str,
    n_splits: int = 5,
    *,
    min_membrane_rows: int = 20,
) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Generate leakage-free train/val index splits for CV-A (molecule IK14), CV-B (LOMO), CV-C (reference) (P-245)."""
    if protocol not in CV_GROUP_COLUMNS:
        raise ValueError(f"Unknown CV protocol: {protocol!r}")
    groups = cv_group_labels(df, CV_GROUP_COLUMNS[protocol])

    if protocol == "membrane_lomo":
        counts = pd.Series(groups).value_counts()
        top_mems = counts[counts >= int(min_membrane_rows)].index
        splits: list[tuple[np.ndarray, np.ndarray, str]] = []
        for m in top_mems:
            va = np.flatnonzero(groups == m)
            tr = np.flatnonzero(groups != m)
            if len(tr) > 0 and len(va) > 0:
                splits.append((tr, va, f"lomo_{m}"))
        return splits

    n_uniq = len(np.unique(groups))
    if n_uniq < n_splits:
        raise ValueError(f"Only {n_uniq} unique {protocol} groups available for n_splits={n_splits}.")
    prefix = "mol" if protocol == "molecule" else "ref"
    gkf = GroupKFold(n_splits=n_splits)
    return [
        (tr, va, f"{prefix}_fold_{k}")
        for k, (tr, va) in enumerate(gkf.split(np.arange(len(df)), groups=groups))
    ]


def constant_baseline_oof(
    df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray, str]],
    stat: str = "median",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fold-safe constant mean/median baseline out-of-fold predictions (in %) (fixes P-240 & P-243)."""
    if stat not in ("median", "mean"):
        raise ValueError(f"stat must be 'median' or 'mean', got {stat!r}")
    if not splits:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), np.empty(0, dtype=object)

    y_pct = pd.to_numeric(df["rejection_frac"], errors="coerce").to_numpy(dtype=np.float64) * 100.0
    groups = np.array(
        [s if s.startswith("ION_") else (s[:14] if len(s) >= 14 else s) for s in df["inchikey"].astype(str)],
        dtype=object,
    )
    oof_true, oof_pred, oof_grp = [], [], []
    for tr, va, _ in splits:
        y_tr = y_pct[tr]
        y_tr_fin = y_tr[np.isfinite(y_tr)]
        val = (
            (float(np.median(y_tr_fin)) if stat == "median" else float(np.mean(y_tr_fin)))
            if len(y_tr_fin) > 0
            else float("nan")
        )
        oof_true.append(y_pct[va])
        oof_pred.append(np.full(len(va), val, dtype=np.float64))
        oof_grp.append(groups[va])
    return np.concatenate(oof_true), np.concatenate(oof_pred), np.concatenate(oof_grp)
