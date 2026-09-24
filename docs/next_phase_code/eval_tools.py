"""Evaluation helpers proposed for scripts/eval_tools.py."""
from __future__ import annotations

import numpy as np
import pandas as pd

BANDS = [0, 20, 40, 60, 80, 101]


def metric_table(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = yhat - y
    ss = np.sum((y - y.mean()) ** 2)
    return {"n": len(y), "mae": np.mean(np.abs(e)), "rmse": np.sqrt(np.mean(e ** 2)),
            "bias": np.mean(e), "r2": 1 - np.sum(e ** 2) / ss if ss else np.nan,
            "within20": 100 * np.mean(np.abs(e) <= 20)}


def band_table(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    rows = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        m = (y >= lo) & (y < hi)
        if m.any():
            rows.append({"band": f"{lo}-{min(hi, 100)}", "n": int(m.sum()),
                         "mae": float(np.mean(np.abs(yhat[m] - y[m]))),
                         "bias": float(np.mean(yhat[m] - y[m]))})
    return pd.DataFrame(rows)


def baselines(y_train, y_test, membrane_class_train=None, membrane_class_test=None):
    """Constant-mean, constant-median and (optional) class-mean baselines,
    fitted on TRAINING targets only."""
    out = {"const_mean": np.full(len(y_test), np.mean(y_train)),
           "const_median": np.full(len(y_test), np.median(y_train))}
    if membrane_class_train is not None:
        means = pd.Series(y_train).groupby(np.asarray(membrane_class_train)).mean()
        out["class_mean"] = np.asarray([means.get(c, np.mean(y_train))
                                        for c in membrane_class_test])
    return out


def cluster_bootstrap(y, preds: dict, groups, B=5000, seed=0):
    """Resample whole groups (molecules or references). Returns MAE CI per
    model and paired-difference CIs versus the first model."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    idx_by_group = {g: np.flatnonzero(groups == g) for g in uniq}
    names = list(preds)
    err = {k: np.abs(np.asarray(v, float) - y) for k, v in preds.items()}
    draws = {k: [] for k in names}
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_group[g] for g in pick])
        for k in names:
            draws[k].append(err[k][idx].mean())
    out = {}
    ref = np.asarray(draws[names[0]])
    for k in names:
        d = np.asarray(draws[k])
        out[k] = {"mae": err[k].mean(), "ci": tuple(np.percentile(d, [2.5, 97.5]))}
        if k != names[0]:
            out[k]["diff_vs_" + names[0]] = tuple(np.percentile(d - ref, [2.5, 97.5]))
    return out


def mondrian_conformal(cal_y, cal_pred, cal_strata, alpha=0.2):
    """Per-stratum absolute-residual quantile q with finite-sample correction.
    Interval = pred +- q[stratum]; falls back to the pooled quantile when a
    stratum has fewer than 20 calibration rows."""
    r = np.abs(np.asarray(cal_y, float) - np.asarray(cal_pred, float))
    strata = np.asarray(cal_strata)

    def q_of(x):
        n = len(x)
        level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        return float(np.quantile(x, level, method="higher"))

    pooled = q_of(r)
    table = {s: (q_of(r[strata == s]) if (strata == s).sum() >= 20 else pooled)
             for s in np.unique(strata)}
    return table, pooled


def coverage(y, pred, strata, table, pooled):
    q = np.asarray([table.get(s, pooled) for s in strata])
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(pred)) <= q)), float(np.mean(2 * q))


def worst_feature_ood(x, lower, upper, critical_idx):
    """Max normalised exceedance over critical features (not the mean)."""
    span = np.where(upper - lower > 1e-9, upper - lower, 1.0)
    e = np.maximum(lower - x, 0) / span + np.maximum(x - upper, 0) / span
    return float(np.max(e[critical_idx])), float(np.mean(e))
