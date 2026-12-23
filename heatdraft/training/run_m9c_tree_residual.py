"""Additive residual comparator built from the same tree learners as HeatDraft.

The neural additive model differs from HeatDraft in both learner and design. This one keeps the learners
(Extra Trees + XGBoost, averaged, HeatDraft settings) and changes only where the correction enters.
Usage: python -X utf8 -m heatdraft.training.run_m9c_tree_residual
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from heatdraft.closures.coupled_tree_closures import _make_group_regressor
from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.data.loaders import load_nature_dataset
from heatdraft.engine import SequentialMembraneEngine
from heatdraft.eval.metrics import make_cv_splits
from heatdraft.routing.router import RegimeRouter
from heatdraft.training.ml_baselines import (_valid_train_mask, extract_feature_matrix, fit_predict_random_forest,
                                             fit_predict_xgboost)
from heatdraft.training.run_m8_5band_recovery import _pred
from heatdraft.training.run_m9c_paired_oof import OUT_DIR
from heatdraft.training.zone_trainer import compute_5band_weights


def tree_residual(d_tr: pd.DataFrame, d_te: pd.DataFrame, r_tr: np.ndarray, r_te: np.ndarray, seed: int, gamma: float) -> np.ndarray:
    ok = _valid_train_mask(d_tr)
    X, med = extract_feature_matrix(d_tr[ok])
    X = np.column_stack([X, r_tr[ok]])
    Xe = np.column_stack([extract_feature_matrix(d_te, medians=med)[0], r_te])
    y = 100.0 * d_tr["rejection_frac"].to_numpy(dtype=np.float64)[ok]
    w = compute_5band_weights(y / 100.0, gamma=gamma)
    out = []
    for algo, s in (("extra_trees", seed), ("xgboost", seed + 101)):
        m = _make_group_regressor(algo, s)
        m.fit(X, y - r_tr[ok], sample_weight=w)
        out.append(m.predict(Xe))
    return np.clip(r_te + np.mean(out, axis=0), 0.0, 100.0)


def holdouts() -> None:
    from heatdraft.data.expanded_loaders import load_expanded_aqueous_training_addon
    from heatdraft.data.loaders import load_pfas_external_dataset
    from heatdraft.data.open_loaders import (load_est_inorg_ions_dataset, load_est_single_salt_dataset,
                                             load_unified_troc_corpus, load_zenodo_2025_dataset)
    from heatdraft.eval.evaluate_new_datasets import _ions_to_canonical_frame
    from heatdraft.training.run_m6_zone_experiments import _norm_ref, _ref_disjoint_split

    key = lambda f: f["reference"].map(lambda r: _norm_ref(r).lower())
    pf_tr, pf_ho = _ref_disjoint_split(load_pfas_external_dataset(uncensored_only=True, verify_sha256=True, validate=True), holdout_frac=0.30, seed=42)
    io_tr, io_ho = _ref_disjoint_split(_ions_to_canonical_frame(load_est_inorg_ions_dataset()), holdout_frac=0.30, seed=42)
    ss, zen = _ions_to_canonical_frame(load_est_single_salt_dataset()), load_zenodo_2025_dataset()
    ss = ss[~key(ss).isin(set(key(io_tr)) | set(key(io_ho)))]
    base = pd.concat([load_unified_troc_corpus(), pf_tr, io_tr, ss], ignore_index=True)
    addon, _ = load_expanded_aqueous_training_addon(exclude_refs=set(key(io_ho)) | set(key(pf_ho)) | set(key(zen)))
    eng = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter(learnable_sharpness=False))
    for pool, d_tr in (("base", base), ("expanded", pd.concat([base, addon], ignore_index=True))):
        out = {}
        r_tr, ab, _ = _pred(eng, None, d_tr)
        d_fit, r_fit = d_tr[~ab].reset_index(drop=True), r_tr[~ab].astype(np.float64)
        for name, te in (("ions", io_ho), ("pfas", pf_ho), ("cec", zen)):
            r_te, ab_te, _ = _pred(eng, None, te)
            for g in (0.0, 0.45):
                out[f"{name}__g{g}"] = tree_residual(d_fit, te, r_fit, r_te.astype(np.float64), 42, g)
                e = np.abs(out[f"{name}__g{g}"] - 100.0 * te["rejection_frac"].to_numpy(dtype=np.float64))[~ab_te]
                print(pool, name, g, round(float(e.mean()), 2), flush=True)
        np.savez_compressed(OUT_DIR / f"tree_residual_holdout_{pool}.npz", **out)
        # spread between refits of the comparators, for the same five seeds as HeatDraft
        ho, seeds = {"ions": io_ho, "pfas": pf_ho, "cec": zen}, (42, 1042, 2042, 3042, 4042)
        res = {(m, k): [] for m in ("AdditiveTrees", "XGBoost", "RandomForest") for k in ho}
        for sd in seeds:
            xg, rf = fit_predict_xgboost(d_tr, ho, seed=sd), fit_predict_random_forest(d_tr, ho, seed=sd)
            for k, te in ho.items():
                r_te, ab_te, _ = _pred(eng, None, te)
                yy = 100.0 * te["rejection_frac"].to_numpy(dtype=np.float64)
                tr_ = tree_residual(d_fit, te, r_fit, r_te.astype(np.float64), sd, 0.45)
                for m, v in (("AdditiveTrees", tr_), ("XGBoost", xg[k]), ("RandomForest", rf[k])):
                    res[m, k].append(round(float(np.abs(v - yy)[~ab_te].mean()), 2))
        for key_, v in res.items():
            print("refits", pool, *key_, v, flush=True)


def main() -> None:
    warnings.filterwarnings("ignore")
    holdouts()
    df = load_nature_dataset(validate=True)
    y = 100.0 * df["rejection_frac"].to_numpy(dtype=np.float64)
    eng = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter(learnable_sharpness=False))
    ref = _pred(eng, None, df)[0].astype(np.float64)
    for protocol in ("membrane_lomo", "reference", "molecule"):
        row, preds = [], {0.0: [], 0.45: []}
        for fi, (tr, te, _) in enumerate(make_cv_splits(df, protocol)):
            row.append(te)
            for g in preds:
                preds[g].append(tree_residual(df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True), ref[tr], ref[te], 42 + fi, g))
        idx = np.concatenate(row)
        P = {f"pred__TreeResidual_g{g}": np.concatenate(v) for g, v in preds.items()}
        np.savez_compressed(OUT_DIR / f"tree_residual_{protocol}.npz", row=idx, y=y[idx], **P)
        print(protocol, {k: round(float(np.abs(v - y[idx]).mean()), 2) for k, v in P.items()}, flush=True)


if __name__ == "__main__":
    main()
