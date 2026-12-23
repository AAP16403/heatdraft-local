"""M9c: per-row predictions for the M9 / M9b comparisons, plus one-factor ablations.

M9 and M9b stored summary metrics only, so the manuscript could not state how uncertain a
*difference* between two models is, or which component of the fitted model earns its place.
This runner repeats the same splits, seeds and settings and stores every prediction.

Usage (repository root):
  python -X utf8 -m heatdraft.training.run_m9c_paired_oof cv membrane_lomo --seed 42
  python -X utf8 -m heatdraft.training.run_m9c_paired_oof cv reference --seed 42 --ablations
  python -X utf8 -m heatdraft.training.run_m9c_paired_oof holdout base
  python -X utf8 -m heatdraft.training.run_m9c_paired_oof holdout expanded
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from heatdraft.closures import coupled_tree_closures as ctc
from heatdraft.closures.empirical import LiteratureClosures
from heatdraft.data.expanded_loaders import load_expanded_aqueous_training_addon
from heatdraft.data.loaders import load_nature_dataset, load_pfas_external_dataset
from heatdraft.data.open_loaders import (
    load_est_inorg_ions_dataset,
    load_est_single_salt_dataset,
    load_unified_troc_corpus,
    load_zenodo_2025_dataset,
)
from heatdraft.engine import SequentialMembraneEngine, dataframe_to_batch
from heatdraft.eval.evaluate_new_datasets import _ions_to_canonical_frame
from heatdraft.eval.metrics import CV_GROUP_COLUMNS, make_cv_splits
from heatdraft.routing.router import RegimeRouter
from heatdraft.training.ml_baselines import (
    fit_predict_blackbox_mlp,
    fit_predict_random_forest,
    fit_predict_unconstrained_residual_hybrid,
    fit_predict_xgboost,
)
from heatdraft.training.run_m6_zone_experiments import _norm_ref, _ref_disjoint_split
from heatdraft.training.run_m8_5band_recovery import _pred
from heatdraft.training.zone_trainer import compute_5band_weights

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "runs" / "m9c_paired_oof"


def zero_correction(df: pd.DataFrame) -> np.ndarray:
    """Fitted-model solver structure with every learned coordinate set to zero."""
    delta = np.zeros((len(df), ctc.N_PARAMS))
    return ctc._eval_engine_with_delta(dataframe_to_batch(df, "cpu"), delta)[0]


def fit_heatdraft(df_tr, evals, *, gamma, macro, val_col, seed, **kw):
    return ctc.fit_predict_coupled_tree_ensemble(
        df_tr, evals, band_balance_gamma=gamma, macro_val_weight=macro,
        val_group_col=val_col, n_rounds=4, seed=seed, **kw,
    )


def baselines(df_tr, evals, seed, with_mlp=False):
    w5 = compute_5band_weights(df_tr["rejection_frac"].to_numpy(dtype=np.float64), gamma=0.50)
    out = {
        "FAIR_XGBoost": fit_predict_xgboost(df_tr, evals, seed=seed),
        "FAIR_XGBoost_5BandW": fit_predict_xgboost(df_tr, evals, seed=seed, sample_weight=w5),
        "FAIR_RandomForest": fit_predict_random_forest(df_tr, evals, seed=seed),
        "FAIR_UnconstrainedHybrid": fit_predict_unconstrained_residual_hybrid(df_tr, evals, seed=seed),
    }
    if with_mlp:
        out["FAIR_BlackBoxMLP"] = fit_predict_blackbox_mlp(df_tr, evals, seed=seed)
    return out


def run_cv(protocol: str, seed: int, ablations: bool, part: int = 0, of: int = 1) -> None:
    t0 = time.time()
    df = load_nature_dataset(validate=True)
    y = 100.0 * df["rejection_frac"].to_numpy(dtype=np.float64)
    eng = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter(learnable_sharpness=False))
    p_ref, _, zone = _pred(eng, None, df)
    p_zero = zero_correction(df)
    splits = make_cv_splits(df, protocol)
    gcol = CV_GROUP_COLUMNS[protocol]

    tag = f"cv_{protocol}_seed{seed}" + ("_ablations" if ablations else "")
    cache = OUT_DIR / "folds"
    cache.mkdir(exist_ok=True)
    todo = [fi for fi in range(len(splits)) if fi % of == part]
    for fi in todo:
        dst = cache / f"{tag}_f{fi:02d}.npz"
        if dst.exists():
            continue
        tr, te, _ = splits[fi]
        d_tr, d_te = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
        ev, s = {"te": d_te}, seed + fi
        P: dict[str, np.ndarray] = {
            "Pure_Physics": p_ref[te], "ZeroCorrection": p_zero[te], "Constant_Median": np.full(len(te), np.median(y[tr])),
        }

        def add(name, values):
            P[name] = np.asarray(values, dtype=np.float64)

        common = dict(val_col=gcol, seed=s)
        if not ablations:
            o, _ = fit_heatdraft(d_tr, ev, gamma=0.0, macro=0.35, **common)
            add("V24_Coupled_Ens_g0.0", o["te"]["rejection_pct"])
        o, members = fit_heatdraft(d_tr, ev, gamma=0.45, macro=0.45, **common)
        add("V24_Coupled_Ens_g0.45", o["te"]["rejection_pct"])
        delta = np.mean([m.predict_details(d_te)["delta"] for m in members], axis=0)
        gate = o["te"]["coupling_gate"]
        rounds = [m.fit_diagnostics_["n_rounds_accepted"] for m in members]
        if ablations:
            add("Abl_ExtraTreesOnly", members[0].predict(d_te))
            add("Abl_XGBoostOnly", members[1].predict(d_te))
            o, _ = fit_heatdraft(d_tr, ev, gamma=0.45, macro=0.45, use_eb_membrane_prior=False, **common)
            add("Abl_NoMembraneOffset", o["te"]["rejection_pct"])
            o, _ = fit_heatdraft(d_tr, ev, gamma=0.45, macro=0.45, use_ood_gate=False, **common)
            add("Abl_NoSupportGate", o["te"]["rejection_pct"])
            # Categories spelled as in the data (the M9 lists omit mpd_pa, spes, other_pfas, inorganic_ion)
            old = ctc._MEM_MAT_CATS, ctc._PFAS_HEAD_CATS, ctc._AB_CATS
            ctc._MEM_MAT_CATS = ("mpd_pa", "pip_pa", "ca", "spes", "rc", "unknown")
            ctc._PFAS_HEAD_CATS = ("none", "carboxylate", "sulfonate", "sulfonamide", "ether", "other_pfas")
            ctc._AB_CATS = old[2] + ("inorganic_ion",)
            o, _ = fit_heatdraft(d_tr, ev, gamma=0.45, macro=0.45, **common)
            add("Abl_CorrectedCategories", o["te"]["rejection_pct"])
            ctc._MEM_MAT_CATS, ctc._PFAS_HEAD_CATS, ctc._AB_CATS = old
            # Offsets alone: no tree rounds
            off = [ctc.CoupledAutogradTreeEngine(
                algorithm=a, n_rounds=0, band_balance_gamma=0.45, macro_val_weight=0.45,
                val_group_col=gcol, seed=q).fit(d_tr) for a, q in (("extra_trees", s), ("xgboost", s + 101))]
            dd = np.mean([m.predict_details(d_te)["delta"] for m in off], axis=0)
            add("Abl_OffsetsOnly", ctc._eval_engine_with_delta(dataframe_to_batch(d_te, "cpu"), dd)[0])
        else:
            for name, res in baselines(d_tr, ev, s).items():
                add(name, res["te"])
        np.savez_compressed(dst, row=te, fold=np.full(len(te), fi), delta=delta, gate=gate, rounds=np.array([rounds]),
                            **{f"pred__{k}": v for k, v in P.items()})
        print(f"[{tag}] fold {fi + 1}/{len(splits)} {time.time() - t0:.0f}s", flush=True)

    files = [cache / f"{tag}_f{fi:02d}.npz" for fi in range(len(splits))]
    if not all(f.exists() for f in files):
        return
    Z = [dict(np.load(f)) for f in files]
    out = {k: np.concatenate([z[k] for z in Z]) for k in Z[0]}
    idx = out["row"]
    np.savez_compressed(OUT_DIR / f"{tag}.npz", y=y[idx], zone=zone[idx], **out)
    for k in out:
        if k.startswith("pred__"):
            print(f"  {k[6:]:28s} MAE={np.mean(np.abs(out[k] - y[idx])):.2f}", flush=True)


def run_holdout(pool: str, reseed: bool = False) -> None:
    df_trocs = load_unified_troc_corpus()
    df_pfas = load_pfas_external_dataset(uncensored_only=True, verify_sha256=True, validate=True)
    df_ions = _ions_to_canonical_frame(load_est_inorg_ions_dataset())
    df_ss = _ions_to_canonical_frame(load_est_single_salt_dataset())
    df_zen = load_zenodo_2025_dataset()
    pfas_tr, pfas_hold = _ref_disjoint_split(df_pfas, holdout_frac=0.30, seed=42)
    ions_tr, ions_hold = _ref_disjoint_split(df_ions, holdout_frac=0.30, seed=42)
    ion_refs = {_norm_ref(r).lower() for r in pd.concat([ions_hold["reference"], ions_tr["reference"]])}
    ss = df_ss[~df_ss["reference"].map(lambda r: _norm_ref(r).lower()).isin(ion_refs)].reset_index(drop=True)
    d_tr = pd.concat([df_trocs, pfas_tr, ions_tr, ss], ignore_index=True)
    if pool == "expanded":
        held = {_norm_ref(r).lower() for r in pd.concat(
            [ions_hold["reference"], pfas_hold["reference"], df_zen["reference"]])}
        addon, _ = load_expanded_aqueous_training_addon(exclude_refs=held)
        d_tr = pd.concat([d_tr, addon], ignore_index=True)
    evals = {"ions": ions_hold, "pfas": pfas_hold, "cec": df_zen}
    print(pool, len(d_tr), flush=True)
    if reseed:  # sensitivity of the transfer result to the inner validation draw
        out: dict[str, np.ndarray] = {}
        for sd in (42, 1042, 2042, 3042, 4042):
            o, mem = fit_heatdraft(d_tr, evals, gamma=0.45, macro=0.45, val_col="reference", seed=sd)
            for k in evals:
                out[f"{k}__{sd}"] = o[k]["rejection_pct"]
                out[f"{k}__{sd}__ET"], out[f"{k}__{sd}__XGB"] = mem[0].predict(evals[k]), mem[1].predict(evals[k])
            out[f"pfas_steps__{sd}"] = np.array([sum(r.eta_pfas > 0 for r in m.rounds_) for m in mem])
            print("  reseed", sd, {k: round(float(np.nanmean(np.abs(out[f"{k}__{sd}"] - 100 * evals[k]["rejection_frac"]))), 2)
                                   for k in evals}, out[f"pfas_steps__{sd}"], flush=True)
            np.savez_compressed(OUT_DIR / f"reseed_{pool}.npz", **out)
        return

    eng = SequentialMembraneEngine(LiteratureClosures(False), RegimeRouter(learnable_sharpness=False))
    preds: dict[str, dict[str, np.ndarray]] = {k: {} for k in evals}
    extra: dict[str, np.ndarray] = {}
    for k, d in evals.items():
        p, ab, zn = _pred(eng, None, d)
        preds[k]["Pure_Physics"] = p
        preds[k]["ZeroCorrection"] = zero_correction(d)
        extra[f"{k}__abstain"], extra[f"{k}__zone"] = ab, zn
        extra[f"{k}__y"] = 100.0 * d["rejection_frac"].to_numpy(dtype=np.float64)
        extra[f"{k}__reference"] = d["reference"].map(lambda r: _norm_ref(r).lower()).to_numpy(dtype=str)
        extra[f"{k}__inchikey"] = d["inchikey"].astype(str).to_numpy(dtype=str)
        extra[f"{k}__membrane"] = d["membrane_name"].astype(str).to_numpy(dtype=str)
    for gamma, macro, name in ((0.0, 0.35, "V24_Coupled_Ens_g0.0"), (0.45, 0.45, "V24_Coupled_Ens_g0.45")):
        o, _ = fit_heatdraft(d_tr, evals, gamma=gamma, macro=macro, val_col="reference", seed=42)
        for k in evals:
            preds[k][name] = o[k]["rejection_pct"]
        print("  fitted", name, flush=True)
    for name, res in baselines(d_tr, evals, 42, with_mlp=True).items():
        for k in evals:
            preds[k][name] = res[k]
    for k, pd_k in preds.items():
        for name, v in pd_k.items():
            extra[f"{k}__pred__{name}"] = np.asarray(v, dtype=np.float64)
            m = (~extra[f"{k}__abstain"]) & np.isfinite(extra[f"{k}__y"]) & np.isfinite(v)
            print(f"  {k:5s} {name:28s} n={m.sum()} MAE={np.mean(np.abs(v[m] - extra[f'{k}__y'][m])):.2f}", flush=True)
    np.savez_compressed(OUT_DIR / f"holdout_{pool}.npz", **extra)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cv", "holdout", "reseed"))
    ap.add_argument("what")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ablations", action="store_true")
    ap.add_argument("--part", type=int, default=0, help="run folds with index %% of == part (folds are cached)")
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    torch.set_num_threads(3)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.mode == "cv":
        run_cv(a.what, a.seed, a.ablations, a.part, a.of)
    else:
        run_holdout(a.what, reseed=a.mode == "reseed")


if __name__ == "__main__":
    main()
