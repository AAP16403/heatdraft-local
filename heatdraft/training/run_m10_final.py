"""M10: the benchmark reported in the thesis paper. Every learned model is fitted with five seeds and all predictions are stored.

Differences from M9/M9c/M9d:
  * category labels of the HeatDraft trees match the data (heatdraft.closures.coupled_tree_closures);
  * nine wrong structures of the Wang et al. compilation are repaired in the loader (heatdraft.data.chemistry);
  * sulfonamides are uncharged, not zwitterionic, between their two pKa values (heatdraft.data.chemistry.forms_zwitterion);
  * the feed concentration of the 2025 CEC study is 300 ng/L, and its six ratios without detectable solute are left out;
  * "MatchedAdditive" uses HeatDraft's learners, descriptors, starting prediction, inner validation, support factor and
    weights, and differs only in that the trees correct the rejection instead of the parameters;
  * the experiment on the amount of data draws a new subset of studies for each seed and includes the additive trees;
  * all additive models start from the same unfitted model as HeatDraft (every coordinate zero), see "light";
  * XGBoost and random forest are also run with settings chosen by inner grouped validation, see "light".

Usage (repository root), each part cached and restartable:
  python -X utf8 -m heatdraft.training.run_m10_final cv {membrane_lomo|reference|molecule} [--part i --of n]
  python -X utf8 -m heatdraft.training.run_m10_final ablations {membrane_lomo|reference|molecule} [--part i --of n]
  python -X utf8 -m heatdraft.training.run_m10_final curve [--part i --of n]
  python -X utf8 -m heatdraft.training.run_m10_final curve_matched [--part i --of n]
  python -X utf8 -m heatdraft.training.run_m10_final transfer {base|expanded}
  python -X utf8 -m heatdraft.training.run_m10_final light {membrane_lomo|reference|molecule|curve|base|expanded} [--part i --of n]
  python -X utf8 -m heatdraft.training.run_m10_final variants {membrane_lomo|reference|molecule} [--part i --of n]
  python -X utf8 -m heatdraft.training.run_m10_final collect
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from heatdraft.closures import coupled_tree_closures as ctc
from heatdraft.engine import dataframe_to_batch
from heatdraft.eval.metrics import CV_GROUP_COLUMNS, cv_group_labels, make_cv_splits
from heatdraft.routing.router import MEM_RO
from heatdraft.training import run_m9c_paired_oof as c
from heatdraft.training import run_m9d_clean_transfer as clean
from heatdraft.training.run_m9_coupled_tree_v24 import _physical_audit_v24
from heatdraft.training.run_m9c_tree_residual import tree_residual
from heatdraft.training.zone_trainer import calibrate_zone_conformal, compute_5band_weights, evaluate_zone_conformal

OUT = c.ROOT / "runs" / "m10_final"
SEEDS = (42, 1042, 2042, 3042, 4042)
HD, HD0 = "V24_Coupled_Ens_g0.45", "V24_Coupled_Ens_g0.0"
STEPS, STRENGTHS = (0.15, 0.35, 0.65, 1.00, 1.30), (0.60, 0.80, 1.00, 1.15)
f64 = lambda a: np.asarray(a, dtype=np.float64)


class MatchedAdditive:
    """HeatDraft's fitting procedure with one learned quantity: a shift of the predicted rejection in percentage points."""

    def __init__(self, algorithm: str, seed: int, val_col: str, gamma: float = 0.45, macro: float = 0.45, n_rounds: int = 4):
        self.algorithm, self.seed, self.val_col, self.gamma, self.macro, self.n_rounds = algorithm, seed, val_col, gamma, macro, n_rounds

    def _state(self, d: pd.DataFrame):
        b = dataframe_to_batch(d, device="cpu")
        p, ab, led, _ = ctc._eval_engine_with_delta(b, np.zeros((len(d), ctc.N_PARAMS)))
        q, _ = ctc._extract_disentangled_features(d, led)
        x = np.column_stack([q["M"], q["S"], q["E"], q["T"]])
        return f64(p), ab, np.column_stack([x[:, self.cols] if hasattr(self, "cols") else x, p]), q, q["is_pfas"] & (b["mem_class_id"].numpy() != MEM_RO)

    def fit(self, d: pd.DataFrame) -> "MatchedAdditive":
        b = dataframe_to_batch(d, device="cpu")
        ok = (~b["is_tier_t3"] & b["identity_valid"] & torch.isfinite(b["rejection_frac"])).numpy()
        d = d[ok].reset_index(drop=True)
        y = 100.0 * f64(d["rejection_frac"])
        # descriptors shared by several parameter groups are used once
        p, ab, X, q, pf = self._state(d)
        _, first = np.unique(X[:, :-1], axis=1, return_index=True)
        self.cols = np.sort(first)
        X = np.column_stack([X[:, self.cols], p])
        tr, va = ctc._stratified_group_val_split(d, cv_group_labels(d, self.val_col), test_size=0.18, seed=self.seed)
        gate = ctc.CoupledAutogradTreeEngine(algorithm=self.algorithm)
        gate.ood_q_lo_, gate.ood_q_hi_ = (np.quantile(q["ood_x"][tr], v, axis=0) for v in (0.01, 0.99))
        self.gate, g = gate, gate._compute_ood_gate(q)
        live = ~ab
        split = int((pf[tr] & live[tr]).sum()) >= 40
        # a separate regressor for PFAS on NF membranes when at least 40 rows are available, as in HeatDraft
        self.parts = [("main", ~pf if split else np.ones(len(d), bool), self.gamma, self.macro)]
        if split:
            self.parts.append(("pfas", pf, min(self.gamma, 0.10), 0.08))
        self.split, self.models = split, {}
        for name, mask, gamma, macro in self.parts:
            rows = tr[(mask & live)[tr]]
            w = f64(compute_5band_weights(y[rows] / 100.0, gamma=gamma))
            cur, rounds = p.copy(), []
            score = lambda v: ctc._composite_val_score(y[va], np.clip(v[va], 0, 100), ab[va], macro_weight=macro, row_mask=mask[va])
            best = score(cur)
            has_val = np.isfinite(best) and (name == "main" or int(mask[va].sum()) >= 12)
            for r in range(self.n_rounds if has_val else 0):
                reg = ctc._make_group_regressor(self.algorithm, self.seed + r * 31 + (1 if name == "main" else 7))
                reg.fit(X[rows], np.clip(y[rows] - np.clip(cur[rows], 0, 100), -95, 95), sample_weight=w)
                step, eta = f64(reg.predict(X)), 0.0
                for e in STEPS:
                    s = score(cur + e * g * step)
                    if s < best - 1e-3:
                        best, eta = s, e
                if eta == 0.0:
                    break
                cur = cur + eta * g * step
                rounds.append((eta, reg))
            strength = 1.0
            for e in STRENGTHS:
                s = score(p + e * (cur - p))
                if s < best - 1e-3:
                    best, strength = s, e
            self.models[name] = (strength, rounds)
        return self

    def shift(self, d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        p, _, X, q, pf = self._state(d)
        g, out = self.gate._compute_ood_gate(q), np.zeros(len(d))
        for name, (strength, rounds) in self.models.items():
            m = np.ones(len(d), bool) if not self.split else (pf if name == "pfas" else ~pf)
            for eta, reg in rounds:
                out[m] += strength * eta * g[m] * f64(reg.predict(X[m])) if m.any() else 0.0
        return p, out


def matched_additive(d_tr, evals, seed, val_col):
    ms = [MatchedAdditive(a, s, val_col).fit(d_tr) for a, s in (("extra_trees", seed), ("xgboost", seed + 101))]
    out = {}
    for k, d in evals.items():
        r = [m.shift(d) for m in ms]
        out[k] = np.clip(r[0][0] + np.mean([x[1] for x in r], axis=0), 0.0, 100.0)
    return out


def refit_all(d_tr, evals, members, seed, val_col):
    """HeatDraft fitted once more on all training rows with the step sizes and strengths chosen by the inner validation."""
    ms = [ctc.CoupledAutogradTreeEngine(algorithm=m.algorithm, band_balance_gamma=0.45, macro_val_weight=0.45, val_group_col=val_col, seed=s,
                                        fixed_schedule=[(r.eta_main, r.eta_m, r.eta_pfas) for r in m.rounds_],
                                        fixed_strengths=(m.global_strength_, m.pfas_strength_)).fit(d_tr) for m, s in zip(members, (seed, seed + 101))]
    return {k: ctc._eval_engine_with_delta(dataframe_to_batch(d, "cpu"), np.mean([m.predict_details(d)["delta"] for m in ms], axis=0))[0] for k, d in evals.items()}


def save(path: Path, **arrays) -> None:
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def primary():
    d = c.load_nature_dataset(validate=True)
    eng = c.SequentialMembraneEngine(c.LiteratureClosures(False), c.RegimeRouter(learnable_sharpness=False))
    ref, _, zone = c._pred(eng, None, d)
    return d, 100.0 * f64(d["rejection_frac"]), f64(ref), zone


def cv(protocol: str, part: int, of: int, ablations: bool) -> None:
    d, y, ref, _ = primary()
    zero, splits, gcol, t0 = c.zero_correction(d), make_cv_splits(d, protocol), CV_GROUP_COLUMNS[protocol], time.time()
    kind = "abl" if ablations else "cv"
    todo = [(sd, fi) for sd in (SEEDS[:3] if ablations else SEEDS) for fi in range(len(splits))]
    for sd, fi in todo[part::of]:
        dst = OUT / "folds" / f"{kind}_{protocol}_s{sd}_f{fi:02d}.npz"
        if dst.exists():
            continue
        tr, te, _ = splits[fi]
        a, b, s = d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True), sd + fi
        ev, P, fit = {"te": b}, {}, lambda **k: c.fit_heatdraft(a, ev, val_col=gcol, seed=s, **({"gamma": 0.45, "macro": 0.45} | k))
        o, mem = fit()
        extra = dict(row=te, delta=np.mean([m.predict_details(b)["delta"] for m in mem], axis=0), rounds=[len(m.rounds_) for m in mem])
        if ablations:
            P["ExtraTreesOnly"], P["XGBoostOnly"] = mem[0].predict(b), mem[1].predict(b)
            P["NoMembraneOffset"] = fit(use_eb_membrane_prior=False)[0]["te"]["rejection_pct"]
            P["NoSupportGate"] = fit(use_ood_gate=False)[0]["te"]["rejection_pct"]
            off = [ctc.CoupledAutogradTreeEngine(algorithm=q, n_rounds=0, band_balance_gamma=0.45, macro_val_weight=0.45, val_group_col=gcol, seed=z).fit(a)
                   for q, z in (("extra_trees", s), ("xgboost", s + 101))]
            P["OffsetsOnly"] = ctc._eval_engine_with_delta(dataframe_to_batch(b, "cpu"), np.mean([m.predict_details(b)["delta"] for m in off], axis=0))[0]
            P["RefitAllRows"] = refit_all(a, ev, mem, s, gcol)["te"]
            P[HD] = o["te"]["rejection_pct"]
        else:
            P |= {"Pure_Physics": ref[te], "ZeroCorrection": zero[te], "Constant_Median": np.full(len(te), np.median(y[tr])), HD: o["te"]["rejection_pct"]}
            P[HD0] = fit(gamma=0.0, macro=0.35)[0]["te"]["rejection_pct"]
            P |= {k: v["te"] for k, v in c.baselines(a, ev, s).items()}
            P["MatchedAdditive"] = matched_additive(a, ev, s, gcol)["te"]
        save(dst, **extra, **{f"pred__{k}": f64(v) for k, v in P.items()})
        print(f"{kind} {protocol} seed {sd} fold {fi} {time.time() - t0:.0f}s", {k: round(float(np.abs(f64(P[k]) - y[te]).mean()), 1) for k in P}, flush=True)


def curve(part: int, of: int) -> None:
    d, y, ref, _ = primary()
    splits, t0 = make_cv_splits(d, "reference"), time.time()
    todo = [(fr, sd, fi) for fr in (0.25, 0.50) for sd in SEEDS for fi in range(len(splits))]
    for fr, sd, fi in todo[part::of]:
        dst = OUT / "folds" / f"curve_{int(100 * fr)}_s{sd}_f{fi:02d}.npz"
        if dst.exists():
            continue
        tr, te, _ = splits[fi]
        g = cv_group_labels(d.iloc[tr], "reference")
        u = np.unique(g)
        keep = np.random.default_rng([sd, fi, int(100 * fr)]).choice(u, size=max(4, int(round(len(u) * fr))), replace=False)
        tr = tr[np.isin(g, keep)]
        a, b, s = d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True), sd + fi
        ev = {"te": b}
        P = {"Pure_Physics": ref[te], HD: c.fit_heatdraft(a, ev, gamma=0.45, macro=0.45, val_col="reference", seed=s)[0]["te"]["rejection_pct"],
             }
        P |= {k: v["te"] for k, v in c.baselines(a, ev, s).items()}
        save(dst, row=te, n_train=len(tr), n_studies=len(keep), **{f"pred__{k}": f64(v) for k, v in P.items()})
        print(f"curve {fr} seed {sd} fold {fi} n={len(tr)} {time.time() - t0:.0f}s", flush=True)


def curve_matched(part: int, of: int) -> None:
    """The matched additive model on the same reduced sets of training studies as in curve()."""
    d, y, _, _ = primary()
    splits, t0 = make_cv_splits(d, "reference"), time.time()
    todo = [(fr, sd, fi) for fr in (0.25, 0.50) for sd in SEEDS for fi in range(len(splits))]
    for fr, sd, fi in todo[part::of]:
        dst = OUT / "folds" / f"matched_curve_{int(100 * fr)}_s{sd}_f{fi:02d}.npz"
        if dst.exists():
            continue
        tr, te, _ = splits[fi]
        g = cv_group_labels(d.iloc[tr], "reference")
        u = np.unique(g)
        keep = np.random.default_rng([sd, fi, int(100 * fr)]).choice(u, size=max(4, int(round(len(u) * fr))), replace=False)
        tr = tr[np.isin(g, keep)]
        p = matched_additive(d.iloc[tr].reset_index(drop=True), {"te": d.iloc[te].reset_index(drop=True)}, sd + fi, "reference")["te"]
        save(dst, row=te, n_train=len(tr), pred__MatchedAdditive=f64(p))
        print(f"matched curve {fr} seed {sd} fold {fi} n={len(tr)} {time.time() - t0:.0f}s {np.abs(p - y[te]).mean():.1f}", flush=True)


def transfer(pool: str) -> None:
    t0, D = time.time(), clean.load()
    parts, evals = D["parts"], D["tests"]
    z = evals["cec"]
    evals["cec"] = z[z["rejection_frac"] > 0].reset_index(drop=True)  # six ratios without detectable solute in either stream
    use = ["trocs", "pfas", "ions", "salts"] + (["addon"] if pool == "expanded" else [])
    d_tr = pd.concat([parts[k] for k in use], ignore_index=True)
    eng = c.SequentialMembraneEngine(c.LiteratureClosures(False), c.RegimeRouter(learnable_sharpness=False))
    _, ab_tr, _ = c._pred(eng, None, d_tr)
    y_tr = 100.0 * f64(d_tr["rejection_frac"])
    info = dict(pool=pool, rows=len(d_tr), abstained=int(ab_tr.sum()), below20=int((y_tr < 20).sum()), n_shared=D["n_shared"], dropped=D["dropped"], n_cec=len(evals["cec"]))
    print(info, flush=True)
    fixed, ref_pred = {}, {}
    for k, te in evals.items():
        p, ab, zn = c._pred(eng, None, te)
        ref_pred[k] = f64(p)
        cls = {"ions": "ions", "pfas": "pfas", "cec": "trocs"}[k]
        fixed |= {f"{k}__abstain": ab, f"{k}__zone": zn, f"{k}__y": 100.0 * f64(te["rejection_frac"]),
                  f"{k}__reference": te["reference"].map(lambda r: c._norm_ref(r).lower()).to_numpy(dtype=str), f"{k}__inchikey": te["inchikey"].astype(str).to_numpy(dtype=str),
                  f"{k}__pred__Pure_Physics": ref_pred[k], f"{k}__pred__ZeroCorrection": c.zero_correction(te),
                  f"{k}__pred__Constant_Median": np.full(len(te), 100.0 * float(parts[cls]["rejection_frac"].median()))}
    save(OUT / f"transfer_{pool}_fixed.npz", **fixed)
    for sd in SEEDS:
        dst = OUT / f"transfer_{pool}_s{sd}.npz"
        if dst.exists():
            continue
        o, mem = c.fit_heatdraft(d_tr, evals, gamma=0.45, macro=0.45, val_col="reference", seed=sd)
        P = {HD: {k: o[k]["rejection_pct"] for k in evals}}
        o0, _ = c.fit_heatdraft(d_tr, evals, gamma=0.0, macro=0.35, val_col="reference", seed=sd)
        P[HD0] = {k: o0[k]["rejection_pct"] for k in evals}
        P |= c.baselines(d_tr, evals, sd, with_mlp=True)
        P["MatchedAdditive"] = matched_additive(d_tr, evals, sd, "reference")
        steps = [sum(r.eta_pfas > 0 for r in m.rounds_) for m in mem]
        msteps = [sum(r.eta_m > 0 for r in m.rounds_) for m in mem]
        rp = {k: o[k]["r_p_eff_nm"] for k in evals}
        # nominal 80% intervals with publications withheld inside each source
        pairs = [c._ref_disjoint_split(parts[k], holdout_frac=0.18, seed=sd + 1) for k in use]
        f_, cal = (pd.concat([p[i] for p in pairs], ignore_index=True) for i in (0, 1))
        oc, _ = c.fit_heatdraft(f_, {"cal": cal, **evals}, gamma=0.45, macro=0.45, val_col="reference", seed=sd)
        yc = 100.0 * f64(cal["rejection_frac"])
        v = ~oc["cal"]["abstain"] & np.isfinite(yc)
        conf = calibrate_zone_conformal(yc[v], oc["cal"]["rejection_pct"][v], oc["cal"]["zone_id"][v], alpha=0.20)
        ce = {}
        for k in evals:
            v = ~oc[k]["abstain"] & np.isfinite(fixed[f"{k}__y"])
            ce[k] = evaluate_zone_conformal(fixed[f"{k}__y"][v], oc[k]["rejection_pct"][v], oc[k]["zone_id"][v], conf)
        js = dict(info, seed=sd, pfas_steps=steps, membrane_steps=msteps, conformal=conf, conformal_eval=ce, audit=_physical_audit_v24(c.load_nature_dataset(validate=True), mem))
        (OUT / f"transfer_{pool}_s{sd}.json").write_text(json.dumps(js, indent=1, default=float), encoding="utf-8")
        save(dst, **{f"{k}__pred__{n}": f64(P[n][k]) for n in P for k in evals}, **{f"{k}__rp": rp[k] for k in evals})
        m = {k: ~fixed[f"{k}__abstain"] for k in evals}
        print(pool, sd, steps, {n: [round(float(np.abs(f64(P[n][k]) - fixed[f"{k}__y"])[m[k]].mean()), 1) for k in evals] for n in P},
              {k: round(float(ce[k]["empirical_coverage_pct"]), 1) for k in ce}, f"{time.time() - t0:.0f}s", flush=True)


XGB_GRID = [dict(max_depth=d, learning_rate=lr, n_estimators=n, min_child_weight=w) for d in (3, 6) for lr, n in ((0.03, 300), (0.08, 300)) for w in (1, 8)]
RF_GRID = [dict(min_samples_leaf=leaf, max_features=f) for leaf in (2, 5, 12) for f in (0.33, 1.0)]


def tuned(d_tr, evals, seed, val_col):
    """XGBoost and random forest with settings chosen on three inner folds that keep whole groups together (squared-error fit, MAE score)."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import GroupKFold
    from xgboost import XGBRegressor
    from heatdraft.training.ml_baselines import _valid_train_mask, extract_feature_matrix
    a = d_tr[_valid_train_mask(d_tr)].reset_index(drop=True)
    y, g = 100.0 * f64(a["rejection_frac"]), cv_group_labels(a, val_col)
    X, med = extract_feature_matrix(a)
    make = {"TunedXGBoost": (XGB_GRID, lambda k: XGBRegressor(subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, reg_alpha=0.5, n_jobs=3, random_state=seed, verbosity=0, **k)),
            "TunedRandomForest": (RF_GRID, lambda k: RandomForestRegressor(n_estimators=120, n_jobs=3, random_state=seed, **k))}
    out, picked, folds = {}, {}, list(GroupKFold(n_splits=3, shuffle=True, random_state=seed).split(X, y, g))
    for name, (grid, mk) in make.items():
        s = [np.mean([np.abs(np.clip(mk(k).fit(X[i], y[i]).predict(X[j]), 0, 100) - y[j]).mean() for i, j in folds]) for k in grid]
        k = grid[int(np.argmin(s))]
        m = mk(k).fit(X, y)
        out[name] = {q: np.clip(m.predict(extract_feature_matrix(d, medians=med)[0]), 0, 100) for q, d in evals.items()}
        picked[name] = k
    return out, picked


def additive_network(d_tr, evals, b_tr, b_ev, seed):
    from heatdraft.training.ml_baselines import _train_torch_mlp, _valid_train_mask, extract_feature_matrix
    ok = _valid_train_mask(d_tr)
    X, med = extract_feature_matrix(d_tr[ok])
    p = _train_torch_mlp(np.column_stack([X, b_tr[ok] / 100.0]).astype(np.float32), (100.0 * f64(d_tr["rejection_frac"])[ok] - b_tr[ok]).astype(np.float32),
                         {k: np.column_stack([extract_feature_matrix(d, medians=med)[0], b_ev[k] / 100.0]).astype(np.float32) for k, d in evals.items()},
                         epochs=180, lr=4e-3, seed=seed, residual_scale=100.0, sample_weight=None)
    return {k: np.clip(b_ev[k] + p[k], 0.0, 100.0) for k in evals}


def light_models(a, evals, b_tr, b_ev, seed, val_col, keep=None):
    """Models that take seconds to fit; every additive model starts from the unfitted model. keep: rows usable by the additive trees."""
    keep = np.ones(len(a), bool) if keep is None else keep
    P, picked = tuned(a, evals, seed, val_col)
    P["FAIR_UnconstrainedHybrid"] = additive_network(a, evals, b_tr, b_ev, seed)
    f = a[keep].reset_index(drop=True)
    P |= {f"TreeResidual_g{g}": {k: tree_residual(f, d, b_tr[keep], b_ev[k], seed, g) for k, d in evals.items()} for g in (0.0, 0.45)}
    return P, picked


def light(what: str, part: int, of: int) -> None:
    t0 = time.time()
    if what in ("base", "expanded"):
        D = clean.load()
        evals = D["tests"]
        evals["cec"] = evals["cec"][evals["cec"]["rejection_frac"] > 0].reset_index(drop=True)
        a = pd.concat([D["parts"][k] for k in ["trocs", "pfas", "ions", "salts"] + (["addon"] if what == "expanded" else [])], ignore_index=True)
        eng = c.SequentialMembraneEngine(c.LiteratureClosures(False), c.RegimeRouter(learnable_sharpness=False))
        keep, b_tr, b_ev = ~c._pred(eng, None, a)[1], f64(c.zero_correction(a)), {k: f64(c.zero_correction(d)) for k, d in evals.items()}
        for sd in SEEDS[part::of]:
            P, picked = light_models(a, evals, b_tr, b_ev, sd, "reference", keep)
            save(OUT / f"light_{what}_s{sd}.npz", picked=json.dumps(picked), **{f"{k}__pred__{n}": f64(P[n][k]) for n in P for k in evals})
            print("light", what, sd, f"{time.time() - t0:.0f}s", picked, flush=True)
        return
    d, y, _, _ = primary()
    zero = f64(c.zero_correction(d))
    protocol = "reference" if what == "curve" else what
    splits, gcol = make_cv_splits(d, protocol), CV_GROUP_COLUMNS[protocol]
    todo = [(fr, sd, fi) for fr in ((0.25, 0.50) if what == "curve" else (1.0,)) for sd in SEEDS for fi in range(len(splits))]
    for fr, sd, fi in todo[part::of]:
        dst = OUT / "folds" / (f"light_curve_{int(100 * fr)}_s{sd}_f{fi:02d}.npz" if what == "curve" else f"light_{what}_s{sd}_f{fi:02d}.npz")
        if dst.exists():
            continue
        tr, te, _ = splits[fi]
        if what == "curve":
            g = cv_group_labels(d.iloc[tr], "reference")
            u = np.unique(g)
            tr = tr[np.isin(g, np.random.default_rng([sd, fi, int(100 * fr)]).choice(u, size=max(4, int(round(len(u) * fr))), replace=False))]
        a, b = d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True)
        P, picked = light_models(a, {"te": b}, zero[tr], {"te": zero[te]}, sd + fi, gcol)
        save(dst, row=te, picked=json.dumps(picked), **{f"pred__{k}": f64(v["te"]) for k, v in P.items()}, pred__ZeroCorrection=zero[te])
        print("light", what, fr, sd, fi, f"{time.time() - t0:.0f}s", {k: round(float(np.abs(v["te"] - y[te]).mean()), 1) for k, v in P.items()}, flush=True)


def variants(protocol: str, part: int, of: int) -> None:
    """HeatDraft with other fitting constants: damping x4 and /4, step limit halved, coordinate limits halved."""
    d, y, _, _ = primary()
    splits, gcol, t0 = make_cv_splits(d, protocol), CV_GROUP_COLUMNS[protocol], time.time()
    todo = [(sd, fi) for sd in SEEDS[:2] for fi in range(len(splits))]
    for sd, fi in todo[part::of]:
        dst = OUT / "folds" / f"var_{protocol}_s{sd}_f{fi:02d}.npz"
        if dst.exists():
            continue
        tr, te, _ = splits[fi]
        a, b, s, P = d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True), sd + fi, {}
        for name, kw, lim in (("Damping88", dict(damping=88.0), 1.0), ("Damping5", dict(damping=5.5), 1.0), ("HalfLimits", {}, 0.5)):
            full = ctc.PARAM_LIMITS.copy()
            ctc.PARAM_LIMITS[:] = full * lim
            try:
                ms = [ctc.CoupledAutogradTreeEngine(algorithm=q, band_balance_gamma=0.45, macro_val_weight=0.45, val_group_col=gcol, seed=z, **kw).fit(a) for q, z in (("extra_trees", s), ("xgboost", s + 101))]
                P[name] = ctc._eval_engine_with_delta(dataframe_to_batch(b, "cpu"), np.mean([m.predict_details(b)["delta"] for m in ms], axis=0))[0]
            finally:
                ctc.PARAM_LIMITS[:] = full
        save(dst, row=te, **{f"pred__{k}": f64(v) for k, v in P.items()})
        print("var", protocol, sd, fi, f"{time.time() - t0:.0f}s", {k: round(float(np.abs(v - y[te]).mean()), 1) for k, v in P.items()}, flush=True)


def collect() -> None:
    d, y, _, zone = primary()
    for protocol in ("membrane_lomo", "reference", "molecule"):
        n = len(make_cv_splits(d, protocol))
        for kind in ("cv", "abl", "var"):
            per = []
            for sd in SEEDS:
                fs = [OUT / "folds" / f"{kind}_{protocol}_s{sd}_f{i:02d}.npz" for i in range(n)]
                if all(f.exists() for f in fs):
                    q = [dict(np.load(f)) for f in fs]
                    if kind == "cv":  # additive models refitted from the unfitted model, and the tuned comparators
                        for i, z in enumerate(q):
                            z.pop("pred__Pure_Physics", None)
                            z |= {k: v for k, v in np.load(OUT / "folds" / f"light_{protocol}_s{sd}_f{i:02d}.npz").items() if k.startswith("pred__")}
                    per.append(q)
            if not per:
                continue
            row = np.concatenate([q["row"] for q in per[0]])
            out = dict(row=row, y=y[row], zone=zone[row], seeds=len(per), fold=np.concatenate([np.full(len(q["row"]), i) for i, q in enumerate(per[0])]))
            if kind != "var":
                out |= dict(rounds=np.array([[q["rounds"] for q in s] for s in per]), delta=np.stack([np.concatenate([q["delta"] for q in s]) for s in per]))
            out |= {k: np.stack([np.concatenate([q[k] for q in s]) for s in per]) for k in per[0][0] if k.startswith("pred__")}
            save(OUT / f"{kind}_{protocol}.npz", **out)
            print(kind, protocol, len(per), "seeds", {k[6:]: np.abs(v - y[row]).mean(1).round(2).tolist() for k, v in out.items() if k.startswith("pred__")}, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cv", "ablations", "curve", "curve_matched", "transfer", "light", "variants", "collect"))
    ap.add_argument("what", nargs="?")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    torch.set_num_threads(2)
    (OUT / "folds").mkdir(parents=True, exist_ok=True)
    if a.mode in ("cv", "ablations"):
        cv(a.what, a.part, a.of, a.mode == "ablations")
    elif a.mode == "curve":
        curve(a.part, a.of)
    elif a.mode == "curve_matched":
        curve_matched(a.part, a.of)
    elif a.mode == "transfer":
        transfer(a.what)
    elif a.mode == "light":
        light(a.what, a.part, a.of)
    elif a.mode == "variants":
        variants(a.what, a.part, a.of)
    else:
        collect()


if __name__ == "__main__":
    main()
