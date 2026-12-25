"""Does the inner validation protect HeatDraft and the matched additive model when training studies are few (Section 6.6)?

Repeats the new-studies test with 25% of the training publications (same subsets and seeds as run_m10_final.curve) without inner
validation: four rounds with the default step of 0.65 are always taken, on all training rows, with strength 1.
Run from the repository root: python -X utf8 paper/no_validation.py [--part i --of n]; without arguments missing folds are run and the result is written.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import torch

from heatdraft.closures import coupled_tree_closures as ctc
from heatdraft.engine import dataframe_to_batch
from heatdraft.eval.metrics import cv_group_labels, make_cv_splits
from heatdraft.training import run_m10_final as m10

torch.set_num_threads(2)
F, STEP = m10.OUT / "folds", 0.65


class Unchecked(m10.MatchedAdditive):
    """The matched additive model fitted on all rows; every round is accepted with the default step."""

    def fit(self, d):
        b = dataframe_to_batch(d, device="cpu")
        ok = (~b["is_tier_t3"] & b["identity_valid"] & torch.isfinite(b["rejection_frac"])).numpy()
        d = d[ok].reset_index(drop=True)
        y = 100.0 * m10.f64(d["rejection_frac"])
        p, ab, X, q, pf = self._state(d)
        _, first = np.unique(X[:, :-1], axis=1, return_index=True)
        self.cols = np.sort(first)
        X = np.column_stack([X[:, self.cols], p])
        gate = ctc.CoupledAutogradTreeEngine(algorithm=self.algorithm)
        gate.ood_q_lo_, gate.ood_q_hi_ = (np.quantile(q["ood_x"], v, axis=0) for v in (0.01, 0.99))
        self.gate, g, live = gate, gate._compute_ood_gate(q), ~ab
        self.split = int((pf & live).sum()) >= 40
        parts = [("main", ~pf if self.split else np.ones(len(d), bool), self.gamma)] + ([("pfas", pf, min(self.gamma, 0.10))] if self.split else [])
        self.models = {}
        for name, mask, gamma in parts:
            rows = np.flatnonzero(mask & live)
            w, cur, rounds = m10.f64(m10.compute_5band_weights(y[rows] / 100.0, gamma=gamma)), p.copy(), []
            for r in range(self.n_rounds):
                reg = ctc._make_group_regressor(self.algorithm, self.seed + r * 31 + (1 if name == "main" else 7))
                reg.fit(X[rows], np.clip(y[rows] - np.clip(cur[rows], 0, 100), -95, 95), sample_weight=w)
                cur = cur + STEP * g * m10.f64(reg.predict(X))
                rounds.append((STEP, reg))
            self.models[name] = (1.0, rounds)
        return self


def run(part, of):
    d, y, _, _ = m10.primary()
    splits, t0 = make_cv_splits(d, "reference"), time.time()
    for sd, fi in [(sd, fi) for sd in m10.SEEDS for fi in range(len(splits))][part::of]:
        dst = F / f"noval_curve_25_s{sd}_f{fi:02d}.npz"
        if dst.exists():
            continue
        tr, te, _ = splits[fi]
        g = cv_group_labels(d.iloc[tr], "reference")
        u = np.unique(g)
        tr = tr[np.isin(g, np.random.default_rng([sd, fi, 25]).choice(u, size=max(4, int(round(len(u) * 0.25))), replace=False))]
        a, b, s = d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True), sd + fi
        ms = [Unchecked(q, z, "reference").fit(a) for q, z in (("extra_trees", s), ("xgboost", s + 101))]
        r = [m.shift(b) for m in ms]
        add = np.clip(r[0][0] + np.mean([x[1] for x in r], axis=0), 0, 100)
        hs = [ctc.CoupledAutogradTreeEngine(algorithm=q, band_balance_gamma=0.45, macro_val_weight=0.45, val_group_col="reference", seed=z, fixed_schedule=[(STEP, STEP, STEP)] * 4, fixed_strengths=(1.0, 1.0)).fit(a)
              for q, z in (("extra_trees", s), ("xgboost", s + 101))]
        hd = ctc._eval_engine_with_delta(dataframe_to_batch(b, "cpu"), np.mean([m.predict_details(b)["delta"] for m in hs], axis=0))[0]
        m10.save(dst, row=te, pred__HeatDraft=m10.f64(hd), pred__MatchedAdditive=add)
        print(sd, fi, len(tr), round(float(np.abs(hd - y[te]).mean()), 1), round(float(np.abs(add - y[te]).mean()), 1), f"{time.time() - t0:.0f}s", flush=True)


def collect():
    import paper.analysis as A
    from heatdraft.data.loaders import load_nature_dataset
    d = load_nature_dataset(validate=True)
    y, R = 100.0 * d.rejection_frac.to_numpy(float), {}
    for name, key, src in (("HeatDraft", A.HD, "curve"), ("MatchedAdditive", A.MATCH, "matched_curve")):
        E = {}
        for tag, f, k in (("without", "noval_curve", name), ("with", src, key)):
            e = []
            for sd in m10.SEEDS:
                fs = [np.load(F / f"{f}_25_s{sd}_f{i:02d}.npz") for i in range(5)]
                row = np.concatenate([q["row"] for q in fs])
                e.append(np.abs(np.concatenate([q["pred__" + k] for q in fs]) - y[row]))
            E[tag] = np.stack(e)
        R[name] = {t: E[t].mean(1).round(2).tolist() for t in E} | {"mean_" + t: float(E[t].mean()) for t in E} | {"without_minus_with": A.boot(E["without"].mean(0) - E["with"].mean(0), d.reference.to_numpy()[row])}
    e = {k: np.mean([np.abs(np.concatenate([np.load(F / f"noval_curve_25_s{sd}_f{i:02d}.npz")["pred__" + k] for i in range(5)]) - y[row]) for sd in m10.SEEDS], axis=0) for k in ("HeatDraft", "MatchedAdditive")}
    R["HeatDraft_minus_MatchedAdditive_without"] = A.boot(e["HeatDraft"] - e["MatchedAdditive"], d.reference.to_numpy()[row])
    (ROOT / "paper" / "no_validation.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args()
    run(a.part or 0, a.of)
    if a.part is None:
        collect()
