"""Statistics behind the manuscript: reads runs/m10_final, writes paper/analysis.json and prints every quoted number.

Every learned model is fitted with five seeds. Its error on an observation is the mean absolute error over the five fits,
so a difference between two models describes the typical single fit and not one lucky or unlucky seed.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
RUN = ROOT / "runs" / "m10_final"
HD, HD0, REF, CONST = "V24_Coupled_Ens_g0.45", "V24_Coupled_Ens_g0.0", "ZeroCorrection", "Constant_Median"  # REF: the unfitted model
XGB, XGBW, RF, ADD, MLP = "FAIR_XGBoost", "FAIR_XGBoost_5BandW", "FAIR_RandomForest", "FAIR_UnconstrainedHybrid", "FAIR_BlackBoxMLP"
TREE, TREE0, MATCH, TXGB, TRF = "TreeResidual_g0.45", "TreeResidual_g0.0", "MatchedAdditive", "TunedXGBoost", "TunedRandomForest"
UNIT = {"membrane_lomo": "membrane_name", "reference": "reference", "molecule": "inchikey"}  # what each test withholds, and what its intervals resample
PROTOCOLS = ("membrane_lomo", "reference", "molecule")
SEEDS = (42, 1042, 2042, 3042, 4042)
EDGES = [0, 20, 40, 60, 80, 100.0001]


def band(y):
    return np.clip(np.searchsorted(EDGES, y, side="right") - 1, 0, 4)


def cv(protocol, kind="cv"):
    """y, row numbers in the primary dataset, and predictions of shape (seeds, rows) per model."""
    z = np.load(RUN / f"{kind}_{protocol}.npz")
    return z["y"], z["row"], {k[6:]: z[k] for k in z.files if k.startswith("pred__")}, z


def transfer(pool):
    """Per source: y, groups and predictions of shape (seeds, rows); rows on which the transport model abstains are left out."""
    fx, fs = np.load(RUN / f"transfer_{pool}_fixed.npz"), [np.load(RUN / f"transfer_{pool}_s{s}.npz") for s in SEEDS if (RUN / f"transfer_{pool}_s{s}.npz").exists()]
    lt = [np.load(RUN / f"light_{pool}_s{s}.npz") for s in SEEDS]
    out = {}
    for h in ("ions", "pfas", "cec"):
        m = ~fx[f"{h}__abstain"]
        P = {k.split("__pred__")[1]: fx[k][m][None] for k in fx.files if k.startswith(f"{h}__pred__")}
        P |= {k.split("__pred__")[1]: np.stack([f[k][m] for f in fs]) for k in fs[0].files if k.startswith(f"{h}__pred__")}
        P |= {k.split("__pred__")[1]: np.stack([f[k][m] for f in lt]) for k in lt[0].files if k.startswith(f"{h}__pred__")}
        P.pop("Pure_Physics", None)
        ik = np.array([s if s.startswith("ION") else s[:14] for s in fx[f"{h}__inchikey"][m]])
        out[h] = (fx[f"{h}__y"][m], ik if h == "cec" else fx[f"{h}__reference"][m], P)
    return out


def curve():
    """MAE on new studies by share of training studies: model -> {25, 50, 100} -> list over seeds."""
    out, n = {}, {}
    for pct in (25, 50):
        for sd in SEEDS:
            fs = [dict(np.load(RUN / "folds" / f"curve_{pct}_s{sd}_f{i:02d}.npz")) | {k: v for k, v in np.load(RUN / "folds" / f"light_curve_{pct}_s{sd}_f{i:02d}.npz").items() if k.startswith("pred__")}
                  | dict(pred__MatchedAdditive=np.load(RUN / "folds" / f"matched_curve_{pct}_s{sd}_f{i:02d}.npz")["pred__MatchedAdditive"]) for i in range(5)]
            n.setdefault(pct, []).append(np.mean([int(f["n_studies"]) for f in fs]))
            for k in (q[6:] for q in fs[0] if q.startswith("pred__") and q != "pred__Pure_Physics"):
                e = np.concatenate([np.abs(f["pred__" + k] - Y[f["row"]]) for f in fs])
                out.setdefault(k, {}).setdefault(pct, []).append(float(e.mean()))
    y, _, P, _ = cv("reference")
    for k in out:
        out[k][100] = np.abs(P[k] - y).mean(1).tolist()
    return out, {k: float(np.mean(v)) for k, v in n.items()}


def curve_paired(groups):
    """HeatDraft minus each other model at 25% and 50% of the training studies; row errors are averaged over five subsets."""
    src, out = {HD: "curve", XGB: "curve", RF: "curve", MATCH: "matched_curve", TREE: "light_curve", TREE0: "light_curve", REF: "light_curve"}, {}
    for pct in (25, 50):
        E = {}
        for k, f in src.items():
            e = []
            for sd in SEEDS:
                fs = [np.load(RUN / "folds" / f"{f}_{pct}_s{sd}_f{i:02d}.npz") for i in range(5)]
                row = np.concatenate([q["row"] for q in fs])
                e.append(np.abs(np.concatenate([q["pred__" + k] for q in fs]) - Y[row]))
            E[k] = np.mean(e, 0)
        out[pct] = {k: boot(E[HD] - v, groups[row]) for k, v in E.items() if k != HD}
    return out


def err(p, y):
    return np.abs(np.atleast_2d(p) - y).mean(0)


def boot(d, groups, n=4000, seed=0):
    """Mean of d with a 95% interval from resampling whole groups."""
    codes, u = pd.factorize(np.asarray(groups))
    s, c = np.bincount(codes, d), np.bincount(codes)
    pick = np.random.default_rng(seed).integers(0, len(u), (n, len(u)))
    b = s[pick].sum(1) / c[pick].sum(1)
    return dict(diff=float(np.mean(d)), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), clusters=len(u))


def boot_all(d, *groups, n=4000, seed=0):
    """Wider check: publications, membranes and molecules are resampled together and a row gets the product of its weights."""
    rng, w = np.random.default_rng(seed), 1.0
    for g in groups:
        codes, u = pd.factorize(np.asarray(g))
        w = w * rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=n)[:, codes]
    b = (w @ d) / w.sum(1)
    return dict(lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)))


def paired(y, a, b, groups):
    return boot(err(a, y) - err(b, y), groups)


def score(p, y):
    p, b = np.atleast_2d(p), band(y)
    e = np.abs(p - y)
    bands = [float(e[:, b == i].mean()) if (b == i).any() else None for i in range(5)]
    m = e.mean(1)
    return dict(mae=float(m.mean()), lo=float(m.min()), hi=float(m.max()), sd=float(m.std(ddof=1)) if len(m) > 1 else 0.0,
                macro=float(np.mean([v for v in bands if v is not None])), bands=bands, bias=float((p - y).mean()), seeds=m.round(3).tolist(), n=len(y))


DATASHEET = {"cutoff": "Molecular-weight cut-off", "permeance": "Water permeance", "class": "Membrane class"}


def ranking(d, protocol, keys):
    """Pairs of membranes for one compound in one study: share ordered correctly, averaged over fits; a tie counts one half.

    Three rules need no model: the membrane with the lower cut-off, the lower permeance or the tighter class is ranked first.
    """
    y, row, P, _ = cv(protocol)
    t = d.iloc[row].reset_index(drop=True)
    rule = {"cutoff": -t.mwco_da.to_numpy(float), "permeance": -1e12 * t.a_pwp_25_m_pa_s.to_numpy(float), "class": t.membrane_class.map({"RO": 2, "tight-NF": 1, "loose-NF": 0}).to_numpy(float)}
    A, B, st = [], [], []
    for (ref, _), x in t.groupby(["reference", t.inchikey.str[:14]]):
        ix = x.index.to_numpy()
        for i, u in enumerate(ix):
            for v in ix[i + 1:]:
                if t.membrane_name[u] != t.membrane_name[v] and abs(t.ph[u] - t.ph[v]) <= .3 and abs(y[u] - y[v]) >= 10:
                    A.append(u), B.append(v), st.append(ref)
    A, B, st = np.array(A), np.array(B), np.array(st)
    same = (t.membrane_class.to_numpy()[A] == t.membrane_class.to_numpy()[B])
    sgn = np.sign(y[A] - y[B])
    right = lambda p: (0.5 + 0.5 * np.sign(np.round(p[:, A] - p[:, B], 6)) * sgn).mean(0)
    ok = {k: right(P[k]) for k in keys} | {k: right(v[None]) for k, v in rule.items()}
    pc = lambda v: {q: (100 * x if q != "clusters" else x) for q, x in v.items()}
    per_study = lambda v: 100 * float(pd.Series(v).groupby(st).mean().mean())
    return dict(pairs=len(A), studies=len(set(st)), same_class_pairs=int(same.sum()), largest_study=float(pd.Series(st).value_counts(normalize=True).iloc[0]),
                share={k: 100 * float(v.mean()) for k, v in ok.items()}, same_class={k: 100 * float(v[same].mean()) for k, v in ok.items()}, study_mean={k: per_study(v) for k, v in ok.items()},
                hd_minus={k: pc(boot(ok[HD] - v, st)) for k, v in ok.items() if k != HD}, ref_minus={k: pc(boot(ok[REF] - v, st)) for k, v in ok.items() if k != REF},
                cutoff_minus_same={k: pc(boot((ok["cutoff"] - v)[same], st[same])) for k, v in ok.items() if k != "cutoff"})


def near_identical(d):
    """Pairs of publications with the same compound and membrane, pH within 0.1 and pressure within about 10%."""
    y, row, P, _ = cv("reference")
    t = d.iloc[row].reset_index(drop=True)
    t["R"], t["ik"], t["e"], t["x"] = y, t.inchikey.str[:14], err(P[HD], y), err(P[XGB], y)
    g = []
    for (ik, m), x in t.groupby(["ik", "membrane_name"]):
        s = list(x.groupby("reference"))
        for i in range(len(s)):
            for j in range(i + 1, len(s)):
                for a in s[i][1].itertuples():
                    for b in s[j][1].itertuples():
                        if abs(a.ph - b.ph) <= .1 and abs(np.log(a.pressure_pa / b.pressure_pa)) <= .1:
                            g.append((ik, m, s[i][0], s[j][0], abs(a.R - b.R), (a.e + b.e) / 2, (a.x + b.x) / 2))
    return pd.DataFrame(g, columns="ik m a b gap err xgb".split()).groupby(["ik", "m", "a", "b"]).mean(numeric_only=True).reset_index()


def main():
    global Y
    from heatdraft.data.loaders import load_nature_dataset
    d = load_nature_dataset(validate=True)
    Y = 100.0 * d.rejection_frac.to_numpy(float)
    from paper.sensitivity import predict
    led = predict(d).ledger
    d["route_charge"] = led["z_bar"].numpy()
    studies, R = d.reference.to_numpy(), {}
    R["cv"], R["ablations"] = {}, {}
    for p in PROTOCOLS:
        y, row, P, z = cv(p)
        assert np.allclose(y, Y[row])
        t, low, blk = d.iloc[row], y < 20, {}
        g = (t[UNIT[p]].str[:14] if p == "molecule" else t[UNIT[p]]).to_numpy()
        trio = (t.reference.to_numpy(), t.membrane_name.to_numpy(), t.inchikey.str[:14].to_numpy())
        for k in P:
            blk[k] = score(P[k], y)
            if k != HD:
                blk[k]["hd_minus_this"] = paired(y, P[HD], P[k], g)
                blk[k]["hd_minus_this_all"] = boot_all(err(P[HD], y) - err(P[k], y), *trio)
                blk[k]["low_band"] = paired(y[low], P[HD][:, low], P[k][:, low], g[low])
                blk[k]["band4"] = (lambda m: paired(y[m], P[HD][:, m], P[k][:, m], g[m]))(band(y) == 3)
            if k != REF:
                blk[k]["minus_reference"] = paired(y, P[k], P[REF], g)
        for k in (XGB, RF, TREE, TREE0, TXGB, TRF):
            blk[k]["minus_matched"] = paired(y, P[k], P[MATCH], g)
        blk[HD]["rounds"] = z["rounds"].min().item(), z["rounds"].max().item()
        R["cv"][p] = blk
        if (RUN / f"abl_{p}.npz").exists():
            ya, _, Pa, za = cv(p, "abl")
            n = int(za["seeds"])
            Pa[REF] = P[REF]
            if (RUN / f"var_{p}.npz").exists():
                Pa |= cv(p, "var")[2]
            R["ablations"][p] = dict(seeds=n, full=score(Pa[HD], ya)) | {k: score(v, ya) | {"seeds_used": len(v), "minus_full": paired(ya, v, Pa[HD][:len(v)] if len(v) > 1 else Pa[HD], g)} for k, v in Pa.items() if k != HD}
    y, row, P, _ = cv("reference")
    low, fl = y < 20, {}
    for k in (REF, HD, HD0, TREE, MATCH, ADD, XGB, XGBW, RF, TXGB, TRF):
        q = P[k] < 20
        fl[k] = dict(flagged=float(q.sum(1).mean()), true=float((q & low).sum(1).mean()), mean_obs=float(np.mean([y[r].mean() for r in q if r.any()])) if q.any() else None,
                     by_band=[[float(np.mean([(band(r) == i).sum() for r in P[k]])), float(np.mean([r[band(r) == i].mean() for r in P[k] if (band(r) == i).any()] or [np.nan])),
                               float(np.mean([y[band(r) == i].mean() for r in P[k] if (band(r) == i).any()] or [np.nan]))] for i in range(5)])
    R["flags"] = dict(low=int(low.sum()), studies=int(pd.Series(studies[row][low]).nunique()), models=fl)
    keys = [REF, HD, HD0, TREE, TREE0, MATCH, ADD, XGB, XGBW, RF, TXGB, TRF]
    R["ranking"] = {p: ranking(d, p, keys) for p in ("reference", "membrane_lomo")}
    u = near_identical(d)
    R["near_identical"] = dict(pairs=len(u), combos=int(u.groupby(["ik", "m"]).ngroups), gap=float(u.gap.mean()), gap_median=float(u.gap.median()), half=float(u.gap.mean() / 2),
                               hd=float(u.err.mean()), xgb=float(u.xgb.mean()))
    # observations whose value reappears in another publication under nearly the same conditions
    yr, rw, Pr, _ = cv("reference")
    tr_ = d.iloc[rw].reset_index(drop=True)
    twin = np.zeros(len(tr_), bool)
    for _, x in tr_.groupby([tr_.inchikey.str[:14], "membrane_name"]):
        for i in x.index:
            m_ = (x.reference != x.reference[i]) & (np.abs(yr[x.index] - yr[i]) < 0.1) & ((x.ph - x.ph[i]).abs() <= 0.1) & (np.abs(np.log(x.pressure_pa / x.pressure_pa[i])) <= 0.1)
            twin[i] = m_.any()
    R["twins"] = dict(rows=int(twin.sum()), change={k: float(err(v, yr)[~twin].mean() - err(v, yr).mean()) for k, v in Pr.items()})
    combo, rng = u.ik + u.m, np.random.default_rng(0)
    codes, uq = pd.factorize(combo)
    pick = rng.integers(0, len(uq), (4000, len(uq)))
    tot = lambda v: np.bincount(codes, v)[pick].sum(1)
    q = tot(u.gap / 2) / tot(u.err)
    dup = u.gap < 0.1
    R["near_identical"] |= dict(ratio=float((u.gap / 2).sum() / u.err.sum()), ratio_lo=float(np.percentile(q, 2.5)), ratio_hi=float(np.percentile(q, 97.5)), equal=int(dup.sum()),
                                half_without_equal=float(u.gap[~dup].mean() / 2), hd_without_equal=float(u.err[~dup].mean()))
    # HeatDraft error by membrane class and solute type on new studies
    yy, rr, PP, _ = cv("reference")
    tt = d.iloc[rr].reset_index(drop=True)
    kind = np.where(tt.is_pfas.astype(bool), "PFAS", np.where(tt.route_charge.abs() >= 0.1, "charged", "neutral"))
    R["breakdown"] = {c_: {s_: dict(n=int(m_.sum())) | {k: score(PP[k][:, m_], yy[m_])["mae"] for k in (REF, HD, MATCH, XGB)} | {"bias": score(PP[HD][:, m_], yy[m_])["bias"]}
                           for s_ in ("neutral", "charged", "PFAS") if (m_ := (tt.membrane_class.to_numpy() == c_) & (kind == s_)).any()} for c_ in ("RO", "tight-NF", "loose-NF")}
    if (RUN / "folds" / "curve_50_s4042_f04.npz").exists():
        c, n = curve()
        R["curve"] = dict(studies=n, hd_minus=curve_paired(studies), models={k: {str(q): dict(mean=float(np.mean(v)), lo=float(min(v)), hi=float(max(v))) for q, v in m.items()} for k, m in c.items()})
    H = {pool: transfer(pool) for pool in ("base", "expanded") if (RUN / f"transfer_{pool}_s42.npz").exists()}
    R["holdout"] = {}
    for h in ("ions", "pfas", "cec"):
        R["holdout"][h] = {}
        for pool, D in H.items():
            y, g, P = D[h]
            R["holdout"][h][pool] = {k: score(v, y) | ({"hd_minus_this": paired(y, P[HD], v, g)} if k != HD else {}) | {"minus_unfitted": paired(y, v, P[REF], g)} for k, v in P.items()}
        if len(H) == 2:
            (y, g, a), (_, _, b) = H["base"][h], H["expanded"][h]
            R["holdout"][h]["expansion_effect"] = {k: paired(y, b[k], a[k], g) for k in a}
    R["transfer_info"] = {pool: [json.loads((RUN / f"transfer_{pool}_s{s}.json").read_text(encoding="utf-8")) for s in SEEDS if (RUN / f"transfer_{pool}_s{s}.json").exists()] for pool in H}
    # spread between studies for one compound on one membrane
    d["R"], d["ik"], sp = Y, d.inchikey.str[:14], []
    for (_, mem), x in d.groupby(["ik", "membrane_name"]):
        s = x.groupby("reference").agg(R=("R", "mean"), ph=("ph", "mean"), p=("pressure_pa", "mean"))
        for i in range(len(s)):
            for j in range(i + 1, len(s)):
                a, c_ = s.iloc[i], s.iloc[j]
                sp.append((x.compound_name.iloc[0], mem, abs(a.R - c_.R), abs(a.ph - c_.ph), abs(np.log2(a.p / c_.p))))
    pd.DataFrame(sp, columns="compound membrane gap dph dlogp".split()).to_csv(RUN / "between_study_pairs.csv", index=False)
    (ROOT / "paper" / "analysis.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    show(R)


def show(R):
    q = lambda v: f"{v['diff']:+.2f} [{v['lo']:+.2f},{v['hi']:+.2f}]"
    for p, blk in R["cv"].items():
        print("==", p)
        for k, v in blk.items():
            print(f"  {k:26s} {v['mae']:.2f} ({v['lo']:.2f}-{v['hi']:.2f}) macro {v['macro']:.2f} bias {v['bias']:+.1f} bands {[round(b, 1) for b in v['bands']]}"
                  + (f" | HD-this {q(v['hd_minus_this'])} | <20 {q(v['low_band'])} | 60-80 {q(v['band4'])}" if "low_band" in v else f" rounds {v['rounds']}")
                  + (f" | -matched {q(v['minus_matched'])}" if "minus_matched" in v else "") + (f" | -ref {q(v['minus_reference'])}" if "minus_reference" in v else ""))
    for p, blk in R["ablations"].items():
        print("== ablation", p, blk["seeds"], "seeds; full", round(blk["full"]["mae"], 2))
        for k, v in blk.items():
            if isinstance(v, dict) and "minus_full" in v:
                print(f"  {k:22s} {v['mae']:.2f} {q(v['minus_full'])}")
    print("flags", R["flags"]["low"], R["flags"]["studies"])
    for k, v in R["flags"]["models"].items():
        print(f"  {k:26s} flagged {v['flagged']:.1f} true {v['true']:.1f} mean obs {v['mean_obs'] and round(v['mean_obs'], 1)}")
    for p, v in R["ranking"].items():
        print("ranking", p, v["pairs"], v["studies"], {k: round(s, 1) for k, s in v["share"].items()})
        print("   same class", v["same_class_pairs"], {k: round(s, 1) for k, s in v["same_class"].items()}); print("   mean over studies", {k: round(s, 1) for k, s in v["study_mean"].items()}, "largest study", round(v["largest_study"], 2))
        print("   HD-", {k: q(s) for k, s in v["hd_minus"].items()}); print("   REF-", {k: q(s) for k, s in v["ref_minus"].items()})
    print("twins", R["twins"]["rows"], {k: round(v, 2) for k, v in R["twins"]["change"].items()})
    print("near-identical", R["near_identical"]); print("breakdown", R["breakdown"])
    if "curve" in R:
        print("curve HD-", {f: {k: q(v) for k, v in m.items()} for f, m in R["curve"]["hd_minus"].items()})
        print("curve", R["curve"]["studies"], {k: {a: (round(b["mean"], 1), round(b["lo"], 1), round(b["hi"], 1)) for a, b in v.items()} for k, v in R["curve"]["models"].items()})
    for h, blk in R["holdout"].items():
        for pool in ("base", "expanded"):
            if pool in blk:
                print("==", h, pool)
                for k, v in blk[pool].items():
                    print(f"  {k:26s} n={v['n']} {v['mae']:.2f} ({v['lo']:.1f}-{v['hi']:.1f}) macro {v['macro']:.1f} bias {v['bias']:+.1f}" + (f" HD-this {q(v['hd_minus_this'])} n={v['hd_minus_this']['clusters']}" if k != HD else "") + f" -zero {q(v['minus_unfitted'])}")
        if "expansion_effect" in blk:
            print("  expansion", {k: q(v) for k, v in blk["expansion_effect"].items()})
    for pool, L in R["transfer_info"].items():
        for i in L[:1]:
            print(pool, {k: i[k] for k in ("rows", "abstained", "below20", "n_shared", "dropped", "n_cec")})
        print("  pfas steps", [i["pfas_steps"] for i in L], "membrane steps", [i["membrane_steps"] for i in L])
        for h in ("ions", "pfas", "cec"):
            print("  coverage", h, [round(i["conformal_eval"][h]["empirical_coverage_pct"], 1) for i in L], "half-width", [round(i["conformal_eval"][h]["mean_half_width_pp"], 1) for i in L])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
