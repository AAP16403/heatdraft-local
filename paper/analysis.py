"""Paired comparisons and descriptive statistics behind the manuscript (reads runs/, writes paper/analysis.json)."""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
RUN = ROOT / "runs" / "m9c_paired_oof"
TRANSFER = ROOT / "runs" / "m9d_clean_transfer"  # test 4 on the corrected training pools
HD, REF = "V24_Coupled_Ens_g0.45", "Pure_Physics"
EDGES = [0, 20, 40, 60, 80, 100.0001]


def band(y):
    return np.clip(np.searchsorted(EDGES, y, side="right") - 1, 0, 4)


def macro(e, b):
    return float(np.mean([e[b == k].mean() for k in range(5) if (b == k).any()]))


def paired(y, pa, pb, groups, n=4000, seed=0):
    """Cluster-bootstrap CI for MAE(a) - MAE(b); negative favours a."""
    d = np.abs(pa - y) - np.abs(pb - y)
    codes, uniq = pd.factorize(groups)
    s, c = np.bincount(codes, d), np.bincount(codes)
    pick = np.random.default_rng(seed).integers(0, len(uniq), (n, len(uniq)))
    boot = s[pick].sum(1) / c[pick].sum(1)
    return dict(diff=float(d.mean()), lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5)),
                clusters=len(uniq))


def preds(z, prefix="pred__"):
    return {k[len(prefix):]: z[k] for k in z.files if k.startswith(prefix)}


def cv_block(z, d, extra=None):
    y, P, row = z["y"], preds(z), z["row"]
    if extra is not None:
        assert (extra["row"] == row).all()
        P.update(preds(extra))
    b = band(y)
    studies = d.reference.to_numpy()[row]
    mols = d.inchikey.str[:14].to_numpy()[row]
    out = {}
    for k, p in P.items():
        e = np.abs(p - y)
        r = dict(mae=float(e.mean()), macro=macro(e, b), bias=float((p - y).mean()),
                 bands=[float(e[b == i].mean()) for i in range(5)],
                 band_bias=[float((p - y)[b == i].mean()) for i in range(5)],
                 r2=float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
        if k != HD:
            r["hd_minus_this_by_study"] = paired(y, P[HD], p, studies)
            r["hd_minus_this_by_molecule"] = paired(y, P[HD], p, mols)
            low = y < 20
            r["low_band_by_study"] = paired(y[low], P[HD][low], p[low], studies[low])
        out[k] = r
    return out


def main():
    from heatdraft.data.loaders import load_nature_dataset
    d = load_nature_dataset(validate=True)
    res = {"cv": {}, "ablations": {}, "holdout": {}, "seeds": {}}
    for f in sorted(RUN.glob("cv_*.npz")):
        z = np.load(f, allow_pickle=False)
        tag = f.stem[3:]
        tree = RUN / f"tree_residual_{tag.split('_seed')[0]}.npz"
        blk = cv_block(z, d, np.load(tree) if tag.endswith("_seed42") and tree.exists() else None)
        if tag.endswith("_ablations"):
            res["ablations"][tag.replace("_seed42_ablations", "")] = blk
        elif tag.endswith("_seed42"):
            res["cv"][tag.replace("_seed42", "")] = blk
        else:
            res["seeds"][tag] = {k: dict(mae=v["mae"], macro=v["macro"]) for k, v in blk.items()}
    H = {}
    for pool in ("base", "expanded"):
        f = TRANSFER / f"{pool}.npz"
        if f.exists():
            H[pool] = np.load(f, allow_pickle=False)
    for pool, z in H.items():
        for h in ("ions", "pfas", "cec"):
            m = ~z[f"{h}__abstain"]
            y, P = z[f"{h}__y"][m], {k: v[m] for k, v in preds(z, f"{h}__pred__").items()}
            ref, ik = z[f"{h}__reference"][m], np.array([s if s.startswith("ION") else s[:14] for s in z[f"{h}__inchikey"][m]])
            b, blk = band(y), {}
            g = ref if h != "cec" else ik
            P["Constant_Median_oracle"] = np.full(len(y), np.median(y))
            for k, p in P.items():
                e = np.abs(p - y)
                blk[k] = dict(n=len(y), mae=float(e.mean()), macro=macro(e, b), bias=float((p - y).mean()))
                if k != HD:
                    blk[k]["hd_minus_this"] = paired(y, P[HD], p, g)
            res["holdout"].setdefault(h, {})[pool] = blk
    if len(H) == 2:
        for h in ("ions", "pfas", "cec"):
            m = ~H["base"][f"{h}__abstain"]
            y = H["base"][f"{h}__y"][m]
            ref = H["base"][f"{h}__reference" if h != "cec" else f"{h}__inchikey"][m]
            res["holdout"][h]["expansion_effect"] = {
                k: paired(y, H["expanded"][f"{h}__pred__{k}"][m], H["base"][f"{h}__pred__{k}"][m], ref)
                for k in preds(H["base"], f"{h}__pred__")}
    # between-study spread for the same molecule on the same membrane label
    d["R"], d["ik"] = 100 * d.rejection_frac, d.inchikey.str[:14]
    sp = []
    for (ik, mem), x in d.groupby(["ik", "membrane_name"]):
        s = x.groupby("reference").agg(R=("R", "mean"), ph=("ph", "mean"), p=("pressure_pa", "mean"))
        for i in range(len(s)):
            for j in range(i + 1, len(s)):
                a, c = s.iloc[i], s.iloc[j]
                sp.append((x.compound_name.iloc[0], mem, abs(a.R - c.R), abs(a.ph - c.ph), abs(np.log2(a.p / c.p)), min(a.R, c.R)))
    sp = pd.DataFrame(sp, columns="compound membrane gap dph dlogp low".split())
    near = sp[(sp.dph <= 1) & (sp.dlogp <= 1)]
    res["between_study"] = {k: dict(pairs=len(x), combos=int(x.groupby(["compound", "membrane"]).ngroups),
                                    median=float(x.gap.median()), mean=float(x.gap.mean()), p90=float(x.gap.quantile(.9)),
                                    over20=float((x.gap > 20).mean())) for k, x in (("all", sp), ("matched", near))}
    sp.to_csv(RUN / "between_study_pairs.csv", index=False)
    (ROOT / "paper" / "analysis.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for sec in ("cv", "ablations"):
        for p, blk in res[sec].items():
            print("==", sec, p)
            for k, v in blk.items():
                q = v.get("hd_minus_this_by_study"); l = v.get("low_band_by_study")
                print(f"  {k:26s} MAE {v['mae']:.2f} macro {v['macro']:.2f} bias {v['bias']:+.2f}" + (
                    f" | HD-this {q['diff']:+.2f} [{q['lo']:+.2f},{q['hi']:+.2f}] | <20 {l['diff']:+.1f} [{l['lo']:+.1f},{l['hi']:+.1f}]" if q else ""))
    for h, blk in res["holdout"].items():
        for pool in blk:
            print("==", h, pool)
            for k, v in blk[pool].items():
                q = v.get("hd_minus_this", v)
                print(f"  {k:26s} " + (f"MAE {v['mae']:.2f} macro {v['macro']:.2f} " if "mae" in v else "") + (f"[{q['diff']:+.2f} {q['lo']:+.2f},{q['hi']:+.2f}] n={q['clusters']}" if "diff" in q else ""))
    print(json.dumps(res["between_study"], indent=1)); print(json.dumps(res["seeds"]))


if __name__ == "__main__":
    main()
