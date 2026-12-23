"""One-off statistics quoted in the text. Prints only."""
import sys, warnings; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
from paper.figures import *
from paper.analysis import band, paired
from heatdraft.routing.router import RegimeRouter as RR
d = load_nature_dataset(validate=True); y = 100 * d.rejection_frac.to_numpy(float); d["R"] = y; d["ik"] = d.inchikey.str[:14]
o = run(d); r = o.rejection_pct.numpy()
print("ref bias", (r - y).mean(), "abstain", o.abstain.sum().item(), "MAE", np.abs(r - y).mean())
q = d.copy(); q["sigma_star_prior"] = 1.05; r1 = run(q).rejection_pct.numpy(); print("sigma 1.05 MAE", np.abs(r1 - y).mean(), "bias", (r1 - y).mean())
nn = (o.ledger["z_bar"].abs().numpy() < .1) & (d.membrane_class != "RO").to_numpy() & ~d.is_pfas.to_numpy(bool)
print("neutral NF: MAE full", np.abs(r - y)[nn].mean(), "narrow", np.abs(r1 - y)[nn].mean(), "bias", (r - y)[nn].mean(), (r1 - y)[nn].mean(), nn.sum())
e2 = SequentialMembraneEngine(LiteratureClosures(False), RR(learnable_sharpness=False), allow_negative_rejection=True).eval()
with torch.no_grad(): r2 = e2(dataframe_to_batch(d)).rejection_pct.numpy()
print("clip active rows", (np.abs(r2 - r) > .01).sum(), "neg pred", (r2 < 0).sum())
pk = o.ledger["z_bar"].abs().numpy(); print("partly ionised 0.1-0.9:", ((pk > .1) & (pk < .9)).sum())
t = template(d, "Bromoacetic acid", "NF270"); f = frame(t, pressure_pa=np.array([5e5, 40e5])); L = run(f).ledger; print("J LMH", L["J_w"].numpy() * 3.6e6, "J/k", (L["J_w"] / L["k_mt"]).numpy(), "Rint", L["R_int"].numpy())
z = np.load(RUN / "cv_reference_seed42.npz"); te = d.iloc[z["row"]].reset_index(drop=True)
# identical recorded inputs
P = {k: z["pred__" + k] for k in (REF, HD, HD0, XGB, XGBW, RF, ADD)}
TR = np.load(RUN / "tree_residual_reference.npz")
te["hd"] = P[HD]; g = []
for (ik, m), x in te.groupby(["ik", "membrane_name"]):
    s = [v for _, v in x.groupby("reference")]
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            for a in s[i].itertuples():
                for b in s[j].itertuples():
                    if abs(a.ph - b.ph) <= .1 and abs(np.log(a.pressure_pa / b.pressure_pa)) <= .1:
                        g.append((ik, m, abs(a.R - b.R), abs(a.hd - b.hd), (abs(a.hd - a.R) + abs(b.hd - b.R)) / 2, a.reference, b.reference))
g = pd.DataFrame(g, columns="ik m gap hdgap err r1 r2".split()); u = g.groupby(["ik", "m", "r1", "r2"]).mean(numeric_only=True).reset_index()
c = u.groupby(["ik", "m"]).mean(numeric_only=True)
print("near-identical: row pairs", len(g), "study pairs", len(u), "combos", len(c), "gap mean/median", u.gap.mean(), u.gap.median(), "half", u.gap.mean() / 2, "combo-mean half", c.gap.mean() / 2, "HD err same rows", u.err.mean(), c.err.mean(), "HD own diff", u.hdgap.mean())
b = band(z["y"]); lo = b == 0; print("<20: rows", lo.sum(), "studies", te.reference[lo].nunique(), "molecules", te.ik[lo].nunique(), "largest study share", te.reference[lo].value_counts(normalize=True).iloc[0])
for k, p in [*P.items(), ("tree0", TR["pred__TreeResidual_g0.0"]), ("tree45", TR["pred__TreeResidual_g0.45"])]:
    print(k, "bias", round((p - z["y"]).mean(), 1), "by predicted band (n, mean pred, mean obs, MAE)", [(int((band(p) == i).sum()), round(p[band(p) == i].mean()), round(z["y"][band(p) == i].mean()), round(np.abs(p - z["y"])[band(p) == i].mean(), 1)) for i in range(5)])
# ranking of membranes for one compound inside one held-out study
for prot in ("reference", "membrane_lomo"):
    z2 = np.load(RUN / f"cv_{prot}_seed42.npz"); z2 = dict(z2) | {k: v for k, v in np.load(RUN / f"tree_residual_{prot}.npz").items() if k.startswith("pred")}; t2 = d.iloc[z2["row"]].reset_index(drop=True); P2 = [*P, "TreeResidual_g0.0", "TreeResidual_g0.45"]; res = {k: [] for k in P2}; st = []
    for (ref, ik), x in t2.groupby(["reference", "ik"]):
        ix = x.index.to_numpy()
        for i in range(len(ix)):
            for j in range(i + 1, len(ix)):
                a, c_ = ix[i], ix[j]
                if t2.membrane_name[a] != t2.membrane_name[c_] and abs(t2.ph[a] - t2.ph[c_]) <= .3 and abs(z2["y"][a] - z2["y"][c_]) >= 10:
                    st.append(ref)
                    for k in P2: res[k].append(np.sign(z2["pred__" + k][a] - z2["pred__" + k][c_]) == np.sign(z2["y"][a] - z2["y"][c_]))
    print("ranking", prot, len(st), "pairs", len(set(st)), "studies", {k: round(100 * np.mean(v), 1) for k, v in res.items()})
    codes, u_ = pd.factorize(np.array(st)); pick = np.random.default_rng(0).integers(0, len(u_), (4000, len(u_)))
    ci = lambda a, b_: (lambda dd: (round(100 * dd.mean(), 1), *np.round(100 * np.percentile((lambda s_, c_: s_[pick].sum(1) / c_[pick].sum(1))(np.bincount(codes, dd), np.bincount(codes)), [2.5, 97.5]), 1)))(np.array(res[a], float) - np.array(res[b_], float))
    print("   rank diff CI", {f"HD-{k}": ci(HD, k) for k in (REF, XGB, RF, "TreeResidual_g0.45")}, "REF-tree", ci(REF, "TreeResidual_g0.45"), "REF-XGB", ci(REF, XGB))
    w = pd.DataFrame(res).assign(s=st); print("   study-averaged", (100 * w.groupby("s").mean()).mean().round(1).to_dict())
for p in ("membrane_lomo", "reference", "molecule"):
    a = np.load(RUN / f"tree_residual_{p}.npz"); h = np.load(RUN / f"cv_{p}_seed42.npz"); assert (a["row"] == h["row"]).all()
    s = d.reference.to_numpy()[h["row"]]; Y = h["y"]; bb = band(Y)
    for k in ("pred__TreeResidual_g0.0", "pred__TreeResidual_g0.45"):
        e = np.abs(a[k] - Y); q_ = paired(Y, h["pred__" + HD], a[k], s); l = Y < 20; ql = paired(Y[l], h["pred__" + HD][l], a[k][l], s[l])
        print(p, k, "MAE", e.mean().round(2), "macro", np.mean([e[bb == i].mean() for i in range(5)]).round(2), "bands", [e[bb == i].mean().round(1) for i in range(5)], "HD-this", {n: round(v, 2) for n, v in q_.items()}, "low", {n: round(v, 1) for n, v in ql.items()})
# seeds
import glob
for p in ("membrane_lomo", "reference", "molecule"):
    fs = [np.load(f) for f in sorted(glob.glob(str(RUN / f"cv_{p}_seed*.npz"))) if "abl" not in f]
    print("seeds", p, len(fs), {k: [round(np.abs(f["pred__" + k] - f["y"]).mean(), 2) for f in fs] for k in P}, "low", {k: [round(np.abs(f["pred__" + k] - f["y"])[f["y"] < 20].mean(), 1) for f in fs] for k in P})
# CEC feed concentration
from heatdraft.data.open_loaders import load_zenodo_2025_dataset
zz = load_zenodo_2025_dataset(); yz = 100 * zz.rejection_frac.to_numpy(float); a = run(zz).rejection_pct.numpy(); zz["feed_conc_mol_m3"] /= 1000; b_ = run(zz).rejection_pct.numpy(); print("CEC conc", np.abs(a - yz).mean(), np.abs(b_ - yz).mean(), np.abs(a - b_).max())

low = z["y"] < 20
for k, p in (("ref", P[REF]), ("HD", P[HD]), ("tree45", TR["pred__TreeResidual_g0.45"]), ("XGB", P[XGB]), ("RF", P[RF])):
    print("flagged <20", k, int((p < 20).sum()), "true", int(((p < 20) & low).sum()), "of", int(low.sum()))
s_ = d.reference.to_numpy()[z["row"]]
for k in (XGB, RF): print("reference minus", k, paired(z["y"], P[REF], P[k], s_))
rw = o.route_weights.numpy().argmax(1); pf = d.is_pfas.to_numpy(bool)
for i, n in enumerate(("R1", "R2", "R3", "R5", "R6", "R7")): print("route", n, int((rw == i).sum()), np.abs(r - y)[rw == i].mean().round(2), (r - y)[rw == i].mean().round(2))
