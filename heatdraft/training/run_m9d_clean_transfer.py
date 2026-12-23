"""M9d: transfer test (ions, PFAS, CECs) repeated after two corrections to the training pool.

A coverage audit after M9/M9b found that
  1. 119 rows of the Wang et al. compilation carry wrong structures, 102 of them perfluorinated acids
     written as non-fluorinated hypofluorites (e.g. perfluorohexanoate as CCCCCC(=O)OF);
  2. publications withheld from the Tomsovic et al. compilation reappear in the pool, because Wang et al.
     cite by title and Tomsovic et al. by author and year, and some measurements are reported twice.
Here the structures are repaired, the shared publications are dropped from the pool, and pool rows that repeat a
test row (same compound, membrane, pH, pressure and divalent cations, rejection within 0.1 pp) are dropped too.

Usage: python -X utf8 -m heatdraft.training.run_m9d_clean_transfer {base|expanded}
"""
from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

from heatdraft.data import chemistry
from heatdraft.training import run_m9c_paired_oof as c
from heatdraft.training.run_m9_coupled_tree_v24 import _physical_audit_v24
from heatdraft.training.run_m9c_tree_residual import tree_residual
from heatdraft.training.zone_trainer import calibrate_zone_conformal, evaluate_zone_conformal

OUT = c.ROOT / "runs" / "m9d_clean_transfer"
SEEDS = (42, 1042, 2042, 3042, 4042)
_acid = lambda n: "O=C(O)" + "C(F)(F)" * n + "F"
_sulf = lambda n: "O=S(=O)(O)" + "C(F)(F)" * n + "F"
REPAIRS = {
    "pfoa": _acid(7), "perfluorohexanoate": _acid(5), "perfluorononanoate": _acid(8), "perfluorodecanoate": _acid(9),
    "perfluorobutane sulfonate": _sulf(4), "perfluorohexane sulfonate": _sulf(6),
    "antipyrine": "Cc1cc(=O)n(-c2ccccc2)n1C", "diphenylaminosulfonic acid": "O=S(=O)(O)c1ccc(Nc2ccccc2)cc1",
    "n-nitrosomethylethylamine": "CCN(C)N=O",
}
# Wang et al. titles that are withheld Tomsovic et al. studies (Soriano 2019; Zhao 2016)
SHARED = ("Selection of High Flux Membrane for the Effective Removal of ShortChain Perfluorocarboxylic Acids",
          "Perfluorooctane sulfonate removal by nanofiltration membrane the role of calcium ions")


def _key(f: pd.DataFrame) -> pd.Series:
    k = f["inchikey"].astype(str)
    return k.where(k.str.startswith("ION"), k.str[:14])


def drop_repeats(pool: pd.DataFrame, tests: list[pd.DataFrame]) -> tuple[pd.DataFrame, int]:
    t = pd.concat(tests, ignore_index=True)
    groups = {k: g for k, g in t.groupby([_key(t), "membrane_name"])}
    pk, bad = _key(pool).to_numpy(), np.zeros(len(pool), dtype=bool)
    for i, r in enumerate(pool.itertuples()):
        g = groups.get((pk[i], r.membrane_name))
        if g is None:
            continue
        near = lambda col, v, tol: (g[col] - v).abs().le(tol) | (g[col].isna() & pd.isna(v))
        bad[i] = bool((near("rejection_frac", r.rejection_frac, 0.001) & near("ph", r.ph, 0.1)
                       & near("pressure_pa", r.pressure_pa, 0.02 * (r.pressure_pa if r.pressure_pa == r.pressure_pa else 1))
                       & near("divalent_cation_mol_m3", r.divalent_cation_mol_m3, 0.02)).any())
    return pool[~bad].reset_index(drop=True), int(bad.sum())


def load() -> dict:
    chemistry.VERIFIED_SMILES_REPAIRS.update(REPAIRS)
    ion = c._ions_to_canonical_frame
    trocs = c.load_unified_troc_corpus()
    pfas = c.load_pfas_external_dataset(uncensored_only=True, verify_sha256=True, validate=True)
    pf_tr, pf_ho = c._ref_disjoint_split(pfas, holdout_frac=0.30, seed=42)
    io_tr, io_ho = c._ref_disjoint_split(ion(c.load_est_inorg_ions_dataset()), holdout_frac=0.30, seed=42)
    ss, zen = ion(c.load_est_single_salt_dataset()), c.load_zenodo_2025_dataset()
    ref = lambda f: f["reference"].map(lambda r: c._norm_ref(r).lower())
    ss = ss[~ref(ss).isin(set(ref(io_tr)) | set(ref(io_ho)))].reset_index(drop=True)
    addon, _ = c.load_expanded_aqueous_training_addon(exclude_refs=set(ref(io_ho)) | set(ref(pf_ho)) | set(ref(zen)))
    shared = {c._norm_ref(s).lower() for s in SHARED}
    n_shared = int(ref(trocs).isin(shared).sum())
    parts = {"trocs": trocs[~ref(trocs).isin(shared)].reset_index(drop=True), "pfas": pf_tr, "ions": io_tr, "salts": ss, "addon": addon}
    tests, dropped = {"ions": io_ho, "pfas": pf_ho, "cec": zen}, {}
    for k in parts:
        parts[k], dropped[k] = drop_repeats(parts[k], list(tests.values()))
    print("shared-publication rows dropped", n_shared, "| repeated rows dropped", dropped,
          "| hypofluorites left", int(parts["trocs"]["smiles"].str.contains("OF", regex=False).sum()), flush=True)
    return {"parts": parts, "tests": tests, "n_shared": n_shared, "dropped": dropped}


def main(pool: str) -> None:
    warnings.filterwarnings("ignore")
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    t0, D = time.time(), load()
    use = ["trocs", "pfas", "ions", "salts"] + (["addon"] if pool == "expanded" else [])
    d_tr, evals = pd.concat([D["parts"][k] for k in use], ignore_index=True), D["tests"]
    eng = c.SequentialMembraneEngine(c.LiteratureClosures(False), c.RegimeRouter(learnable_sharpness=False))
    r_tr, ab_tr, _ = c._pred(eng, None, d_tr)
    fit, r_fit = d_tr[~ab_tr].reset_index(drop=True), r_tr[~ab_tr].astype(np.float64)
    y_tr = 100.0 * d_tr["rejection_frac"].to_numpy(dtype=np.float64)
    info = dict(pool=pool, rows=len(d_tr), abstained=int(ab_tr.sum()), below20=int((y_tr < 20).sum()), n_shared=D["n_shared"], dropped=D["dropped"])
    print(info, flush=True)
    out, ref_pred = {}, {}
    for k, te in evals.items():
        p, ab, zn = c._pred(eng, None, te)
        ref_pred[k] = p.astype(np.float64)
        out |= {f"{k}__abstain": ab, f"{k}__zone": zn, f"{k}__y": 100.0 * te["rejection_frac"].to_numpy(dtype=np.float64),
                f"{k}__reference": te["reference"].map(lambda r: c._norm_ref(r).lower()).to_numpy(dtype=str),
                f"{k}__inchikey": te["inchikey"].astype(str).to_numpy(dtype=str),
                f"{k}__pred__Pure_Physics": ref_pred[k], f"{k}__pred__ZeroCorrection": c.zero_correction(te)}
        cls = {"ions": "ions", "pfas": "pfas", "cec": "trocs"}[k]
        out[f"{k}__pred__Constant_Median"] = np.full(len(te), 100.0 * float(D["parts"][cls]["rejection_frac"].median()))
    o, _ = c.fit_heatdraft(d_tr, evals, gamma=0.0, macro=0.35, val_col="reference", seed=42)
    for k in evals:
        out[f"{k}__pred__V24_Coupled_Ens_g0.0"] = o[k]["rejection_pct"]
    for sd in SEEDS:
        o, mem = c.fit_heatdraft(d_tr, evals, gamma=0.45, macro=0.45, val_col="reference", seed=sd)
        info[f"pfas_steps_{sd}"] = [sum(r.eta_pfas > 0 for r in m.rounds_) for m in mem]
        base = c.baselines(d_tr, evals, sd, with_mlp=True)
        for k, te in evals.items():
            tag = f"{k}__pred__" if sd == 42 else f"{k}__seed{sd}__"
            out[tag + "V24_Coupled_Ens_g0.45"] = o[k]["rejection_pct"]
            for g in (0.0, 0.45):
                out[tag + f"TreeResidual_g{g}"] = tree_residual(fit, te, r_fit, ref_pred[k], sd, g)
            for name, res in base.items():
                out[tag + name] = res[k]
        if sd == 42:
            from heatdraft.data.loaders import load_nature_dataset
            info["physical_audit"] = _physical_audit_v24(load_nature_dataset(validate=True), mem)
        mae = {k: round(float(np.abs(o[k]["rejection_pct"] - out[f"{k}__y"])[~out[f"{k}__abstain"]].mean()), 2) for k in evals}
        print("seed", sd, mae, info[f"pfas_steps_{sd}"], f"{time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(OUT / f"{pool}.npz", **out)
    # nominal 80% intervals, publications withheld within each source
    pairs = [c._ref_disjoint_split(D["parts"][k], holdout_frac=0.18, seed=43) for k in use]
    f_, cal = (pd.concat([p[i] for p in pairs], ignore_index=True) for i in (0, 1))
    o, _ = c.fit_heatdraft(f_, {"cal": cal, **evals}, gamma=0.45, macro=0.45, val_col="reference", seed=42)
    yc = 100.0 * cal["rejection_frac"].to_numpy(dtype=np.float64)
    v = ~o["cal"]["abstain"] & np.isfinite(yc)
    conf = calibrate_zone_conformal(yc[v], o["cal"]["rejection_pct"][v], o["cal"]["zone_id"][v], alpha=0.20)
    info["conformal_80pct"], info["conformal_eval_80pct"] = conf, {}
    for k in evals:
        v = ~o[k]["abstain"] & np.isfinite(out[f"{k}__y"])
        info["conformal_eval_80pct"][k] = evaluate_zone_conformal(out[f"{k}__y"][v], o[k]["rejection_pct"][v], o[k]["zone_id"][v], conf)
    (OUT / f"{pool}.json").write_text(json.dumps(info, indent=2, default=float), encoding="utf-8")
    print("conformal", {k: (q["empirical_coverage_pct"], q["mean_half_width_pp"]) for k, q in info["conformal_eval_80pct"].items()}, flush=True)
    for k in evals:
        m = ~out[f"{k}__abstain"]
        for name in sorted(n for n in out if n.startswith(f"{k}__pred__")):
            print(f"  {name:44s} n={m.sum()} {np.abs(out[name][m] - out[f'{k}__y'][m]).mean():.2f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
