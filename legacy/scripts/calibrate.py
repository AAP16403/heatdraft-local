"""Fit the engine's learnable parameters to measured rejection data.

The physics relations in OmniMembraneSimulator are wired with ~14 small
dimensionless coefficients (self.p).  Their defaults reproduce the original
hand-tuned engine; this script fits them to the Nature dataset by minimising
per-row rejection error, using each row's ACTUAL membrane / operating point.

Design notes
------------
* Molecular descriptors (the slow RDKit 3D embedding) are cached ONCE, so each
  of the thousands of optimiser evaluations is cheap arithmetic only.
* A molecule-disjoint train/validation split guards against overfitting the
  coefficients to memorised molecules.
* A low-resolution quadrature (n_quad) is used during the search for speed; the
  final parameters are re-scored at full resolution.
"""
import os, sys, json, time
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from simulate_removal import OmniMembraneSimulator

COL = {
    'smiles': 'SMILES', 'mw': 'Compound Mw (g/mol)', 'charge': 'Compound charge',
    'rp': 'MB pore radius rp (nm)', 'zeta': 'MB zeta potential (mV)',
    'press': 'Pressure (kPa)', 'conc': 'Initial concentration of compound (mg/L)',
    'target': 'Removal rate (%)',
}

# name -> (lower, upper) bounds; order defines the parameter vector
BOUNDS = {
    "pore_scale":   (0.70, 2.60),
    "steric_exp":   (1.00, 3.00),
    "align_gain":   (0.00, 4.00),
    "hydration_k":  (0.00, 0.20),
    "eps_pore":     (10.0, 80.0),
    "dipole_amp":   (0.00, 2.00),
    "dipole_slope": (0.30, 4.00),
    "donnan_scale": (0.10, 3.00),
    "tortuosity":   (1.00, 6.00),
    "dm_factor":    (0.001, 0.20),
    "km_base":      (1e-4, 0.02),
    "km_logp":      (0.00, 1.50),
    "hbond_k":      (0.00, 0.60),
    "reject_gain":  (0.30, 1.50),
    # second-wave learnable coefficients
    "aspect_gain":  (1.00, 8.00),
    "creep_k":      (0.02, 1.00),
    "entangle_gap": (0.20, 0.50),
    "entangle_exp": (2.00, 12.0),
    "swell_a":      (0.20, 0.80),
    "swell_b":      (0.00, 0.40),
    "zeta_charge_scale": (0.05, 2.00),
    # hydrophobic permeation bypass
    "hydro_gain":   (0.00, 5.00),
    "hydro_logp":   (0.30, 3.00),
    "hydro_size":   (0.30, 0.80),
    # pore size distribution and NF-specific physics
    "psd_sigma_p":    (0.00, 0.40),   # log-normal PSD breadth; 0=off, 0.25=broad NF
    "nf_hydro_scale": (1.00, 4.00),   # NF hydrophobic permeability amplifier
}
NAMES = list(BOUNDS.keys())


def _num(v, d=None):
    try:
        f = float(v)
        return d if np.isnan(f) else f
    except (TypeError, ValueError):
        return d


def load_rows():
    df = pd.read_excel('Nature paper.xlsx', header=1)
    df = df.dropna(subset=[COL['smiles'], COL['target']]).copy()
    rows = []
    for _, r in df.iterrows():
        actual = _num(r[COL['target']])
        if actual is None:
            continue
        mw = _num(r.get(COL['mw']), 200.0) or 200.0
        conc = _num(r.get(COL['conc']), 10.0) or 10.0
        press = _num(r.get(COL['press']))
        rows.append({
            'smiles': str(r[COL['smiles']]),
            'actual': actual,
            'c_feed': max(conc / mw, 1e-3),
            'rp': _num(r.get(COL['rp'])),
            'press_bar': (press / 100.0) if press else None,
            'zeta': _num(r.get(COL['zeta'])),
            'charge': _num(r.get(COL['charge'])),
        })
    return rows


def main():
    t0 = time.time()
    rows = load_rows()
    print(f"Loaded {len(rows)} rows")

    sim = OmniMembraneSimulator(feed_pressure_bar=10.0, pore_radius_nm=0.4,
                                learnable_params={}, n_quad=12)

    # --- cache descriptors once (the expensive step) ---
    uniq = sorted({r['smiles'] for r in rows})
    print(f"Caching descriptors for {len(uniq)} unique molecules ...")
    good = set()
    for smi in uniq:
        try:
            sim.estimate_molecule(smi)
            good.add(smi)
        except Exception:
            pass
    rows = [r for r in rows if r['smiles'] in good]
    print(f"  usable rows: {len(rows)}  ({time.time()-t0:.0f}s)")

    # --- molecule-disjoint train / validation split ---
    rng = np.random.default_rng(42)
    mols = np.array(sorted(good))
    rng.shuffle(mols)
    n_val = max(1, int(0.25 * len(mols)))
    val_mols = set(mols[:n_val].tolist())
    train = [r for r in rows if r['smiles'] not in val_mols]
    val = [r for r in rows if r['smiles'] in val_mols]
    print(f"Split: {len(train)} train rows / {len(val)} val rows "
          f"({len(mols)-n_val}/{n_val} molecules)")

    a_tr = np.array([r['actual'] for r in train])
    a_va = np.array([r['actual'] for r in val])

    def predict(subset):
        out = np.empty(len(subset))
        for i, r in enumerate(subset):
            try:
                out[i] = sim.simulate_mode_RO(
                    r['smiles'], C_feed=r['c_feed'], pore_radius_nm=r['rp'],
                    pressure_bar=r['press_bar'], membrane_zeta_mv=r['zeta'],
                    solute_charge=r['charge'], verbose=False)
            except Exception:
                out[i] = 100.0
        return out

    def metrics(subset, actual):
        p = predict(subset)
        e = np.abs(p - actual)
        r2 = 1 - ((actual - p) ** 2).sum() / ((actual - actual.mean()) ** 2).sum()
        return e.mean(), np.sqrt((e ** 2).mean()), (p - actual).mean(), r2

    def objective(vec):
        sim.set_params(dict(zip(NAMES, vec)))
        p = predict(train)
        e = np.abs(p - a_tr)
        # Huber-ish: MAE core, light quadratic tail, keeps the fit robust
        return float(np.mean(np.where(e < 25, e, 25 + 0.3 * (e - 25))))

    # --- baseline (default parameters) ---
    sim.set_params(dict(OmniMembraneSimulator.DEFAULT_PARAMS))
    base_tr = metrics(train, a_tr)
    base_va = metrics(val, a_va)
    print("\nBASELINE (default params)")
    print(f"  train MAE={base_tr[0]:5.2f} RMSE={base_tr[1]:5.2f} bias={base_tr[2]:+6.2f} R2={base_tr[3]:6.3f}")
    print(f"  val   MAE={base_va[0]:5.2f} RMSE={base_va[1]:5.2f} bias={base_va[2]:+6.2f} R2={base_va[3]:6.3f}")

    # --- global search then local polish ---
    print("\nOptimising (differential evolution) ...", flush=True)
    bounds = [BOUNDS[n] for n in NAMES]
    x0 = np.array([OmniMembraneSimulator.DEFAULT_PARAMS[n] for n in NAMES])
    _it = {'n': 0}

    def _cb(xk, convergence=None):
        _it['n'] += 1
        print(f"  DE iter {_it['n']:2d}  best obj={objective(xk):6.3f}  "
              f"({time.time()-t0:.0f}s)", flush=True)

    de = differential_evolution(
        objective, bounds, seed=1, maxiter=12, popsize=8, tol=1e-3,
        mutation=(0.5, 1.0), recombination=0.7, polish=False,
        init='sobol', x0=x0, callback=_cb, disp=False)
    print(f"  DE done: obj={de.fun:.3f}  ({time.time()-t0:.0f}s)", flush=True)

    print("Polishing (Nelder-Mead) ...", flush=True)
    nm = minimize(objective, de.x, method='Nelder-Mead',
                  options={'maxiter': 300, 'xatol': 2e-3, 'fatol': 2e-3})
    best = nm.x if nm.fun < de.fun else de.x
    best_params = dict(zip(NAMES, [float(v) for v in best]))

    # --- final scoring at full quadrature resolution ---
    sim.n_quad = 32
    sim.set_params(best_params)
    fit_tr = metrics(train, a_tr)
    fit_va = metrics(val, a_va)

    print("\nCALIBRATED (fitted params, n_quad=32)")
    print(f"  train MAE={fit_tr[0]:5.2f} RMSE={fit_tr[1]:5.2f} bias={fit_tr[2]:+6.2f} R2={fit_tr[3]:6.3f}")
    print(f"  val   MAE={fit_va[0]:5.2f} RMSE={fit_va[1]:5.2f} bias={fit_va[2]:+6.2f} R2={fit_va[3]:6.3f}")
    print("\n--- fitted parameters ---")
    for n in NAMES:
        print(f"  {n:14s} {OmniMembraneSimulator.DEFAULT_PARAMS[n]:8.4g}  ->  {best_params[n]:8.4g}")

    payload = {
        "params": best_params,
        "metrics": {
            "baseline": {"train": base_tr, "val": base_va},
            "calibrated": {"train": fit_tr, "val": fit_va},
        },
        "n_train": len(train), "n_val": len(val),
        "seconds": round(time.time() - t0, 1),
    }
    with open("calibrated_params.json", "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nSaved -> calibrated_params.json  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
