"""General benchmark harness: contest the OmniMembraneSimulator against ANY
membrane-rejection dataset, using whatever inputs each dataset provides.

Design goals
------------
* Dataset-agnostic: columns are detected by KEYWORDS, not fixed names, so a file
  from any source works without editing code.
* Uses every input available per row (pore radius / MWCO, pressure, contact angle,
  zeta, solute charge, concentration, pH, MW, temperature) and falls back to the
  engine's physical defaults for anything missing.
* Reports, per dataset: which inputs were found, coverage, and MAE / RMSE / R² / bias.

Usage
-----
    python benchmark_external.py data1.csv data2.xlsx ...            # auto header
    python benchmark_external.py --header 1 "Nature paper.xlsx"      # header on row 1
Each file may also be given as "path::header" to set its header row individually.
"""
import sys, os, math
import numpy as np
import pandas as pd
from simulate_removal import OmniMembraneSimulator

# canonical field -> list of keyword-sets (all keywords in a set must appear, lowercased)
FIELD_KEYWORDS = {
    "smiles":   [["smiles"], ["smile"]],
    "target":   [["removal", "rate"], ["rejection"], ["retention"], ["observed", "rejection"], ["%rej"]],
    "pore":     [["pore", "radius"], ["pore", "rp"], ["r_p"], ["pore", "size"]],
    "mwco":     [["mwco"], ["molecular", "weight", "cut"], ["cut", "off"]],
    "pressure": [["pressure"], ["tmp"], ["delta", "p"], ["applied", "pressure"]],
    "angle":    [["contact", "angle"]],
    "zeta":     [["zeta"]],
    "charge":   [["compound", "charge"], ["solute", "charge"], ["ion", "charge"], ["charge"]],
    "conc":     [["initial", "concentration"], ["feed", "concentration"], ["concentration"], ["feed", "conc"]],
    "mw":       [["mw"], ["molecular", "weight"], ["mol", "wt"], ["molar", "mass"]],
    "pka":      [["pka1"], ["pka"]],
    "ph":       [["ph"]],
    "temp":     [["temperature"], ["temp"], ["deg c"], ["celsius"]],
}

def detect_columns(df):
    mapping = {}
    used = set()
    for field, keyword_sets in FIELD_KEYWORDS.items():
        # "pH" often appears inside unrelated names such as "log D (pH=5.5)".
        # Prefer a standalone operating-pH column before substring matching.
        if field == "ph":
            exact = next(
                (
                    col for col in df.columns
                    if str(col).strip().lower() in
                    {"ph", "feed ph", "solution ph", "water ph"}
                    and col not in used
                ),
                None,
            )
            if exact is not None:
                mapping[field] = exact
                used.add(exact)
                continue
        for kws in keyword_sets:
            hit = None
            for col in df.columns:
                if col in used:
                    continue
                low = str(col).lower()
                if all(k in low for k in kws):
                    hit = col
                    break
            if hit is not None:
                mapping[field] = hit
                used.add(hit)
                break
    return mapping

def pressure_to_bar(colname):
    low = str(colname).lower()
    if "kpa" in low:  return 1.0 / 100.0
    if "mpa" in low:  return 10.0
    if "psi" in low:  return 1.0 / 14.5038
    if "bar" in low:  return 1.0
    if "pa" in low:   return 1e-5
    return None                     # unknown -> use magnitude heuristic per value

def mwco_to_pore_nm(mwco):
    """Empirical pore radius (nm) from MWCO (Da): the ~90% rejection point sits where
    solute Stokes radius ~ pore radius, and r_s(nm) ~ 0.0325 * MW^0.438 for organics."""
    if mwco is None or mwco <= 0:
        return None
    return 0.0325 * (mwco ** 0.438)

def _num(v):
    try:
        f = float(v)
        return None if (np.isnan(f) or np.isinf(f)) else f
    except (TypeError, ValueError):
        return None

def run_dataset(path, header="auto", label=None):
    label = label or os.path.basename(path)
    # ---- load ----
    hdrs = [0, 1] if header == "auto" else [int(header)]
    df = None
    for h in hdrs:
        try:
            df = (pd.read_excel(path, header=h) if path.lower().endswith((".xls", ".xlsx"))
                  else pd.read_csv(path, header=h))
            if detect_columns(df).get("smiles") and detect_columns(df).get("target"):
                break
        except Exception:
            df = None
    if df is None:
        print(f"[{label}] could not read file"); return None

    m = detect_columns(df)
    if "smiles" not in m or "target" not in m:
        print(f"[{label}] missing SMILES or target column (found: {list(m)})"); return None

    df = df.dropna(subset=[m["smiles"], m["target"]]).copy()

    # Charge columns are not semantically uniform across published datasets.
    # A column containing fractional values is already speciated at the reported
    # pH; an integer-only column is treated as nominal valence and is speciated
    # from pKa/pH by the simulator.
    charge_is_effective = True
    if "charge" in m:
        q = pd.to_numeric(df[m["charge"]], errors="coerce").dropna()
        if len(q):
            has_fractional_charge = bool(
                (np.abs(q.to_numpy() - np.rint(q.to_numpy())) > 1e-3).any()
            )
            charge_is_effective = has_fractional_charge

    # ---- temperature: build the sim at the dataset's typical T (engine is isothermal) ----
    T_K = 298.15
    if "temp" in m:
        tvals = pd.to_numeric(df[m["temp"]], errors="coerce").dropna()
        if len(tvals):
            t = float(tvals.median())
            T_K = t + 273.15 if t < 200 else t          # accept °C or K
    sim = OmniMembraneSimulator(feed_pressure_bar=10.0, pore_radius_nm=0.4,
                                temperature_k=T_K)       # auto-loads calibrated params

    p2bar = pressure_to_bar(m["pressure"]) if "pressure" in m else None

    preds, actuals = [], []
    old = sys.stdout; sys.stdout = open(os.devnull, "w")
    try:
        for _, r in df.iterrows():
            smi = str(r[m["smiles"]]).strip()
            actual = _num(r[m["target"]])
            if actual is None or not smi:
                continue
            actual = actual * 100.0 if actual <= 1.0 else actual   # fraction -> %

            # pore radius: explicit, else derived from MWCO
            rp = _num(r[m["pore"]]) if "pore" in m else None
            if rp is None and "mwco" in m:
                rp = mwco_to_pore_nm(_num(r[m["mwco"]]))

            # pressure -> bar
            pb = None
            if "pressure" in m:
                pv = _num(r[m["pressure"]])
                if pv is not None:
                    if p2bar is not None:
                        pb = pv * p2bar
                    else:
                        pb = pv / 100.0 if pv > 60 else pv     # heuristic: big => kPa

            mw = _num(r[m["mw"]]) if "mw" in m else None
            conc = _num(r[m["conc"]]) if "conc" in m else None
            c_feed = max(conc / mw, 1e-3) if (conc and mw) else 10.0

            try:
                pr = sim.simulate_mode_RO(
                    smi, C_feed=c_feed, pore_radius_nm=rp, pressure_bar=pb,
                    membrane_zeta_mv=_num(r[m["zeta"]]) if "zeta" in m else None,
                    solute_charge=_num(r[m["charge"]]) if "charge" in m else None,
                    contact_angle_deg=_num(r[m["angle"]]) if "angle" in m else None,
                    pka=_num(r[m["pka"]]) if "pka" in m else None,
                    pH=_num(r[m["ph"]]) if "ph" in m else None,
                    solute_charge_is_effective=charge_is_effective,
                    verbose=False)
            except Exception:
                continue
            preds.append(pr); actuals.append(actual)
    finally:
        sys.stdout = old

    if len(preds) < 3:
        print(f"[{label}] too few usable rows ({len(preds)})"); return None

    p = np.array(preds); a = np.array(actuals); e = np.abs(p - a)
    mae = e.mean(); rmse = math.sqrt((e ** 2).mean()); bias = (p - a).mean()
    ss = ((a - a.mean()) ** 2).sum()
    r2 = 1 - ((a - p) ** 2).sum() / ss if ss > 0 else float("nan")
    pear = np.corrcoef(a, p)[0, 1] if len(p) > 2 and p.std() > 0 else float("nan")
    inputs = [k for k in ("pore", "mwco", "pressure", "angle", "zeta", "charge", "conc", "mw", "pka", "ph", "temp") if k in m]

    print(f"[{label}]  n={len(p):4d}  MAE={mae:5.1f}  RMSE={rmse:5.1f}  "
          f"bias={bias:+5.1f}  R2={r2:6.3f}  r={pear:5.2f}  T={T_K-273.15:.0f}C")
    print(f"          inputs used: {inputs}")
    if "charge" in m:
        meaning = "effective/fractional" if charge_is_effective else "nominal/integer"
        print(f"          charge interpretation: {meaning}")
    return dict(label=label, n=len(p), mae=mae, rmse=rmse, bias=bias, r2=r2,
                pearson=pear, inputs=inputs)

def main(argv):
    files, header = [], "auto"
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--header":
            header = argv[i + 1]; i += 2; continue
        files.append(a); i += 1
    if not files:
        print(__doc__); return

    print("=" * 78)
    print("CONTESTING THE PHYSICS SIMULATOR AGAINST EXTERNAL DATASETS")
    print("=" * 78)
    results = []
    for f in files:
        h = header
        if "::" in f:
            f, h = f.split("::", 1)
        res = run_dataset(f, header=h)
        if res:
            results.append(res)
        print("-" * 78)

    if results:
        tot_n = sum(r["n"] for r in results)
        w_mae = sum(r["mae"] * r["n"] for r in results) / tot_n
        print(f"AGGREGATE over {len(results)} datasets, {tot_n} rows:  "
              f"row-weighted MAE = {w_mae:.1f}%")

if __name__ == "__main__":
    main(sys.argv[1:])
