"""Head-to-head benchmark: hardcoded vs. per-row vs. FULL-dataset physics.

The same OmniMembraneSimulator is run three ways over every dataset row:
  (A) FIXED    - one hardcoded membrane/operating point for every molecule.
  (B) PER-ROW  - pore radius, pressure, zeta, charge from the dataset.
  (C) FULL     - ALL available dataset columns passed (pKa, pH, contact angle,
                 membrane charge density, diffusion coeff, Stokes radius, log D,
                 projections, MWCO, roughness, time, XDLVO, Abraham params, etc.)
This isolates how much accuracy each layer of data extraction adds.
"""
import sys, os
import numpy as np
import pandas as pd
from simulate_removal import OmniMembraneSimulator

COL = {
    'smiles': 'SMILES',
    'mw':     'Compound Mw (g/mol)',
    'charge': 'Compound charge',
    'rp':     'MB pore radius rp (nm)',
    'zeta':   'MB zeta potential (mV)',
    'press':  'Pressure (kPa)',
    'conc':   'Initial concentration of compound (mg/L)',
    'target': 'Removal rate (%)',
    # --- NEW columns ---
    'pka':    'pKa1 ',
    'pH':     'pH',
    'contact_angle': 'MB contact angle (°)',
    'charge_density': 'MB volume charge density, δm (mol·m-3)',
    'stokes_r': 'Compound stokes radius rs (nm)',
    'diffusion': 'Diffusion coefficient (cm2·s-1)',
    'density':   'Density (g·cm-3)',
    'log_d_55':  'log D (pH=5.5)',
    'log_d_74':  'log D (pH=7.4)',
    'min_proj':  'Min projection (Å)',
    'max_proj':  'Max projection (Å)',
    'mwco':      'MB MWCO (Da)',
    'roughness': 'RMS\u2009roughness\u2009(nm)',
    'delta_gs':  '∆Gs-m (J·m-2)',
    'gamma_s':   'Surface tension γs (dyne·cm-1) ',
    'gamma_m':   'MB surface energy, γm (J·m-2)',
    'time':      'Measurement time (min)',
    'E': 'E', 'S': 'S', 'A': 'A', 'B': 'B', 'V': 'V',
    'ws': 'WS (mg/L)',
}


def _num(v, default=None):
    try:
        f = float(v)
        return default if np.isnan(f) else f
    except (TypeError, ValueError):
        return default


def run():
    df = pd.read_excel('Nature paper.xlsx', header=1)
    df = df.dropna(subset=[COL['smiles'], COL['target']]).copy()
    print(f"Rows with SMILES + target: {len(df)}")

    sim = OmniMembraneSimulator(feed_pressure_bar=10.0, pore_radius_nm=0.4)

    rows = []
    old = sys.stdout
    sys.stdout = open(os.devnull, 'w')
    try:
        for _, r in df.iterrows():
            smi = str(r[COL['smiles']])
            actual = _num(r[COL['target']])
            if actual is None:
                continue
            mw = _num(r.get(COL['mw']), 200.0)
            conc = _num(r.get(COL['conc']), 10.0) or 10.0
            c_feed = max(conc / mw, 1e-3)                  # mg/L -> mol/m3

            # (A) FIXED - hardcoded defaults
            try:
                pred_fixed = sim.simulate_mode_RO(smi, C_feed=10.0)
            except Exception:
                continue

            # (B) PER-ROW - basic dataset extraction (original)
            try:
                pred_row = sim.simulate_mode_RO(
                    smi,
                    C_feed=c_feed,
                    pore_radius_nm=_num(r.get(COL['rp'])),
                    pressure_bar=(_num(r.get(COL['press'])) / 100.0
                                  if _num(r.get(COL['press'])) else None),
                    membrane_zeta_mv=_num(r.get(COL['zeta'])),
                    solute_charge=_num(r.get(COL['charge'])),
                )
            except Exception:
                pred_row = pred_fixed

            # (C) FULL - every available dataset column wired in
            try:
                # Convert diffusion coefficient from cm2/s to m2/s
                diff_cm2s = _num(r.get(COL['diffusion']))
                diff_m2s = diff_cm2s * 1e-4 if diff_cm2s and diff_cm2s > 0 else None

                # Convert projections from Å to nm
                min_proj_A = _num(r.get(COL['min_proj']))
                max_proj_A = _num(r.get(COL['max_proj']))
                min_proj_nm = min_proj_A / 10.0 if min_proj_A else None
                max_proj_nm = max_proj_A / 10.0 if max_proj_A else None

                pred_full = sim.simulate_mode_RO(
                    smi,
                    C_feed=c_feed,
                    pore_radius_nm=_num(r.get(COL['rp'])),
                    pressure_bar=(_num(r.get(COL['press'])) / 100.0
                                  if _num(r.get(COL['press'])) else None),
                    membrane_zeta_mv=_num(r.get(COL['zeta'])),
                    solute_charge=_num(r.get(COL['charge'])),
                    contact_angle_deg=_num(r.get(COL['contact_angle'])),
                    pka=_num(r.get(COL['pka'])),
                    pH=_num(r.get(COL['pH'])),
                    # --- NEW dataset-extracted overrides ---
                    membrane_charge_density_molm3=_num(r.get(COL['charge_density'])),
                    stokes_radius_nm=_num(r.get(COL['stokes_r'])),
                    diffusion_coeff_m2s=diff_m2s,
                    solute_density_gcm3=_num(r.get(COL['density'])),
                    log_d_55=_num(r.get(COL['log_d_55'])),
                    log_d_74=_num(r.get(COL['log_d_74'])),
                    min_projection_nm=min_proj_nm,
                    max_projection_nm=max_proj_nm,
                    mwco_da=_num(r.get(COL['mwco'])),
                    rms_roughness_nm=_num(r.get(COL['roughness'])),
                    delta_gs_m=_num(r.get(COL['delta_gs'])),
                    surface_tension_solute=_num(r.get(COL['gamma_s'])),
                    surface_energy_membrane=_num(r.get(COL['gamma_m'])),
                    measurement_time_min=_num(r.get(COL['time'])),
                    abraham_E=_num(r.get(COL['E'])),
                    abraham_S=_num(r.get(COL['S'])),
                    abraham_A=_num(r.get(COL['A'])),
                    abraham_B=_num(r.get(COL['B'])),
                    abraham_V=_num(r.get(COL['V'])),
                    WS_mg_L=_num(r.get(COL['ws'])),
                )
            except Exception:
                pred_full = pred_row

            rows.append((smi, actual, pred_fixed, pred_row, pred_full))
    finally:
        sys.stdout = old

    res = pd.DataFrame(rows, columns=['SMILES', 'Actual', 'Pred_Fixed', 'Pred_PerRow', 'Pred_Full'])
    a = res['Actual'].values

    def metrics(tag, p):
        e = np.abs(p - a)
        mae = e.mean()
        rmse = np.sqrt((e ** 2).mean())
        bias = (p - a).mean()
        r2 = 1 - ((a - p) ** 2).sum() / ((a - a.mean()) ** 2).sum()
        w20 = 100 * (e <= 20).mean()
        print(f"  {tag:10s} MAE={mae:5.2f}  RMSE={rmse:5.2f}  bias={bias:+6.2f}  "
              f"R2={r2:6.3f}  within20%={w20:4.1f}%")
        return mae

    print(f"\nScored molecules: {len(res)}")
    print("-" * 72)
    mae_fixed = metrics('FIXED', res['Pred_Fixed'].values)
    mae_row   = metrics('PER-ROW', res['Pred_PerRow'].values)
    mae_full  = metrics('FULL', res['Pred_Full'].values)
    print("-" * 72)
    print(f"  PER-ROW improvement over FIXED: {mae_fixed - mae_row:+.2f} pts "
          f"({100 * (mae_fixed - mae_row) / mae_fixed:+.1f}%)")
    print(f"  FULL improvement over FIXED:    {mae_fixed - mae_full:+.2f} pts "
          f"({100 * (mae_fixed - mae_full) / mae_fixed:+.1f}%)")
    print(f"  FULL improvement over PER-ROW:  {mae_row - mae_full:+.2f} pts "
          f"({100 * (mae_row - mae_full) / mae_row:+.1f}%)")

    res.to_csv('benchmark_perrow_results.csv', index=False)
    print("\nSaved -> benchmark_perrow_results.csv")


if __name__ == '__main__':
    run()

