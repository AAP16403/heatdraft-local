import json
import math
import pandas as pd
import numpy as np
import sys
import os
sys.path.append(os.path.abspath("src"))
from hybrid_rejection import HybridRejectionPredictor

def _num(value, default=None):
    try:
        n = float(value)
        return n if math.isfinite(n) else default
    except (ValueError, TypeError):
        return default

def main():
    print("Loading PMC13173650 PFAS Dataset...")
    df = pd.read_excel("datasets/external/PMC13173650_supplementary/es6c02287_si_002.xlsx", sheet_name="PFAS_literature_dataset_2b")
    
    with open("datasets/external/pfas_pubchem_smiles.json", "r") as f:
        smiles_map = json.load(f)
        
    predictor = HybridRejectionPredictor.load("models/hybrid_residual_model.joblib")
    
    actuals = []
    hybrids = []
    physics_preds = []
    
    for idx, row in df.iterrows():
        name = row["PFAS"]
        if pd.isna(name) or name not in smiles_map:
            continue
            
        smiles_info = smiles_map[name]
        if not smiles_info or not isinstance(smiles_info, dict):
            continue
            
        smiles = smiles_info.get("canonical_smiles") or smiles_info.get("smiles")
        if not smiles:
            continue
            
        rejection = _num(row["Rejection"])
        if rejection is None:
            continue
            
        # Parse operating conditions
        feed_ug_l = _num(row.get("pfas_feed_conc_g/L")) or 1.0
        mw = _num(row.get("mw_g/mol")) or 400.0
        c_feed = (feed_ug_l / 1000.0) / mw
        
        pressure = _num(row.get("tmp_bar"))
        if pressure is None:
            pressure = 10.0
            
        conditions = {
            "C_feed": max(c_feed, 1e-6),
            "pressure_bar": pressure,
            "membrane_zeta_mv": _num(row.get("zp_mV")),
            "contact_angle_deg": _num(row.get("wca_")),
            "pH": _num(row.get("pH")),
            "pka": _num(row.get("pKa")),
            "solute_charge": -1.0 if _num(row.get("pH"), 7.0) > _num(row.get("pKa"), -1.0) else 0.0,
            "membrane_type": str(row.get("mem")),
        }
        
        try:
            details = predictor.predict(smiles, return_details=True, **conditions)
            actuals.append(rejection * 100.0 if rejection <= 1.0 else rejection)
            hybrids.append(details["prediction"])
            physics_preds.append(details["physics_prediction"])
        except Exception as e:
            print(f"Error on {name}: {e}")
            break

    actuals = np.array(actuals)
    hybrids = np.array(hybrids)
    physics_preds = np.array(physics_preds)
    
    hybrid_mae = np.mean(np.abs(hybrids - actuals))
    physics_mae = np.mean(np.abs(physics_preds - actuals))
    
    print("\n--- RESULTS ON INDEPENDENT PFAS DATASET (PMC13173650) ---")
    print(f"Evaluated on {len(actuals)} valid rows.")
    print(f"Pure Physics Baseline MAE: {physics_mae:.2f}%")
    print(f"Hybrid ML Model MAE:       {hybrid_mae:.2f}%")
    
if __name__ == "__main__":
    main()
