import math
import sys
import os
import pandas as pd
import numpy as np

sys.path.append(os.path.abspath("src"))
from hybrid_rejection import HybridRejectionPredictor

def _num(value, default=None):
    try:
        n = float(value)
        return n if math.isfinite(n) else default
    except (ValueError, TypeError):
        return default

def main():
    print("Loading Radjenovic 2008 External Dataset...")
    df = pd.read_csv("datasets/radjenovic_2008_watres.csv")
    predictor = HybridRejectionPredictor.load("models/hybrid_residual_model.joblib")
    
    actuals = []
    hybrids = []
    physics_preds = []
    
    for idx, row in df.iterrows():
        smiles = row["SMILES"]
        if pd.isna(smiles):
            continue
            
        rejection = _num(row["Rejection (%)"])
        if rejection is None:
            continue
            
        conditions = {
            "C_feed": 0.001, # Trace
            "pressure_bar": _num(row.get("Pressure (bar)")),
            "pore_radius_nm": _num(row.get("MB pore radius rp (nm)")),
            "mwco_da": _num(row.get("MB MWCO (Da)")),
            "contact_angle_deg": _num(row.get("MB contact angle (deg)")),
            "pH": _num(row.get("pH")),
            "pka": _num(row.get("pKa1")),
            "solute_charge": _num(row.get("Compound charge")),
            "membrane_type": str(row.get("Membrane")),
        }
        
        try:
            details = predictor.predict(smiles, return_details=True, **conditions)
            actuals.append(rejection * 100.0 if rejection <= 1.0 else rejection)
            hybrids.append(details["prediction"])
            physics_preds.append(details["physics_prediction"])
        except Exception as e:
            print(f"Error on {smiles}: {e}")
            pass

    actuals = np.array(actuals)
    hybrids = np.array(hybrids)
    physics_preds = np.array(physics_preds)
    
    hybrid_mae = np.mean(np.abs(hybrids - actuals))
    physics_mae = np.mean(np.abs(physics_preds - actuals))
    
    print("\n--- RESULTS ON RADJENOVIC 2008 DATASET ---")
    print(f"Evaluated on {len(actuals)} rows.")
    print(f"Pure Physics Baseline MAE: {physics_mae:.2f}%")
    print(f"Hybrid ML Model MAE:       {hybrid_mae:.2f}%")
    
if __name__ == "__main__":
    main()
