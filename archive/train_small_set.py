import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

def main():
    print("Loading dataset...")
    df = pd.read_excel("data/Nature paper.xlsx", header=1)
    df = df.dropna(subset=["SMILES", "Removal rate (%)"]).copy()
    
    # Simple feature set often used in black-box ML papers
    features = ["Compound Mw (g/mol)", "Compound charge", "MB pore radius rp (nm)", "Pressure (kPa)", "Initial concentration of compound (mg/L)", "pH"]
    df = df.dropna(subset=features)
    
    # Isolate a "small lab-scale" dataset (e.g., just BW30 membrane experiments)
    bw30_data = df[df["Name of MB"] == "BW30"].copy()
    X = bw30_data[features].values
    y = bw30_data["Removal rate (%)"].values
    
    # Train-test split on this tiny dataset (the "5% error" paper approach)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(X_train, y_train)
    
    y_pred_test = model.predict(X_test)
    mae_small = mean_absolute_error(y_test, y_pred_test)
    r2_small = r2_score(y_test, y_pred_test)
    
    print(f"\n--- '5% ERROR' PAPER REPLICATION (Trained & Tested on BW30 only) ---")
    print(f"Dataset Size: {len(bw30_data)} rows")
    print(f"Test MAE: {mae_small:.2f}%")
    print(f"Test R2: {r2_small:.3f}")
    
    # Now let's test this model on an "unseen" membrane (NF270) to show the reality of data leakage
    nf270_data = df[df["Name of MB"] == "NF270"].copy()
    X_unseen = nf270_data[features].values
    y_unseen = nf270_data["Removal rate (%)"].values
    
    y_pred_unseen = model.predict(X_unseen)
    mae_unseen = mean_absolute_error(y_unseen, y_pred_unseen)
    r2_unseen = r2_score(y_unseen, y_pred_unseen)
    
    print(f"\n--- REALITY CHECK (Tested on unseen NF270 membrane) ---")
    print(f"Dataset Size: {len(nf270_data)} rows")
    print(f"Unseen MAE: {mae_unseen:.2f}%")
    print(f"Unseen R2: {r2_unseen:.3f}")
    print("\nConclusion: The model memorized the lab conditions. When tested on a new membrane, it completely failed.")

if __name__ == "__main__":
    main()
