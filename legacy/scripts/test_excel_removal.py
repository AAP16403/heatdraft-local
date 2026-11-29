import pandas as pd
import numpy as np
from simulate_removal import OmniMembraneSimulator

def run_full_dataset_simulation():
    print("Loading the complete dataset from 'Nature paper.xlsx'...")
    # Load dataset
    df = pd.read_excel('Nature paper.xlsx', header=1)

    # Extract relevant columns
    cols = [c for c in df.columns if 'SMILE' in str(c) or 'Removal rate' in str(c) or 'Rejection' in str(c)]
    
    if len(cols) < 2:
        print("Could not find required columns!")
        return
        
    smiles_col = cols[0]
    target_col = cols[1]
    
    # Drop rows without SMILES or target
    df = df.dropna(subset=[smiles_col, target_col]).copy()
    total_mols = len(df)
    
    print(f"\nFound {total_mols} valid molecules in the dataset.")
    print("Initializing OmniMembraneSimulator (RO Mode)...")
    omni = OmniMembraneSimulator(feed_pressure_bar=10.0, pore_radius_nm=0.4)

    results = []
    errors = []
    success_count = 0
    fail_count = 0
    
    # To reduce print spam, we will disable print statements from OmniMembraneSimulator
    # (By overriding the print function locally or just letting it run if it's not too much, 
    # but the current simulator has a print statement. Let's silence standard out temporarily.)
    import sys, os
    old_stdout = sys.stdout
    sys.stdout = open(os.devnull, 'w')

    for index, row in df.iterrows():
        sm = row[smiles_col]
        actual_rej = row[target_col]
        
        try:
            predicted_rej = omni.simulate_mode_RO(sm)
            error = abs(predicted_rej - actual_rej)
            results.append({
                'SMILES': sm,
                'Actual_Rejection_%': actual_rej,
                'Predicted_Rejection_%': predicted_rej,
                'Absolute_Error_%': error
            })
            errors.append(error)
            success_count += 1
        except Exception as e:
            fail_count += 1

    # Restore stdout
    sys.stdout = old_stdout

    print("\n========== FULL DATASET SIMULATION COMPLETE ==========")
    print(f"Successfully simulated: {success_count} molecules")
    print(f"Failed to simulate: {fail_count} molecules (likely invalid SMILES or RDKit errors)")
    
    if len(errors) > 0:
        mae = np.mean(errors)
        rmse = np.sqrt(np.mean(np.square(errors)))
        print(f"\n--- Performance Metrics (Pure Physics Engine) ---")
        print(f"Mean Absolute Error (MAE): {mae:.2f}%")
        print(f"Root Mean Square Error (RMSE): {rmse:.2f}%")
        
        # Save full results to CSV
        results_df = pd.DataFrame(results)
        output_file = "simulation_vs_actual_full_dataset.csv"
        results_df.to_csv(output_file, index=False)
        print(f"\nFull comparison has been saved to: {output_file}")
        
        print("\n--- Sample of Highest Accuracy Predictions ---")
        best = results_df.sort_values(by='Absolute_Error_%').head(5)
        for _, row in best.iterrows():
            print(f"SMILES: {row['SMILES'][:30]:<30} | Actual: {row['Actual_Rejection_%']:>6.2f}% | Pred: {row['Predicted_Rejection_%']:>6.2f}% | Err: {row['Absolute_Error_%']:>5.2f}%")
            
        print("\n--- Sample of Highest Error Predictions (PINN Targets) ---")
        worst = results_df.sort_values(by='Absolute_Error_%', ascending=False).head(5)
        for _, row in worst.iterrows():
            print(f"SMILES: {row['SMILES'][:30]:<30} | Actual: {row['Actual_Rejection_%']:>6.2f}% | Pred: {row['Predicted_Rejection_%']:>6.2f}% | Err: {row['Absolute_Error_%']:>5.2f}%")

if __name__ == "__main__":
    run_full_dataset_simulation()
