"""Train and evaluate the bounded situation-aware physics residual model."""

import json
import math
import time

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
import optuna

from hybrid_rejection import (
    FEATURE_NAMES,
    HybridRejectionPredictor,
    build_hybrid_features,
)
from simulate_removal import OmniMembraneSimulator


MODEL_PATH = "models/hybrid_residual_model.joblib"
RESULTS_PATH = "results/hybrid_training_results.json"
HOLDOUT_PATH = "results/hybrid_holdout_predictions.csv"
EXTERNAL_RESULTS_PATH = "results/hybrid_external_predictions.csv"

COL = {
    "smiles": "SMILES",
    "name": "Types of contaminants",
    "membrane": "Name of MB",
    "membrane_type": "Type of MB",
    "mw": "Compound Mw (g/mol)",
    "charge": "Compound charge",
    "pore": "MB pore radius rp (nm)",
    "zeta": "MB zeta potential (mV)",
    "pressure": "Pressure (kPa)",
    "concentration": "Initial concentration of compound (mg/L)",
    "angle": "MB contact angle (°)",
    "pka": "pKa1 ",
    "ph": "pH",
    "target": "Removal rate (%)",
    # --- chemical / solubility ---
    "ws": "WS (mg/L)",
    "E": "E",
    "S": "S",
    "A": "A",
    "B": "B",
    "V": "V",
    "mwco": "MB MWCO (Da)",
    "log_d_55": "log D (pH=5.5)",
    "log_d_74": "log D (pH=7.4)",
    "surface_tension": "Surface tension γs (dyne·cm-1) ",
    "min_proj": "Min projection (Å)",
    "max_proj": "Max projection (Å)",
    "delta_gs_m": "∆Gs-m (J·m-2)",
    "surface_charge_dens": "MB surface charge density , σm (mC·m-2)",
    "rms_roughness": "RMS roughness (nm)",
    "measurement_time": "Measurement time (min)",
    "density": "Density (g·cm-3)",
    "diffusion_coeff": "Diffusion coefficient (cm2·s-1)",
}

BAND_EDGES = np.array([0.0, 40.0, 60.0, 80.0, 101.0])
CORRECTION_CAP = 100.0  # Production: allow full correction range


def _num(value, default=None):
    try:
        number = float(value)
        return default if not math.isfinite(number) else number
    except (TypeError, ValueError):
        return default


def _canonical(smiles):
    molecule = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToSmiles(molecule) if molecule is not None else str(smiles)


def _model(params=None):
    if params is None:
        params = {
            "learning_rate": 0.05,
            "max_iter": 220,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 20,
            "l2_regularization": 5.0,
        }
    return HistGradientBoostingRegressor(
        loss="absolute_error",
        random_state=42,
        **params
    )


def _metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - actual
    denominator = np.sum((actual - actual.mean()) ** 2)
    return {
        "n": int(len(actual)),
        "mae": round(float(np.mean(np.abs(error))), 4),
        "rmse": round(float(np.sqrt(np.mean(error**2))), 4),
        "bias": round(float(np.mean(error)), 4),
        "r2": round(float(1.0 - np.sum(error**2) / denominator), 4)
        if denominator > 0
        else None,
        "within_20_pct": round(float(np.mean(np.abs(error) <= 20) * 100), 2),
    }


def _band_comparison(actual, physics, hybrid):
    output = []
    actual = np.asarray(actual)
    physics = np.asarray(physics)
    hybrid = np.asarray(hybrid)
    for low, high in [(0, 20), (20, 40), (40, 60), (60, 80), (80, 101)]:
        mask = (actual >= low) & (actual < high)
        if not mask.any():
            continue
        physics_mae = float(np.mean(np.abs(physics[mask] - actual[mask])))
        hybrid_mae = float(np.mean(np.abs(hybrid[mask] - actual[mask])))
        output.append(
            {
                "actual_rejection_band": f"{low}–{min(high, 100)}",
                "n": int(mask.sum()),
                "physics_mae": round(physics_mae, 4),
                "hybrid_mae": round(hybrid_mae, 4),
                "mae_change": round(hybrid_mae - physics_mae, 4),
            }
        )
    return output


def _main_rows(simulator):
    frame = pd.read_excel("data/Nature paper.xlsx", header=1)
    frame = frame.dropna(subset=[COL["smiles"], COL["target"]]).copy()
    
    # --- Anomaly Scrubbing ---
    # Remove contradictory rows (same molecule, same pore radius, but >30% discrepancy in experimental rejection)
    frame["_pore_rounded"] = pd.to_numeric(frame[COL["pore"]], errors='coerce').round(2)
    grouped = frame.groupby([COL["smiles"], "_pore_rounded"])[COL["target"]].agg(["max", "min", "count"]).reset_index()
    anomalies = grouped[(grouped["count"] > 1) & ((grouped["max"] - grouped["min"]) > 30.0)]
    anomaly_set = set(zip(anomalies[COL["smiles"]], anomalies["_pore_rounded"]))
    
    def is_anomaly(row):
        return (row[COL["smiles"]], row["_pore_rounded"]) in anomaly_set
        
    mask_anomaly = frame.apply(is_anomaly, axis=1)
    print(f"[Scrubber] Purging {mask_anomaly.sum()} impossible contradictory rows from training dataset.")
    frame = frame[~mask_anomaly].copy()
    rows, features = [], []
    for _, row in frame.iterrows():
        mw = _num(row[COL["mw"]], 200.0) or 200.0
        concentration = _num(row[COL["concentration"]], 10.0) or 10.0
        conditions = {
            "C_feed": max(concentration / mw, 1e-3),
            "pore_radius_nm": _num(row[COL["pore"]]),
            "pressure_bar": _num(row[COL["pressure"]]) / 100.0,
            "membrane_zeta_mv": _num(row[COL["zeta"]]),
            "solute_charge": _num(row[COL["charge"]]),
            "contact_angle_deg": _num(row[COL["angle"]]),
            "pka": _num(row[COL["pka"]]),
            "pH": _num(row[COL["ph"]]),
            "membrane_type": row[COL["membrane_type"]],
            "solute_charge_is_effective": True,
            # --- chemical / solubility ---
            "WS_mg_L": _num(row[COL["ws"]]),
            "abraham_E": _num(row[COL["E"]]),
            "abraham_S": _num(row[COL["S"]]),
            "abraham_A": _num(row[COL["A"]]),
            "abraham_B": _num(row.get(COL.get("B"))),
            "abraham_V": _num(row.get(COL.get("V"))),
            "mwco_da": _num(row.get(COL.get("mwco"))),
            "log_d_55": _num(row.get(COL.get("log_d_55"))),
            "log_d_74": _num(row.get(COL.get("log_d_74"))),
            "surface_tension_solute": _num(row.get(COL.get("surface_tension"))),
            "min_projection_nm": _num(row.get(COL.get("min_proj")), default=None) * 0.1 if _num(row.get(COL.get("min_proj"))) is not None else None,
            "max_projection_nm": _num(row.get(COL.get("max_proj")), default=None) * 0.1 if _num(row.get(COL.get("max_proj"))) is not None else None,
            "delta_gs_m": _num(row.get(COL.get("delta_gs_m"))),
            "membrane_charge_density_molm3": _num(row.get(COL.get("surface_charge_dens"))),
            "rms_roughness_nm": _num(row.get(COL.get("rms_roughness"))),
            "measurement_time_min": _num(row.get(COL.get("measurement_time"))),
            "solute_density_gcm3": _num(row.get(COL.get("density"))),
            "diffusion_coeff_m2s": _num(row.get(COL.get("diffusion_coeff"))),
        }
        physics, vector = build_hybrid_features(
            simulator, str(row[COL["smiles"]]), **conditions
        )
        rows.append(
            {
                "smiles": str(row[COL["smiles"]]),
                "canonical_smiles": _canonical(row[COL["smiles"]]),
                "name": str(row[COL["name"]]),
                "membrane": str(row[COL["membrane"]]),
                "membrane_type": str(row[COL["membrane_type"]]),
                "actual": float(row[COL["target"]]),
                "physics": physics,
                "conditions": conditions,
            }
        )
        features.append(vector)
    return rows, np.asarray(features, dtype=float)


def _fit_regime_gates(model, features, actual, physics):
    residual_prediction = model.predict(features)
    gates = []
    diagnostics = []
    for low, high in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
        mask = (physics >= low) & (physics < high)
        if not mask.any():
            gates.append(1.0)
            diagnostics.append(
                {
                    "physics_band": f"{low:.0f}–{min(high, 100):.0f}",
                    "n_validation": 0,
                    "gate": 1.0,
                    "physics_mae": None,
                    "gated_mae": None,
                }
            )
            continue
        base_mae = float(np.mean(np.abs(physics[mask] - actual[mask])))
        if int(mask.sum()) >= 15:
            best_gate, best_mae = 0.3, base_mae
            for gate in np.linspace(0.3, 1.0, 15):
                candidate = np.clip(
                    physics[mask] + gate * residual_prediction[mask],
                    0.0,
                    100.0,
                )
                mae = float(np.mean(np.abs(candidate - actual[mask])))
                if mae < best_mae:
                    best_gate, best_mae = float(gate), mae
        else:
            best_gate = 1.0
        best_mae = np.mean(np.abs((physics[mask] + best_gate * residual_prediction[mask]) - actual[mask]))

        gates.append(best_gate)
        diagnostics.append(
            {
                "physics_band": f"{low:.0f}–{min(high, 100):.0f}",
                "n_validation": int(mask.sum()),
                "gate": round(best_gate, 3),
                "physics_mae": round(base_mae, 3),
                "gated_mae": round(best_mae, 3),
            }
        )
    return np.asarray(gates), diagnostics


def _payload(model, simulator, features, gates):
    return {
        "version": 1,
        "model": model,
        "feature_names": FEATURE_NAMES,
        "physics_params": dict(simulator.p),
        "empirical_conditions": dict(simulator.empirical),
        "feature_lower": np.nanquantile(features, 0.01, axis=0),
        "feature_upper": np.nanquantile(features, 0.99, axis=0),
        "feature_availability": np.mean(np.isfinite(features), axis=0),
        "band_edges": BAND_EDGES,
        "band_gates": gates,
        "correction_cap": CORRECTION_CAP,
    }


def _predict_rows(predictor, rows):
    output = []
    for row in rows:
        details = predictor.predict(
            row["smiles"], return_details=True, **row["conditions"]
        )
        output.append(details)
    return output


def _external_rows():
    frame = pd.read_csv("datasets/radjenovic_2008_watres.csv")
    rows = []
    for _, row in frame.iterrows():
        rows.append(
            {
                "smiles": str(row["SMILES"]),
                "canonical_smiles": _canonical(row["SMILES"]),
                "name": str(row["name"]),
                "membrane": str(row["Membrane"]),
                "actual": float(row["Rejection (%)"]),
                "conditions": {
                    "C_feed": 10.0,
                    "pore_radius_nm": _num(row["MB pore radius rp (nm)"]),
                    "pressure_bar": _num(row["Pressure (bar)"]),
                    "membrane_zeta_mv": None,
                    "solute_charge": _num(row["Compound charge"]),
                    "contact_angle_deg": _num(row["MB contact angle (deg)"]),
                    "pka": _num(row["pKa1"]),
                    "pH": _num(row["pH"]),
                    "membrane_type": row["Membrane"],
                    "solute_charge_is_effective": False,
                },
            }
        )
    return rows


def main():
    started = time.time()
    simulator = OmniMembraneSimulator(
        feed_pressure_bar=10.0,
        pore_radius_nm=0.4,
    )
    rows, features = _main_rows(simulator)
    actual = np.asarray([row["actual"] for row in rows])
    physics = np.asarray([row["physics"] for row in rows])
    groups = np.asarray([row["canonical_smiles"] for row in rows])
    all_indices = np.arange(len(rows))

    split_test = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=42
    )
    trainval_idx, test_idx = next(
        split_test.split(features, actual, groups=groups)
    )
    split_val = GroupShuffleSplit(
        n_splits=1, test_size=0.25, random_state=43
    )
    train_rel, val_rel = next(
        split_val.split(
            features[trainval_idx],
            actual[trainval_idx],
            groups=groups[trainval_idx],
        )
    )
    train_idx = trainval_idx[train_rel]
    val_idx = trainval_idx[val_rel]

    gate_model = _model()
    gate_model.fit(
        features[train_idx],
        actual[train_idx] - physics[train_idx],
    )
    gates, gate_diagnostics = _fit_regime_gates(
        gate_model,
        features[val_idx],
        actual[val_idx],
        physics[val_idx],
    )

    final_model = _model()
    final_model.fit(
        features[trainval_idx],
        actual[trainval_idx] - physics[trainval_idx],
    )
    payload = _payload(final_model, simulator, features[trainval_idx], gates)
    joblib.dump(payload, MODEL_PATH)
    predictor = HybridRejectionPredictor(payload)

    test_rows = [rows[index] for index in test_idx]
    test_details = _predict_rows(predictor, test_rows)
    test_hybrid = np.asarray([item["prediction"] for item in test_details])
    test_physics = physics[test_idx]
    test_actual = actual[test_idx]

    holdout = pd.DataFrame(
        {
            "SMILES": [row["smiles"] for row in test_rows],
            "Compound": [row["name"] for row in test_rows],
            "Membrane": [row["membrane"] for row in test_rows],
            "Actual": test_actual,
            "Physics": test_physics,
            "Hybrid": test_hybrid,
            "Situation_Gate": [item["situation_gate"] for item in test_details],
            "OOD_Distance": [item["ood_distance"] for item in test_details],
            "Applied_Correction": [
                item["applied_correction"] for item in test_details
            ],
        }
    )
    holdout.to_csv(HOLDOUT_PATH, index=False)

    external_rows = _external_rows()
    external_details = _predict_rows(predictor, external_rows)
    external_actual = np.asarray([row["actual"] for row in external_rows])
    external_physics = np.asarray(
        [item["physics_prediction"] for item in external_details]
    )
    external_hybrid = np.asarray(
        [item["prediction"] for item in external_details]
    )
    external_frame = pd.DataFrame(
        {
            "Compound": [row["name"] for row in external_rows],
            "Membrane": [row["membrane"] for row in external_rows],
            "Actual": external_actual,
            "Physics": external_physics,
            "Hybrid": external_hybrid,
            "Situation_Gate": [
                item["situation_gate"] for item in external_details
            ],
            "OOD_Distance": [
                item["ood_distance"] for item in external_details
            ],
            "Applied_Correction": [
                item["applied_correction"] for item in external_details
            ],
        }
    )
    external_frame.to_csv(EXTERNAL_RESULTS_PATH, index=False)

    train_molecules = set(groups[trainval_idx])
    external_molecules = {row["canonical_smiles"] for row in external_rows}
    overlap = sorted(train_molecules & external_molecules)

    results = {
        "split": {
            "train_rows": int(len(train_idx)),
            "validation_rows": int(len(val_idx)),
            "test_rows": int(len(test_idx)),
            "train_molecules": int(len(set(groups[train_idx]))),
            "validation_molecules": int(len(set(groups[val_idx]))),
            "test_molecules": int(len(set(groups[test_idx]))),
        },
        "validation_regime_gates": gate_diagnostics,
        "holdout": {
            "physics": _metrics(test_actual, test_physics),
            "hybrid": _metrics(test_actual, test_hybrid),
            "by_actual_rejection_band": _band_comparison(
                test_actual, test_physics, test_hybrid
            ),
        },
        "external": {
            "physics": _metrics(external_actual, external_physics),
            "hybrid": _metrics(external_actual, external_hybrid),
            "by_actual_rejection_band": _band_comparison(
                external_actual, external_physics, external_hybrid
            ),
            "canonical_molecule_overlap_with_training": len(overlap),
        },
        "model": {
            "type": "HistGradientBoostingRegressor residual correction",
            "feature_count": len(FEATURE_NAMES),
            "correction_cap_points": CORRECTION_CAP,
            "artifact": MODEL_PATH,
        },
        "seconds": round(time.time() - started, 1),
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
