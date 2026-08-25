"""Train a parameter-informed, confidence-gated residual hybrid.

This writes separate artifacts and never replaces the established production
hybrid.  The molecule-disjoint split is identical to train_hybrid_residual.py.
"""

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from hybrid_rejection import HybridRejectionPredictor, build_hybrid_features
from parameter_resolution import JsonReferenceParameterProvider
from simulate_removal import OmniMembraneSimulator
from train_hybrid_residual import (
    BAND_EDGES, CORRECTION_CAP, FEATURE_NAMES, _band_comparison, _external_rows,
    _fit_regime_gates, _main_rows, _metrics, _model,
)

MODEL_PATH = "models/merged_hybrid_model.joblib"
RESULTS_PATH = "results/merged_hybrid_results.json"
HOLDOUT_PATH = "results/merged_hybrid_holdout_predictions.csv"
EXTERNAL_PATH = "results/merged_hybrid_external_predictions.csv"
PRIOR_PATH = "models/parameter_priors.json"
MECHANISM_PARAMETERS = (
    "defect_fraction", "pore_scale", "pore_distribution_sigma",
    "donnan_screening", "polymer_permeability_multiplier",
    "concentration_polarization_multiplier",
)


def _informed_features(simulator, rows):
    vectors = []
    physics = []
    for row in rows:
        conditions = dict(row["conditions"])
        conditions["parameter_context"] = {
            "compound_name": row.get("name", ""),
            "membrane_name": row.get("membrane", ""),
            "membrane_type": row.get("membrane_type", conditions.get("membrane_type", "")),
        }
        baseline, vector = build_hybrid_features(
            simulator, row["smiles"], **conditions
        )
        row["merged_conditions"] = conditions
        physics.append(baseline)
        vectors.append(vector)
    return np.asarray(physics), np.asarray(vectors)


def _predict(predictor, rows):
    return [predictor.predict(
        row["smiles"], return_details=True,
        **row.get("merged_conditions", row["conditions"])
    ) for row in rows]


def _payload(model, simulator, features, gates, floor):
    return {
        "version": 2,
        "architecture": "parameter-informed confidence-gated residual",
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
        "missing_parameter_policy": "infer",
        "parameter_prior_path": PRIOR_PATH,
        "confidence_parameters": MECHANISM_PARAMETERS,
        "parameter_gate_floor": float(floor),
        "parameter_gate_power": 1.0,
    }


def main():
    started = time.time()
    legacy_sim = OmniMembraneSimulator(feed_pressure_bar=10.0, pore_radius_nm=0.4)
    rows, _ = _main_rows(legacy_sim)
    simulator = OmniMembraneSimulator(
        feed_pressure_bar=10.0, pore_radius_nm=0.4,
        missing_parameter_policy="infer",
        parameter_reference_provider=JsonReferenceParameterProvider(PRIOR_PATH),
    )
    physics, features = _informed_features(simulator, rows)
    actual = np.asarray([row["actual"] for row in rows])
    groups = np.asarray([row["canonical_smiles"] for row in rows])
    split_test = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    trainval_idx, test_idx = next(split_test.split(features, actual, groups=groups))
    split_val = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=43)
    train_rel, val_rel = next(split_val.split(
        features[trainval_idx], actual[trainval_idx], groups=groups[trainval_idx]
    ))
    train_idx, val_idx = trainval_idx[train_rel], trainval_idx[val_rel]

    gate_model = _model()
    gate_model.fit(features[train_idx], actual[train_idx] - physics[train_idx])
    gates, gate_diagnostics = _fit_regime_gates(
        gate_model, features[val_idx], actual[val_idx], physics[val_idx]
    )
    # The mechanism priors are currently neutral and confidence 0.2. Select a
    # safe residual-confidence floor using validation data.
    raw = gate_model.predict(features[val_idx])
    band_idx = np.clip(np.searchsorted(BAND_EDGES, physics[val_idx], side="right") - 1, 0, len(gates)-1)
    best_floor, best_mae = 0.0, float("inf")
    floor_trials = []
    for floor in np.linspace(0.0, 1.0, 21):
        parameter_gate = floor + (1.0 - floor) * 0.2
        pred = np.clip(physics[val_idx] + gates[band_idx] * parameter_gate * raw, 0, 100)
        mae = float(np.mean(np.abs(pred - actual[val_idx])))
        floor_trials.append({"floor": round(float(floor), 2), "mae": round(mae, 4)})
        if mae < best_mae:
            best_floor, best_mae = float(floor), mae

    model = _model()
    model.fit(features[trainval_idx], actual[trainval_idx] - physics[trainval_idx])
    payload = _payload(model, simulator, features[trainval_idx], gates, best_floor)
    joblib.dump(payload, MODEL_PATH)
    predictor = HybridRejectionPredictor(payload)

    test_rows = [rows[i] for i in test_idx]
    test_details = _predict(predictor, test_rows)
    test_pred = np.asarray([x["prediction"] for x in test_details])
    test_actual, test_physics = actual[test_idx], physics[test_idx]
    pd.DataFrame({
        "SMILES": [x["smiles"] for x in test_rows], "Actual": test_actual,
        "Physics": test_physics, "MergedHybrid": test_pred,
        "ParameterGate": [x["parameter_confidence_gate"] for x in test_details],
        "SituationGate": [x["situation_gate"] for x in test_details],
    }).to_csv(HOLDOUT_PATH, index=False)

    external = _external_rows()
    _informed_features(simulator, external)
    external_details = _predict(predictor, external)
    ext_actual = np.asarray([x["actual"] for x in external])
    ext_physics = np.asarray([x["physics_prediction"] for x in external_details])
    ext_pred = np.asarray([x["prediction"] for x in external_details])
    pd.DataFrame({
        "Compound": [x["name"] for x in external], "Actual": ext_actual,
        "Physics": ext_physics, "MergedHybrid": ext_pred,
        "ParameterGate": [x["parameter_confidence_gate"] for x in external_details],
        "SituationGate": [x["situation_gate"] for x in external_details],
    }).to_csv(EXTERNAL_PATH, index=False)

    old = json.load(open("results/hybrid_training_results.json", encoding="utf-8"))
    result = {
        "architecture": payload["architecture"],
        "split": {"train_rows": len(train_idx), "validation_rows": len(val_idx), "test_rows": len(test_idx)},
        "selected_parameter_gate_floor": best_floor,
        "validation_floor_trials": floor_trials,
        "validation_regime_gates": gate_diagnostics,
        "holdout": {
            "parameter_informed_physics": _metrics(test_actual, test_physics),
            "merged_hybrid": _metrics(test_actual, test_pred),
            "existing_hybrid": old["holdout"]["hybrid"],
            "by_actual_rejection_band": _band_comparison(test_actual, test_physics, test_pred),
        },
        "external": {
            "parameter_informed_physics": _metrics(ext_actual, ext_physics),
            "merged_hybrid": _metrics(ext_actual, ext_pred),
            "existing_hybrid": old["external"]["hybrid"],
            "by_actual_rejection_band": _band_comparison(ext_actual, ext_physics, ext_pred),
        },
        "promote": (
            _metrics(test_actual, test_pred)["mae"] <= old["holdout"]["hybrid"]["mae"]
            and _metrics(ext_actual, ext_pred)["mae"] <= old["external"]["hybrid"]["mae"]
        ),
        "seconds": round(time.time() - started, 1),
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
