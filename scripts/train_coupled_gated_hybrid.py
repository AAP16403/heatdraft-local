"""Train ML inside the equation graph by predicting bounded parameter modifiers."""

import json
import math
import time

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit

from gated_hybrid_simulator import (
    COUPLED_PARAMETERS, HYBRID_FEATURES, PARAMETER_BOUNDS,
    CoupledPhysicsHybrid, GatedTransportSimulator, hybrid_feature_vector,
)
from train_independent_gated_hybrid import (
    band_metrics, evaluate_physics, fit_membrane_registry, load_external_rows,
    load_main_rows, metrics, old_hybrid_predictions, residual_sample_weights,
)


MODEL_PATH = "models/coupled_gated_hybrid.joblib"
RESULT_PATH = "results/coupled_gated_hybrid_results.json"
HOLDOUT_PATH = "results/coupled_gated_holdout_predictions.csv"
EXTERNAL_PATH = "results/coupled_gated_external_predictions.csv"


PARAMETER_ALLOWANCE = np.asarray([
    0.55, 0.90, 0.60, 0.50, 0.60, 0.65, 0.65,
    0.55, 0.55, 0.40, 0.35, 0.45, 0.60,
])


def _candidates():
    return {
        "extra_trees": ExtraTreesRegressor(
            n_estimators=400, max_features=0.80, min_samples_leaf=4,
            n_jobs=-1, random_state=42,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=400, max_features=0.80, min_samples_leaf=5,
            n_jobs=-1, random_state=42,
        ),
    }


def derive_modifier_targets(simulator, rows, base_results, epsilon=0.08):
    """Minimal regularized parameter movement implied by local sensitivities."""
    targets = np.zeros((len(rows), len(COUPLED_PARAMETERS)), dtype=float)
    sensitivity_norms = []
    for row_index, (row, base_result) in enumerate(zip(rows, base_results)):
        sensitivities = np.zeros(len(COUPLED_PARAMETERS), dtype=float)
        for parameter_index, name in enumerate(COUPLED_PARAMETERS):
            base_value = simulator.parameters[name]
            low, high = PARAMETER_BOUNDS[name]
            lower_value = float(np.clip(base_value * math.exp(-epsilon), low, high))
            upper_value = float(np.clip(base_value * math.exp(epsilon), low, high))
            log_span = math.log(upper_value / lower_value)
            if log_span <= 1e-9:
                continue
            lower = simulator.simulate(
                row["smiles"], **{
                    **row["conditions"],
                    "equation_parameter_overrides": {name: lower_value},
                }
            ).physics_prediction
            upper = simulator.simulate(
                row["smiles"], **{
                    **row["conditions"],
                    "equation_parameter_overrides": {name: upper_value},
                }
            ).physics_prediction
            sensitivities[parameter_index] = (upper - lower) / log_span
        error = row["actual"] - base_result.physics_prediction
        weighted_sensitivity = (PARAMETER_ALLOWANCE ** 2) * sensitivities
        denominator = float(np.dot(sensitivities, weighted_sensitivity) + 36.0)
        delta = error * weighted_sensitivity / denominator
        targets[row_index] = np.clip(delta, -1.0, 1.0)
        sensitivity_norms.append(float(np.linalg.norm(sensitivities)))
    return targets, {
        "mean_sensitivity_norm": float(np.mean(sensitivity_norms)),
        "median_sensitivity_norm": float(np.median(sensitivity_norms)),
        "mean_absolute_target_by_parameter": dict(zip(
            COUPLED_PARAMETERS,
            np.mean(np.abs(targets), axis=0).tolist(),
        )),
    }


def _payload(model, physics_parameters, registry, features, indices,
             strength, log_limit, algorithm, weighting):
    return {
        "version": "coupled-gated-v3",
        "parameter_model": model,
        "feature_names": HYBRID_FEATURES,
        "coupled_parameters": COUPLED_PARAMETERS,
        "physics_parameters": physics_parameters,
        "membrane_registry": registry,
        "feature_lower": np.quantile(features[indices], 0.01, axis=0),
        "feature_upper": np.quantile(features[indices], 0.99, axis=0),
        "coupling_strength": strength,
        "log_delta_limits": {
            name: log_limit for name in COUPLED_PARAMETERS
        },
        "algorithm": algorithm,
        "weighting": weighting,
    }


def evaluate_coupled(predictor, rows):
    details = [
        predictor.predict(row["smiles"], return_details=True, **row["conditions"])
        for row in rows
    ]
    return details, np.asarray([item["prediction"] for item in details])


def evaluate_precomputed(
    predictor, rows, base_results, features, raw_modifiers,
):
    details = [
        predictor.predict_from_modifiers(
            row["smiles"], raw, return_details=True,
            base_result=base, feature_vector=feature, **row["conditions"],
        )
        for row, base, feature, raw in zip(
            rows, base_results, features, raw_modifiers
        )
    ]
    return details, np.asarray([item["prediction"] for item in details])


def comparison_bands(actual, predictions):
    actual = np.asarray(actual)
    output = []
    for low, high in ((0, 20), (20, 40), (40, 60), (60, 80), (80, 101)):
        mask = (actual >= low) & (actual < high)
        if not mask.any():
            continue
        row = {"band": f"{low}-{min(high, 100)}", "n": int(mask.sum())}
        for name, prediction in predictions.items():
            row[f"{name}_mae"] = round(float(np.mean(
                np.abs(np.asarray(prediction)[mask] - actual[mask])
            )), 4)
        output.append(row)
    return output


def main():
    started = time.time()
    rows, audit = load_main_rows()
    actual = np.asarray([row["actual"] for row in rows])
    groups = np.asarray([row["canonical_smiles"] for row in rows])
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    trainval_idx, test_idx = next(split.split(
        np.zeros(len(rows)), actual, groups=groups
    ))
    second = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=43)
    train_rel, val_rel = next(second.split(
        np.zeros(len(trainval_idx)), actual[trainval_idx],
        groups=groups[trainval_idx],
    ))
    train_idx = trainval_idx[train_rel]
    val_idx = trainval_idx[val_rel]

    with open("results/independent_gated_hybrid_results.json", encoding="utf-8") as handle:
        physics_parameters = json.load(handle)["physics_optimization"]["parameters"]

    plain_simulator = GatedTransportSimulator(physics_parameters)
    train_rows = [rows[index] for index in train_idx]
    selection_registry = fit_membrane_registry(plain_simulator, train_rows)
    selection_simulator = GatedTransportSimulator(
        physics_parameters, selection_registry
    )
    selection_results, selection_physics, selection_features = evaluate_physics(
        selection_simulator, rows
    )
    train_targets, train_sensitivity = derive_modifier_targets(
        selection_simulator, train_rows,
        [selection_results[index] for index in train_idx],
    )

    best = {"score": float("inf")}
    diagnostics = []
    for algorithm, model in _candidates().items():
        for weighting in ("uniform", "band_balanced"):
            model.fit(
                selection_features[train_idx], train_targets,
                sample_weight=residual_sample_weights(
                    actual[train_idx], weighting
                ),
            )
            raw_validation_modifiers = model.predict(
                selection_features[val_idx]
            )
            validation_rows = [rows[index] for index in val_idx]
            validation_base = [selection_results[index] for index in val_idx]
            for strength in (0.25, 0.50, 0.75, 1.00):
                for log_limit in (0.25, 0.50, 0.75, 1.00):
                    payload = _payload(
                        model, physics_parameters, selection_registry,
                        selection_features, train_idx, strength, log_limit,
                        algorithm, weighting,
                    )
                    predictor = CoupledPhysicsHybrid(payload)
                    _, prediction = evaluate_precomputed(
                        predictor, validation_rows, validation_base,
                        selection_features[val_idx], raw_validation_modifiers,
                    )
                    score = float(np.mean(np.abs(
                        prediction - actual[val_idx]
                    )))
                    diagnostics.append({
                        "algorithm": algorithm, "weighting": weighting,
                        "coupling_strength": strength,
                        "log_delta_limit": log_limit,
                        "validation_mae": score,
                    })
                    if score < best["score"]:
                        best = {
                            "score": score, "algorithm": algorithm,
                            "weighting": weighting, "strength": strength,
                            "log_limit": log_limit,
                        }

    trainval_rows = [rows[index] for index in trainval_idx]
    final_registry = fit_membrane_registry(plain_simulator, trainval_rows)
    final_simulator = GatedTransportSimulator(physics_parameters, final_registry)
    final_results, final_physics, final_features = evaluate_physics(
        final_simulator, rows
    )
    final_targets, final_sensitivity = derive_modifier_targets(
        final_simulator, trainval_rows,
        [final_results[index] for index in trainval_idx],
    )
    final_model = _candidates()[best["algorithm"]]
    final_model.fit(
        final_features[trainval_idx], final_targets,
        sample_weight=residual_sample_weights(
            actual[trainval_idx], best["weighting"]
        ),
    )
    final_payload = _payload(
        final_model, physics_parameters, final_registry, final_features,
        trainval_idx, best["strength"], best["log_limit"],
        best["algorithm"], best["weighting"],
    )
    joblib.dump(final_payload, MODEL_PATH)
    predictor = CoupledPhysicsHybrid(final_payload)

    test_rows = [rows[index] for index in test_idx]
    test_details, coupled_test = evaluate_coupled(predictor, test_rows)
    test_actual = actual[test_idx]
    base_test = final_physics[test_idx]
    residual_predictor = joblib.load("models/independent_gated_hybrid.joblib")
    from gated_hybrid_simulator import IndependentGatedHybrid
    residual_runtime = IndependentGatedHybrid(residual_predictor)
    residual_test = np.asarray([
        residual_runtime.predict(row["smiles"], **row["conditions"])
        for row in test_rows
    ])
    existing_test = old_hybrid_predictions(test_rows)

    import pandas as pd
    pd.DataFrame({
        "SMILES": [row["smiles"] for row in test_rows],
        "Compound": [row["name"] for row in test_rows],
        "Membrane": [row["membrane"] for row in test_rows],
        "Actual": test_actual, "BasePhysics": base_test,
        "CoupledPhysicsHybrid": coupled_test,
        "SeparateResidualV2": residual_test,
        "ExistingHybrid": existing_test,
        "CouplingGate": [detail["coupling_gate"] for detail in test_details],
        "EquationStatus": [detail["equation_status"] for detail in test_details],
    }).to_csv(HOLDOUT_PATH, index=False)

    external_rows = load_external_rows()
    external_details, coupled_external = evaluate_coupled(
        predictor, external_rows
    )
    external_actual = np.asarray([row["actual"] for row in external_rows])
    external_base = np.asarray([
        detail["base_physics_prediction"] for detail in external_details
    ])
    residual_external = np.asarray([
        residual_runtime.predict(row["smiles"], **row["conditions"])
        for row in external_rows
    ])
    existing_external = old_hybrid_predictions(external_rows)
    pd.DataFrame({
        "Compound": [row["name"] for row in external_rows],
        "Membrane": [row["membrane"] for row in external_rows],
        "Actual": external_actual, "BasePhysics": external_base,
        "CoupledPhysicsHybrid": coupled_external,
        "SeparateResidualV2": residual_external,
        "ExistingHybrid": existing_external,
        "CouplingGate": [detail["coupling_gate"] for detail in external_details],
        "EquationStatus": [detail["equation_status"] for detail in external_details],
    }).to_csv(EXTERNAL_PATH, index=False)

    result = {
        "architecture": (
            "ML-predicted bounded equation parameters followed by full physics "
            "rerun; no additive output residual"
        ),
        "data_audit": audit,
        "split": {
            "train_rows": len(train_idx), "validation_rows": len(val_idx),
            "test_rows": len(test_idx),
            "train_molecules": len(set(groups[train_idx])),
            "validation_molecules": len(set(groups[val_idx])),
            "test_molecules": len(set(groups[test_idx])),
        },
        "selection": best,
        "candidate_count": len(diagnostics),
        "candidate_diagnostics": diagnostics,
        "coupled_parameters": COUPLED_PARAMETERS,
        "selection_sensitivity": train_sensitivity,
        "final_sensitivity": final_sensitivity,
        "membrane_registry_size": len(final_registry),
        "holdout": {
            "base_physics": metrics(test_actual, base_test),
            "coupled_physics_hybrid": metrics(test_actual, coupled_test),
            "separate_residual_v2": metrics(test_actual, residual_test),
            "existing_hybrid": metrics(test_actual, existing_test),
            "by_band": comparison_bands(test_actual, {
                "base_physics": base_test, "coupled": coupled_test,
                "separate_residual": residual_test,
                "existing_hybrid": existing_test,
            }),
        },
        "external": {
            "base_physics": metrics(external_actual, external_base),
            "coupled_physics_hybrid": metrics(external_actual, coupled_external),
            "separate_residual_v2": metrics(external_actual, residual_external),
            "existing_hybrid": metrics(external_actual, existing_external),
            "by_band": comparison_bands(external_actual, {
                "base_physics": external_base, "coupled": coupled_external,
                "separate_residual": residual_external,
                "existing_hybrid": existing_external,
            }),
        },
        "mean_holdout_coupling_gate": float(np.mean([
            detail["coupling_gate"] for detail in test_details
        ])),
        "mean_external_coupling_gate": float(np.mean([
            detail["coupling_gate"] for detail in external_details
        ])),
        "promote": (
            metrics(test_actual, coupled_test)["mae"]
            <= metrics(test_actual, existing_test)["mae"]
            and metrics(external_actual, coupled_external)["mae"]
            <= metrics(external_actual, existing_external)["mae"]
        ),
        "seconds": round(time.time() - started, 1),
    }
    with open(RESULT_PATH, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
