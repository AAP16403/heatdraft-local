"""Train and benchmark the standalone condition-gated hybrid simulator."""

import json
import math
import time

import joblib
import numpy as np
import optuna
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.ensemble import (
    ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor,
)
from sklearn.model_selection import GroupShuffleSplit

from gated_hybrid_simulator import (
    HYBRID_FEATURES, IndependentGatedHybrid, PARAMETER_BOUNDS,
    GatedTransportSimulator, canonical_membrane_name, hybrid_feature_vector,
    input_completeness_gate, upper_tail_physics_support,
)
from hybrid_rejection import HybridRejectionPredictor


MODEL_PATH = "models/independent_gated_hybrid.joblib"
RESULT_PATH = "results/independent_gated_hybrid_results.json"
HOLDOUT_PATH = "results/independent_gated_holdout_predictions.csv"
EXTERNAL_PATH = "results/independent_gated_external_predictions.csv"


COL = {
    "membrane": "Name of MB", "membrane_type": "Type of MB",
    "name": "Types of contaminants", "smiles": "SMILES",
    "mw": "Compound Mw (g/mol)", "charge": "Compound charge",
    "pore": "MB pore radius rp (nm)", "pressure": "Pressure (kPa)",
    "zeta": "MB zeta potential (mV)", "angle": "MB contact angle (°)",
    "pka": "pKa1 ", "ph": "pH", "target": "Removal rate (%)",
    "concentration": "Initial concentration of compound (mg/L)",
    "time": "Measurement time (min)", "logd55": "log D (pH=5.5)",
    "logd74": "log D (pH=7.4)", "min_projection": "Min projection (Å)",
    "reference": "Reference",
}

CALIBRATED = [
    "pore_scale", "steric_softness", "pore_diffusion_scale", "sd_scale",
    "sd_logd_slope", "sd_size_nm", "hydro_scale", "hydro_logd_slope",
    "hydro_size_nm", "defect_nf", "defect_ro", "donnan_scale",
    "dielectric_scale", "dehydration_scale", "cp_scale",
    "contact_wetting_scale", "contact_partition_scale",
    "high_rejection_scale", "high_rejection_threshold", "clash_penalty",
]


def _num(value, default=None):
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _canonical(smiles):
    molecule = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToSmiles(molecule) if molecule is not None else None


def _identity_valid(row):
    molecule = Chem.MolFromSmiles(str(row[COL["smiles"]]))
    supplied = _num(row[COL["mw"]])
    if molecule is None or supplied is None:
        return False
    calculated = Descriptors.MolWt(molecule)
    difference = abs(supplied - calculated)
    relative = difference / max((supplied + calculated) / 2.0, 1e-9)
    return not ((difference > 5.0 and relative > 0.05))


def _condition_conflicts(frame):
    keyed = frame.copy()
    keyed["_pore"] = pd.to_numeric(keyed[COL["pore"]], errors="coerce").round(2)
    keyed["_pressure"] = pd.to_numeric(keyed[COL["pressure"]], errors="coerce").round(0)
    keyed["_ph"] = pd.to_numeric(keyed[COL["ph"]], errors="coerce").round(1)
    keyed["_concentration"] = pd.to_numeric(
        keyed[COL["concentration"]], errors="coerce"
    ).round(3)
    keyed["_time"] = pd.to_numeric(keyed[COL["time"]], errors="coerce").round(0)
    keys = [COL["smiles"], COL["membrane"], COL["membrane_type"], "_pore",
            "_pressure", "_ph", "_concentration", "_time", COL["reference"]]
    grouped = keyed.groupby(keys, dropna=False)[COL["target"]]
    count = grouped.transform("count")
    spread = grouped.transform("max") - grouped.transform("min")
    conflict_mask = (count > 1) & (spread > 30.0)
    return keyed, conflict_mask


def _conditions(row, external=False):
    mw = _num(row.get(COL["mw"]), 200.0) if not external else 200.0
    concentration = _num(row.get(COL["concentration"]), 10.0) if not external else 10.0
    return {
        "supplied_mw": None if external else _num(row.get(COL["mw"])),
        "C_feed": max(concentration / max(mw, 1e-9), 1e-4),
        "pore_radius_nm": _num(row.get(COL["pore"] if not external else "MB pore radius rp (nm)")),
        "pressure_bar": (
            _num(row.get(COL["pressure"]), 1000.0) / 100.0
            if not external else _num(row.get("Pressure (bar)"), 10.0)
        ),
        "membrane_zeta_mv": None if external else _num(row.get(COL["zeta"])),
        "contact_angle_deg": _num(row.get(COL["angle"] if not external else "MB contact angle (deg)")),
        "solute_charge": _num(row.get(COL["charge"] if not external else "Compound charge"), 0.0),
        "pka": _num(row.get(COL["pka"] if not external else "pKa1")),
        "pH": _num(row.get(COL["ph"] if not external else "pH"), 7.0),
        "membrane_type": str(row.get(COL["membrane_type"] if not external else "Membrane", "")),
        "membrane_name": str(row.get(COL["membrane"] if not external else "Membrane", "")),
        "solute_charge_is_effective": not external,
        "measurement_time_min": None if external else _num(row.get(COL["time"])),
        "log_d_55": None if external else _num(row.get(COL["logd55"])),
        "log_d_74": None if external else _num(row.get(COL["logd74"])),
        "min_projection_nm": (
            None if external or _num(row.get(COL["min_projection"])) is None
            else _num(row.get(COL["min_projection"])) * 0.1
        ),
    }


def load_main_rows():
    source = pd.read_excel("data/Nature paper.xlsx", header=1)
    source = source.dropna(subset=[COL["smiles"], COL["target"]]).copy()
    identity_mask = source.apply(_identity_valid, axis=1)
    clean = source[identity_mask].copy()
    clean, conflict_mask = _condition_conflicts(clean)
    clean = clean[~conflict_mask].copy()
    rows = []
    for _, row in clean.iterrows():
        rows.append({
            "smiles": str(row[COL["smiles"]]),
            "canonical_smiles": _canonical(row[COL["smiles"]]),
            "name": str(row[COL["name"]]),
            "membrane": str(row[COL["membrane"]]),
            "actual": float(row[COL["target"]]),
            "conditions": _conditions(row),
        })
    audit = {
        "source_rows": int(len(source)), "identity_quarantined": int((~identity_mask).sum()),
        "condition_conflict_quarantined": int(conflict_mask.sum()), "eligible_rows": len(rows),
    }
    return rows, audit


def load_external_rows():
    frame = pd.read_csv("datasets/radjenovic_2008_watres.csv")
    return [{
        "smiles": str(row["SMILES"]), "canonical_smiles": _canonical(row["SMILES"]),
        "name": str(row["name"]), "membrane": str(row["Membrane"]),
        "actual": float(row["Rejection (%)"]), "conditions": _conditions(row, external=True),
    } for _, row in frame.iterrows()]


def evaluate_physics(simulator, rows):
    results = [simulator.simulate(row["smiles"], **row["conditions"]) for row in rows]
    predictions = np.asarray([item.physics_prediction for item in results])
    features = np.vstack([hybrid_feature_vector(item) for item in results])
    return results, predictions, features


def fit_membrane_registry(simulator, rows, minimum_support=4, shrinkage=18.0):
    """Fit train-only, support-shrunk passage offsets by exact membrane."""
    results, _, _ = evaluate_physics(simulator, rows)
    records = []
    for row, result in zip(rows, results):
        observed_passage = float(np.clip(1.0 - row["actual"] / 100.0, 1e-4, 1-1e-4))
        physics_passage = float(np.clip(result.total_passage, 1e-4, 1-1e-4))
        observed_logit = math.log(observed_passage / (1.0 - observed_passage))
        physics_logit = math.log(physics_passage / (1.0 - physics_passage))
        records.append({
            "membrane": canonical_membrane_name(row["membrane"]),
            "offset": float(np.clip(observed_logit - physics_logit, -2.5, 2.5)),
        })
    frame = pd.DataFrame(records)
    registry = {}
    for membrane, group in frame.groupby("membrane"):
        support = int(len(group))
        if support < minimum_support:
            continue
        confidence = support / (support + shrinkage)
        registry[str(membrane)] = {
            "passage_logit_offset": float(group["offset"].median()),
            "confidence": float(confidence),
            "support": support,
            "source": "training_rows_only",
        }
    return registry


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    error = predicted - actual
    denominator = np.sum((actual - actual.mean()) ** 2)
    return {
        "n": int(len(actual)), "mae": round(float(np.mean(np.abs(error))), 4),
        "rmse": round(float(np.sqrt(np.mean(error ** 2))), 4),
        "bias": round(float(np.mean(error)), 4),
        "r2": round(float(1.0 - np.sum(error ** 2) / denominator), 4) if denominator else None,
        "within_20_pct": round(float(np.mean(np.abs(error) <= 20.0) * 100.0), 2),
    }


def residual_candidates():
    return {
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            loss="absolute_error", learning_rate=0.05, max_iter=260,
            max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=6.0,
            random_state=42,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=350, max_features=0.80, min_samples_leaf=3,
            max_depth=None, n_jobs=-1, random_state=42,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=350, max_features=0.80, min_samples_leaf=4,
            max_depth=None, n_jobs=-1, random_state=42,
        ),
    }


def validation_prediction(
    raw, indices, features, physics, results, lower, upper, floor,
    upper_tail_protection=0.0, correction_cap=80.0,
):
    output = []
    raw_span = upper - lower
    variable = raw_span > 1e-9
    span = np.where(variable, raw_span, 1.0)
    for position, idx in enumerate(indices):
        result = results[idx]
        bounded_raw = float(np.clip(
            raw[position], -correction_cap, correction_cap
        ))
        confidence = np.mean([
            result.mechanisms[name].gate.input_confidence
            for name in ("pore", "solution_diffusion", "hydrophobic", "defect")
            if result.mechanisms[name].gate.active
        ])
        vector = features[idx]
        ood = np.mean(np.where(
            variable,
            np.maximum(lower-vector, 0)/span + np.maximum(vector-upper, 0)/span,
            (np.abs(vector-lower) > 1e-9).astype(float),
        ))
        gate = math.exp(-2*ood) * (floor + (1-floor)*confidence)
        if result.equation_status == "structure_limited":
            gate *= 0.75
        elif result.equation_status == "mechanism_conflict":
            gate *= 0.60
        gate *= input_completeness_gate(result)
        if bounded_raw < 0.0:
            gate *= 1.0 - (
                upper_tail_protection * upper_tail_physics_support(result)
            )
        output.append(np.clip(physics[idx] + gate * bounded_raw, 0, 100))
    return np.asarray(output)


def residual_sample_weights(values, mode):
    values = np.asarray(values)
    if mode == "uniform":
        return np.ones(len(values), dtype=float)
    bands = np.digitize(values, [20.0, 40.0, 60.0, 80.0], right=False)
    counts = np.bincount(bands, minlength=5)
    weights = np.asarray([
        len(values) / (5.0 * max(counts[band], 1)) for band in bands
    ])
    return np.clip(weights, 0.25, 4.0)


def band_metrics(actual, *predictions):
    names = ["physics", "hybrid", "existing_hybrid"][:len(predictions)]
    output = []
    actual = np.asarray(actual)
    for low, high in ((0, 20), (20, 40), (40, 60), (60, 80), (80, 101)):
        mask = (actual >= low) & (actual < high)
        if not mask.any():
            continue
        row = {"band": f"{low}-{min(high, 100)}", "n": int(mask.sum())}
        for name, prediction in zip(names, predictions):
            row[f"{name}_mae"] = round(float(np.mean(np.abs(np.asarray(prediction)[mask] - actual[mask]))), 4)
        output.append(row)
    return output


def old_hybrid_predictions(rows):
    predictor = HybridRejectionPredictor.load("models/hybrid_residual_model.joblib")
    output = []
    allowed = {
        "C_feed", "pore_radius_nm", "pressure_bar", "membrane_zeta_mv",
        "solute_charge", "contact_angle_deg", "pka", "pH", "membrane_type",
        "solute_charge_is_effective", "measurement_time_min", "log_d_55", "log_d_74",
        "min_projection_nm",
    }
    for row in rows:
        conditions = {k: v for k, v in row["conditions"].items() if k in allowed}
        output.append(predictor.predict(row["smiles"], **conditions))
    return np.asarray(output)


def main():
    started = time.time()
    rows, data_audit = load_main_rows()
    actual = np.asarray([row["actual"] for row in rows])
    groups = np.asarray([row["canonical_smiles"] for row in rows])
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    trainval_idx, test_idx = next(split.split(np.zeros(len(rows)), actual, groups=groups))
    second = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=43)
    train_rel, val_rel = next(second.split(
        np.zeros(len(trainval_idx)), actual[trainval_idx], groups=groups[trainval_idx]
    ))
    train_idx, val_idx = trainval_idx[train_rel], trainval_idx[val_rel]
    train_rows = [rows[i] for i in train_idx]
    val_rows = [rows[i] for i in val_idx]
    calibration_simulator = GatedTransportSimulator()

    def objective(trial):
        parameters = {}
        for name in CALIBRATED:
            low, high = PARAMETER_BOUNDS[name]
            log = low > 0 and high / low >= 100
            parameters[name] = trial.suggest_float(name, low, high, log=log)
        calibration_simulator.parameters.update(parameters)
        _, prediction, _ = evaluate_physics(calibration_simulator, train_rows)
        truth = actual[train_idx]
        losses = []
        for low, high in ((0, 20), (20, 40), (40, 60), (60, 80), (80, 101)):
            mask = (truth >= low) & (truth < high)
            if mask.any():
                losses.append(np.mean(np.abs(prediction[mask] - truth[mask])))
        return float(0.65 * np.mean(losses) + 0.35 * np.mean(np.abs(prediction - truth)))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=20260825))
    study.optimize(objective, n_trials=120, show_progress_bar=False)
    base_simulator = GatedTransportSimulator(study.best_params)
    selection_registry = fit_membrane_registry(base_simulator, train_rows)
    simulator = GatedTransportSimulator(study.best_params, selection_registry)
    all_results, physics, features = evaluate_physics(simulator, rows)

    lower = np.quantile(features[train_idx], 0.01, axis=0)
    upper = np.quantile(features[train_idx], 0.99, axis=0)
    (best_name, best_weighting, best_floor, best_protection, best_cap,
     best_val_mae) = (
        None, None, 0.0, 0.0, 80.0, float("inf")
    )
    candidate_diagnostics = []
    for candidate_name, candidate in residual_candidates().items():
        for weighting in ("uniform", "band_balanced"):
            weights = residual_sample_weights(actual[train_idx], weighting)
            candidate.fit(
                features[train_idx], actual[train_idx] - physics[train_idx],
                sample_weight=weights,
            )
            raw_val = candidate.predict(features[val_idx])
            candidate_best = float("inf")
            candidate_floor = 0.0
            candidate_protection = 0.0
            candidate_cap = 80.0
            for floor in np.linspace(0.0, 1.0, 21):
                for protection in np.linspace(0.0, 1.0, 6):
                    for cap in (10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 60.0, 80.0):
                        prediction = validation_prediction(
                            raw_val, val_idx, features, physics, all_results,
                            lower, upper, float(floor), float(protection), cap,
                        )
                        mae = float(np.mean(np.abs(
                            prediction - actual[val_idx]
                        )))
                        if mae < candidate_best:
                            candidate_best = mae
                            candidate_floor = float(floor)
                            candidate_protection = float(protection)
                            candidate_cap = cap
            candidate_diagnostics.append({
                "algorithm": candidate_name, "weighting": weighting,
                "validation_mae": candidate_best,
                "gate_floor": candidate_floor,
                "upper_tail_protection": candidate_protection,
                "correction_cap": candidate_cap,
            })
            if candidate_best < best_val_mae:
                (best_name, best_weighting, best_floor, best_protection, best_cap,
                 best_val_mae) = (
                    candidate_name, weighting, candidate_floor,
                    candidate_protection, candidate_cap, candidate_best
                )

    trainval_rows = [rows[i] for i in trainval_idx]
    final_registry = fit_membrane_registry(base_simulator, trainval_rows)
    final_simulator = GatedTransportSimulator(study.best_params, final_registry)
    final_results, final_physics, final_features = evaluate_physics(
        final_simulator, rows
    )
    final_model = residual_candidates()[best_name]
    final_model.fit(
        final_features[trainval_idx],
        actual[trainval_idx] - final_physics[trainval_idx],
        sample_weight=residual_sample_weights(
            actual[trainval_idx], best_weighting
        ),
    )
    payload = {
        "version": "independent-gated-v2", "model": final_model,
        "feature_names": HYBRID_FEATURES, "physics_parameters": study.best_params,
        "membrane_registry": final_registry,
        "feature_lower": np.quantile(final_features[trainval_idx], 0.01, axis=0),
        "feature_upper": np.quantile(final_features[trainval_idx], 0.99, axis=0),
        "residual_gate_floor": best_floor, "correction_cap": best_cap,
        "upper_tail_residual_protection": best_protection,
        "residual_correction_cap": best_cap,
        "residual_algorithm": best_name, "residual_weighting": best_weighting,
    }
    joblib.dump(payload, MODEL_PATH)
    predictor = IndependentGatedHybrid(payload)

    test_rows = [rows[i] for i in test_idx]
    test_details = [predictor.predict(row["smiles"], return_details=True, **row["conditions"]) for row in test_rows]
    test_physics = np.asarray([item["physics_prediction"] for item in test_details])
    test_hybrid = np.asarray([item["prediction"] for item in test_details])
    test_actual = actual[test_idx]
    existing_test = old_hybrid_predictions(test_rows)
    pd.DataFrame({
        "SMILES": [row["smiles"] for row in test_rows],
        "Compound": [row["name"] for row in test_rows],
        "Membrane": [row["membrane"] for row in test_rows],
        "Actual": test_actual, "NewPhysics": test_physics,
        "NewHybrid": test_hybrid, "ExistingHybrid": existing_test,
        "ResidualGate": [item["residual_gate"] for item in test_details],
        "EquationStatus": [item["equation_status"] for item in test_details],
    }).to_csv(HOLDOUT_PATH, index=False)

    external_rows = load_external_rows()
    external_details = [predictor.predict(row["smiles"], return_details=True, **row["conditions"]) for row in external_rows]
    external_actual = np.asarray([row["actual"] for row in external_rows])
    external_physics = np.asarray([item["physics_prediction"] for item in external_details])
    external_hybrid = np.asarray([item["prediction"] for item in external_details])
    existing_external = old_hybrid_predictions(external_rows)
    pd.DataFrame({
        "Compound": [row["name"] for row in external_rows],
        "Membrane": [row["membrane"] for row in external_rows],
        "Actual": external_actual, "NewPhysics": external_physics,
        "NewHybrid": external_hybrid, "ExistingHybrid": existing_external,
        "ResidualGate": [item["residual_gate"] for item in external_details],
        "EquationStatus": [item["equation_status"] for item in external_details],
    }).to_csv(EXTERNAL_PATH, index=False)

    result = {
        "architecture": "independent validated condition-gated parallel-flux physics plus guarded residual",
        "data_audit": data_audit,
        "split": {"train_rows": len(train_idx), "validation_rows": len(val_idx), "test_rows": len(test_idx),
                  "train_molecules": len(set(groups[train_idx])), "validation_molecules": len(set(groups[val_idx])),
                  "test_molecules": len(set(groups[test_idx]))},
        "physics_optimization": {"trials": len(study.trials), "best_objective": study.best_value,
                                 "parameters": study.best_params},
        "residual_algorithm": best_name,
        "residual_weighting": best_weighting,
        "residual_candidates": candidate_diagnostics,
        "membrane_registry": {
            "selection_membranes": len(selection_registry),
            "final_membranes": len(final_registry),
            "final_entries": final_registry,
        },
        "residual_gate_floor": best_floor, "validation_mae": best_val_mae,
        "upper_tail_residual_protection": best_protection,
        "residual_correction_cap": best_cap,
        "holdout": {"new_physics": metrics(test_actual, test_physics),
                    "new_hybrid": metrics(test_actual, test_hybrid),
                    "existing_hybrid_same_rows": metrics(test_actual, existing_test),
                    "by_band": band_metrics(test_actual, test_physics, test_hybrid, existing_test)},
        "external": {"new_physics": metrics(external_actual, external_physics),
                     "new_hybrid": metrics(external_actual, external_hybrid),
                     "existing_hybrid_same_rows": metrics(external_actual, existing_external),
                     "by_band": band_metrics(external_actual, external_physics, external_hybrid, existing_external)},
        "status_counts_holdout": pd.Series([x["equation_status"] for x in test_details]).value_counts().to_dict(),
        "promote": metrics(test_actual, test_hybrid)["mae"] <= metrics(test_actual, existing_test)["mae"]
                   and metrics(external_actual, external_hybrid)["mae"] <= metrics(external_actual, existing_external)["mae"],
        "seconds": round(time.time() - started, 1),
    }
    with open(RESULT_PATH, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
