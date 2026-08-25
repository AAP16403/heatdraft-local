"""Trace large hybrid holdout errors through the RO/NF equation graph."""

import json
import itertools
import math
import types

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from hybrid_rejection import HybridRejectionPredictor
from train_hybrid_residual import _main_rows


MODEL = "models/hybrid_residual_model.joblib"
ROW_OUTPUT = "results/equation_failure_trace_rows.csv"
RESULT_OUTPUT = "results/equation_failure_trace.json"


def _simulate(simulator, row, **overrides):
    conditions = dict(row["conditions"])
    conditions.pop("membrane_type", None)
    conditions.update(overrides)
    return simulator.simulate_mode_RO(
        row["smiles"], verbose=False, return_internals=True, **conditions
    )


def _patched_prediction(simulator, row, method, replacement):
    original = getattr(simulator, method)
    setattr(simulator, method, types.MethodType(replacement, simulator))
    try:
        return _simulate(simulator, row)[0]
    finally:
        setattr(simulator, method, original)


BARRIERS = ("steric", "donnan", "dielectric", "dehydration")


def _coalition_prediction(simulator, row, active):
    """Evaluate a coalition of active barriers for Shapley attribution."""
    originals = {
        name: getattr(simulator, name) for name in (
            "orientational_partition", "donnan_exclusion",
            "dielectric_exclusion", "dehydration_barrier",
        )
    }
    try:
        if "steric" not in active:
            simulator.orientational_partition = types.MethodType(
                lambda self, a, b, r_p, shear, creep, n_quad=None: (1.0, 0.0, 0.0),
                simulator,
            )
        if "donnan" not in active:
            simulator.donnan_exclusion = types.MethodType(
                lambda self, z, C, X, ionic_strength_mM=None: 1.0, simulator
            )
        if "dielectric" not in active:
            simulator.dielectric_exclusion = types.MethodType(
                lambda self, z, r, tpsa, mw, e_pore, e_bulk: (1.0, z), simulator
            )
        if "dehydration" not in active:
            simulator.dehydration_barrier = types.MethodType(
                lambda self, r_s, r_hyd, r_p, hbd, hba, mw: 1.0, simulator
            )
        return _simulate(simulator, row)[0]
    finally:
        for name, method in originals.items():
            setattr(simulator, name, method)


def _barrier_shapley(simulator, row):
    values = {}
    barrier_set = set(BARRIERS)
    for size in range(len(BARRIERS) + 1):
        for subset in itertools.combinations(BARRIERS, size):
            values[frozenset(subset)] = _coalition_prediction(
                simulator, row, set(subset)
            )
    n = len(BARRIERS)
    shapley = {}
    for barrier in BARRIERS:
        contribution = 0.0
        others = barrier_set - {barrier}
        for size in range(n):
            for subset_tuple in itertools.combinations(others, size):
                subset = frozenset(subset_tuple)
                weight = (
                    math.factorial(size) * math.factorial(n - size - 1)
                    / math.factorial(n)
                )
                contribution += weight * (
                    values[subset | {barrier}] - values[subset]
                )
        shapley[barrier] = contribution
    return values[frozenset()], values[frozenset(BARRIERS)], shapley


def _metrics(frame, column):
    error = frame[column] - frame["actual"]
    return {
        "mae": round(float(error.abs().mean()), 4),
        "bias": round(float(error.mean()), 4),
        "improvement_vs_physics_mae": round(
            float(frame["physics_abs_error"].mean() - error.abs().mean()), 4
        ),
    }


def main():
    payload = joblib.load(MODEL)
    predictor = HybridRejectionPredictor(payload)
    simulator = predictor.simulator
    rows, features = _main_rows(simulator)
    actual = np.asarray([row["actual"] for row in rows])
    groups = np.asarray([row["canonical_smiles"] for row in rows])
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    _, test_idx = next(split.split(features, actual, groups=groups))

    output = []
    for index in test_idx:
        row = rows[index]
        details = predictor.predict(
            row["smiles"], return_details=True, **row["conditions"]
        )
        if abs(details["prediction"] - row["actual"]) <= 20.0:
            continue
        physics, internals = _simulate(simulator, row)
        mw, radius, estimated_charge, logp, asphericity, hbd, hba, tpsa, ecc, arom = (
            simulator.estimate_molecule(row["smiles"])
        )
        pore = row["conditions"].get("pore_radius_nm") or simulator.r_p * 1e9

        no_donnan = _patched_prediction(
            simulator, row, "donnan_exclusion",
            lambda self, z, C, X, ionic_strength_mM=None: 1.0,
        )
        no_dielectric = _patched_prediction(
            simulator, row, "dielectric_exclusion",
            lambda self, z, r, tpsa, mw, e_pore, e_bulk: (1.0, z),
        )
        no_dehydration = _patched_prediction(
            simulator, row, "dehydration_barrier",
            lambda self, r_s, r_hyd, r_p, hbd, hba, mw: 1.0,
        )
        no_steric = _patched_prediction(
            simulator, row, "orientational_partition",
            lambda self, a, b, r_p, shear, creep, n_quad=None: (1.0, 0.0, 0.0),
        )

        original_hydro = simulator.p["hydro_gain"]
        hydro_predictions = {}
        try:
            for gain in (1e-5, 1e-4, 1e-3):
                simulator.p["hydro_gain"] = gain
                hydro_predictions[f"hydro_gain_{gain:g}"] = _simulate(simulator, row)[0]
        finally:
            simulator.p["hydro_gain"] = original_hydro

        scenarios = {
            "pore_scale_1_25": _simulate(simulator, row, inferred_pore_scale=1.25)[0],
            "pore_scale_1_50": _simulate(simulator, row, inferred_pore_scale=1.50)[0],
            "defect_0_10": _simulate(simulator, row, defect_fraction=0.10)[0],
            "defect_0_20": _simulate(simulator, row, defect_fraction=0.20)[0],
            "donnan_screening_0_10": _simulate(simulator, row, donnan_screening=0.10)[0],
            "polymer_perm_x10": _simulate(
                simulator, row, polymer_permeability_multiplier=10.0
            )[0],
            **hydro_predictions,
        }
        scenario_errors = {name: abs(value - row["actual"]) for name, value in scenarios.items()}
        best_scenario = min(scenario_errors, key=scenario_errors.get)
        no_barriers, all_barriers, shapley = _barrier_shapley(simulator, row)
        output.append({
            "smiles": row["smiles"], "compound": row["name"],
            "membrane": row["membrane"], "membrane_type": row["membrane_type"],
            "actual": row["actual"], "physics": physics,
            "hybrid": details["prediction"],
            "physics_abs_error": abs(physics - row["actual"]),
            "hybrid_abs_error": abs(details["prediction"] - row["actual"]),
            "ml_correction": details["applied_correction"],
            "mw": mw, "logp": logp, "tpsa": tpsa,
            "radius_to_pore": radius * 1e9 / max(pore, 1e-12),
            "effective_charge_input": row["conditions"].get("solute_charge"),
            "phi_steric": internals["phi_steric"],
            "phi_donnan": internals["phi_donnan"],
            "phi_dielectric": internals["phi_diel"],
            "phi_dehydration": internals["phi_dehyd"],
            "steric_removal_effect": physics - no_steric,
            "donnan_removal_effect": physics - no_donnan,
            "dielectric_removal_effect": physics - no_dielectric,
            "dehydration_removal_effect": physics - no_dehydration,
            "rejection_without_four_barriers": no_barriers,
            "rejection_with_four_barriers": all_barriers,
            "shapley_steric": shapley["steric"],
            "shapley_donnan": shapley["donnan"],
            "shapley_dielectric": shapley["dielectric"],
            "shapley_dehydration": shapley["dehydration"],
            **scenarios,
            "best_single_counterfactual": best_scenario,
            "best_counterfactual_abs_error": scenario_errors[best_scenario],
        })

    frame = pd.DataFrame(output)
    frame.to_csv(ROW_OUTPUT, index=False)
    scenario_columns = [
        "pore_scale_1_25", "pore_scale_1_50", "defect_0_10", "defect_0_20",
        "donnan_screening_0_10", "polymer_perm_x10",
        "hydro_gain_1e-05", "hydro_gain_0.0001", "hydro_gain_0.001",
    ]
    summary = {
        "definition": "existing-hybrid holdout rows with absolute error >20 points",
        "n_rows": int(len(frame)),
        "n_molecules": int(frame["smiles"].nunique()),
        "overprediction_rows": int((frame["hybrid"] > frame["actual"]).sum()),
        "equation_parameters_of_interest": {
            name: payload["physics_params"][name]
            for name in ["hydro_gain", "ion_hydration", "reject_gain", "pore_scale"]
        },
        "baseline": {
            "physics": _metrics(frame, "physics"),
            "hybrid": _metrics(frame, "hybrid"),
        },
        "counterfactuals": {
            name: _metrics(frame, name) for name in scenario_columns
        },
        "median_partition_factors": {
            name: round(float(frame[name].median()), 6)
            for name in ["phi_steric", "phi_donnan", "phi_dielectric", "phi_dehydration"]
        },
        "median_removal_effect_points": {
            name: round(float(frame[name].median()), 4)
            for name in ["steric_removal_effect", "donnan_removal_effect",
                         "dielectric_removal_effect", "dehydration_removal_effect"]
        },
        "mean_shapley_barrier_contribution_points": {
            name: round(float(frame[f"shapley_{name}"].mean()), 4)
            for name in BARRIERS
        },
        "median_shapley_barrier_contribution_points": {
            name: round(float(frame[f"shapley_{name}"].median()), 4)
            for name in BARRIERS
        },
        "mean_rejection_without_four_barriers": round(
            float(frame["rejection_without_four_barriers"].mean()), 4
        ),
        "best_counterfactual_counts": frame["best_single_counterfactual"].value_counts().to_dict(),
        "row_artifact": ROW_OUTPUT,
    }
    with open(RESULT_OUTPUT, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
