"""Test whether measured physical inputs and fitted shared parameters rescue rejection.

The experiment is deliberately prediction-oriented:
1. split by literature reference (no paper appears in both train and test),
2. compare the existing core-input calculation with all measured inputs,
3. fit four shared, bounded transport coefficients on train references only,
4. freeze them and score the untouched test references.

This is not per-row curve fitting.  A parameter set that only improves training
but not the reference-held-out test set is evidence of non-transferability.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from simulate_removal import OmniMembraneSimulator


TARGET = "Removal rate (%)"
SMILES = "SMILES"
REFERENCE = "Reference"
PARAM_BOUNDS = {
    # Effective pore geometry, electrostatic strength, defect/PSD softening,
    # and hydrophobic polymer bypass are the four dominant failure hypotheses.
    "pore_scale": (0.70, 2.00),
    "donnan_scale": (0.05, 2.50),
    "reject_gain": (0.30, 1.50),
    "hydro_gain": (0.00, 3.00),
}
PARAM_NAMES = list(PARAM_BOUNDS)


def number(value, default=None):
    try:
        result = float(value)
        return default if not math.isfinite(result) else result
    except (TypeError, ValueError):
        return default


def load_rows():
    source = ROOT / "data" / "Nature paper.xlsx"
    frame = pd.read_excel(source, header=1)
    frame = frame.dropna(subset=[SMILES, TARGET, REFERENCE]).copy()
    rows = []
    for row_id, r in frame.iterrows():
        mw = number(r.get("Compound Mw (g/mol)"), 200.0) or 200.0
        concentration_mg_l = number(r.get("Initial concentration of compound (mg/L)"), 10.0) or 10.0
        pressure_kpa = number(r.get("Pressure (kPa)"))
        rows.append({
            "row_id": int(row_id),
            "reference": str(r[REFERENCE]),
            "membrane": str(r.get("Name of MB", "unknown")),
            "membrane_type": str(r.get("Type of MB", "unknown")),
            "smiles": str(r[SMILES]),
            "actual": float(r[TARGET]),
            "core": {
                "C_feed": max(concentration_mg_l / mw, 1e-3),
                "pore_radius_nm": number(r.get("MB pore radius rp (nm)")),
                "pressure_bar": pressure_kpa / 100.0 if pressure_kpa else None,
                "membrane_zeta_mv": number(r.get("MB zeta potential (mV)")),
                "solute_charge": number(r.get("Compound charge")),
            },
            "advanced": {
                "contact_angle_deg": number(r.get("MB contact angle (°)")),
                "pka": number(r.get("pKa1 ")),
                "pH": number(r.get("pH")),
                "WS_mg_L": number(r.get("WS (mg/L)")),
                "abraham_E": number(r.get("E")),
                "abraham_S": number(r.get("S")),
                "abraham_A": number(r.get("A")),
                "abraham_B": number(r.get("B")),
                "abraham_V": number(r.get("V")),
                "membrane_charge_density_molm3": number(r.get("MB volume charge density, δm (mol·m-3)")),
                "stokes_radius_nm": number(r.get("Compound stokes radius rs (nm)")),
                "diffusion_coeff_m2s": (
                    number(r.get("Diffusion coefficient (cm2·s-1)")) * 1e-4
                    if number(r.get("Diffusion coefficient (cm2·s-1)")) is not None
                    else None
                ),
                "solute_density_gcm3": number(r.get("Density (g·cm-3)")),
                "log_d_55": number(r.get("log D (pH=5.5)")),
                "log_d_74": number(r.get("log D (pH=7.4)")),
                "min_projection_nm": (
                    number(r.get("Min projection (Å)")) / 10.0
                    if number(r.get("Min projection (Å)")) is not None else None
                ),
                "max_projection_nm": (
                    number(r.get("Max projection (Å)")) / 10.0
                    if number(r.get("Max projection (Å)")) is not None else None
                ),
                "delta_gs_m": number(r.get("∆Gs-m (J·m-2)")),
                "surface_tension_solute": number(r.get("Surface tension γs (dyne·cm-1) ")),
                "surface_energy_membrane": number(r.get("MB surface energy, γm (J·m-2)")),
                "rms_roughness_nm": number(r.get("RMS roughness (nm)")),
                "measurement_time_min": number(r.get("Measurement time (min)")),
                "mwco_da": number(r.get("MB MWCO (Da)")),
            },
        })
    return rows


def split_by_reference(rows, seed=20260824, test_share=0.25):
    references = sorted({r["reference"] for r in rows})
    rng = np.random.default_rng(seed)
    rng.shuffle(references)
    n_test = max(1, round(len(references) * test_share))
    test_refs = set(references[:n_test])
    train = [r for r in rows if r["reference"] not in test_refs]
    test = [r for r in rows if r["reference"] in test_refs]
    return train, test, sorted(test_refs)


def predict(sim, rows, advanced):
    predictions = np.empty(len(rows), dtype=float)
    for index, row in enumerate(rows):
        kwargs = dict(row["core"])
        if advanced:
            kwargs.update(row["advanced"])
        try:
            predictions[index] = sim.simulate_mode_RO(
                row["smiles"], verbose=False, solute_charge_is_effective=True, **kwargs
            )
        except Exception:
            predictions[index] = np.nan
    return predictions


def metrics(actual, predicted):
    mask = np.isfinite(actual) & np.isfinite(predicted)
    actual = actual[mask]
    predicted = predicted[mask]
    error = predicted - actual
    denominator = np.sum((actual - np.mean(actual)) ** 2)
    return {
        "n": int(mask.sum()),
        "mae": round(float(np.mean(np.abs(error))), 4),
        "rmse": round(float(np.sqrt(np.mean(error ** 2))), 4),
        "bias": round(float(np.mean(error)), 4),
        "r2": round(float(1.0 - np.sum(error ** 2) / denominator), 4) if denominator else None,
        "within_20_pct": round(float(np.mean(np.abs(error) <= 20.0) * 100.0), 2),
    }


def band_metrics(actual, predicted):
    output = []
    for low, high in ((0, 20), (20, 40), (40, 60), (60, 80), (80, 101)):
        mask = (actual >= low) & (actual < high) & np.isfinite(predicted)
        if mask.any():
            output.append({"band": f"{low}-{min(high, 100)}", **metrics(actual[mask], predicted[mask])})
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--maxiter", type=int, default=6)
    parser.add_argument("--popsize", type=int, default=5)
    parser.add_argument("--fit-rows", type=int, default=280)
    args = parser.parse_args()
    started = time.time()

    rows = load_rows()
    train, test, test_refs = split_by_reference(rows)
    simulator = OmniMembraneSimulator(
        feed_pressure_bar=10.0, pore_radius_nm=0.4, n_quad=10
    )
    active_start = dict(simulator.p)

    # Warm the expensive molecular descriptor cache once.
    for smiles in sorted({r["smiles"] for r in rows}):
        try:
            simulator.estimate_molecule(smiles)
        except Exception:
            pass

    y_train = np.array([r["actual"] for r in train], dtype=float)
    y_test = np.array([r["actual"] for r in test], dtype=float)
    simulator.set_params(active_start)
    core_train = predict(simulator, train, advanced=False)
    core_test = predict(simulator, test, advanced=False)
    full_train = predict(simulator, train, advanced=True)
    full_test = predict(simulator, test, advanced=True)

    # Stratify the optimizer sample by measured rejection so low-rejection
    # failures are not drowned out by the dominant 80-100% band.
    rng = np.random.default_rng(20260824)
    sampled = []
    per_band = max(10, args.fit_rows // 5)
    for low, high in ((0, 20), (20, 40), (40, 60), (60, 80), (80, 101)):
        candidates = [r for r in train if low <= r["actual"] < high]
        if len(candidates) > per_band:
            chosen = rng.choice(len(candidates), size=per_band, replace=False)
            candidates = [candidates[i] for i in chosen]
        sampled.extend(candidates)
    y_fit = np.array([r["actual"] for r in sampled], dtype=float)

    defaults = np.array([active_start[n] for n in PARAM_NAMES], dtype=float)
    scales = np.array([PARAM_BOUNDS[n][1] - PARAM_BOUNDS[n][0] for n in PARAM_NAMES])

    def objective(vector):
        candidate = dict(active_start)
        candidate.update(dict(zip(PARAM_NAMES, map(float, vector))))
        simulator.set_params(candidate)
        prediction = predict(simulator, sampled, advanced=True)
        error = prediction - y_fit
        valid = np.isfinite(error)
        if valid.mean() < 0.95:
            return 1e6
        abs_error = np.abs(error[valid])
        robust = np.mean(np.where(abs_error <= 25, abs_error, 25 + 0.25 * (abs_error - 25)))
        regularization = 0.35 * np.mean(((vector - defaults) / scales) ** 2)
        return float(robust + regularization)

    bounds = [PARAM_BOUNDS[name] for name in PARAM_NAMES]
    result_global = differential_evolution(
        objective,
        bounds,
        seed=20260824,
        maxiter=args.maxiter,
        popsize=args.popsize,
        init="sobol",
        updating="immediate",
        polish=False,
        workers=1,
    )
    result_local = minimize(
        objective,
        result_global.x,
        method="Powell",
        bounds=bounds,
        options={"maxiter": 30, "xtol": 2e-3, "ftol": 2e-3},
    )
    best_vector = result_local.x if result_local.fun < result_global.fun else result_global.x
    fitted = dict(zip(PARAM_NAMES, map(float, best_vector)))
    final_params = dict(active_start)
    final_params.update(fitted)
    simulator.set_params(final_params)
    fitted_train = predict(simulator, train, advanced=True)
    fitted_test = predict(simulator, test, advanced=True)

    scenarios = {
        "core_existing": {
            "train": metrics(y_train, core_train),
            "test": metrics(y_test, core_test),
            "test_bands": band_metrics(y_test, core_test),
        },
        "all_measured_existing": {
            "train": metrics(y_train, full_train),
            "test": metrics(y_test, full_test),
            "test_bands": band_metrics(y_test, full_test),
        },
        "all_measured_fitted_shared": {
            "train": metrics(y_train, fitted_train),
            "test": metrics(y_test, fitted_test),
            "test_bands": band_metrics(y_test, fitted_test),
        },
    }

    prediction_rows = []
    for split_name, subset, core, full, fitted_pred in (
        ("train", train, core_train, full_train, fitted_train),
        ("test", test, core_test, full_test, fitted_test),
    ):
        for row, p_core, p_full, p_fit in zip(subset, core, full, fitted_pred):
            prediction_rows.append({
                "split": split_name,
                "row_id": row["row_id"],
                "reference": row["reference"],
                "membrane": row["membrane"],
                "membrane_type": row["membrane_type"],
                "smiles": row["smiles"],
                "actual": row["actual"],
                "core_existing": p_core,
                "all_measured_existing": p_full,
                "all_measured_fitted_shared": p_fit,
            })

    payload = {
        "question": "Do measured parameters plus shared fitted coefficients make the equations predict unseen references accurately?",
        "split": {
            "method": "literature-reference-disjoint",
            "train_rows": len(train),
            "test_rows": len(test),
            "train_references": len({r['reference'] for r in train}),
            "test_references": len(test_refs),
            "test_reference_names": test_refs,
            "optimizer_fit_rows": len(sampled),
        },
        "optimizer": {
            "algorithm": "bounded differential evolution followed by Powell local refinement",
            "objective": "stratified robust absolute error plus weak parameter regularization",
            "maxiter": args.maxiter,
            "popsize": args.popsize,
            "global_objective": float(result_global.fun),
            "final_objective": float(min(result_global.fun, result_local.fun)),
        },
        "fitted_parameters": fitted,
        "parameter_bounds": PARAM_BOUNDS,
        "scenarios": scenarios,
        "seconds": round(time.time() - started, 1),
    }

    result_dir = ROOT / "results"
    result_dir.mkdir(exist_ok=True)
    json_path = result_dir / "inverse_parameter_validation.json"
    csv_path = result_dir / "inverse_parameter_predictions.csv"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(prediction_rows).to_csv(csv_path, index=False)

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"Saved {json_path}")
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    main()
