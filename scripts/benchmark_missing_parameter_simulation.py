"""Benchmark the new missing-parameter RO/NF simulation on the Nature dataset."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from simulate_removal import OmniMembraneSimulator


def number(value, default=None):
    try:
        value = float(value)
        return default if not math.isfinite(value) else value
    except (TypeError, ValueError):
        return default


def row_conditions(row):
    mw = number(row.get("Compound Mw (g/mol)"), 200.0) or 200.0
    concentration = number(row.get("Initial concentration of compound (mg/L)"), 10.0) or 10.0
    pressure = number(row.get("Pressure (kPa)"))
    diffusion = number(row.get("Diffusion coefficient (cm2·s-1)"))
    minimum_projection = number(row.get("Min projection (Å)"))
    maximum_projection = number(row.get("Max projection (Å)"))
    return {
        "C_feed": max(concentration / mw, 1e-3),
        "pore_radius_nm": number(row.get("MB pore radius rp (nm)")),
        "pressure_bar": pressure / 100.0 if pressure else None,
        "membrane_zeta_mv": number(row.get("MB zeta potential (mV)")),
        "solute_charge": number(row.get("Compound charge")),
        "contact_angle_deg": number(row.get("MB contact angle (°)")),
        "pka": number(row.get("pKa1 ")),
        "pH": number(row.get("pH")),
        "WS_mg_L": number(row.get("WS (mg/L)")),
        "abraham_E": number(row.get("E")),
        "abraham_S": number(row.get("S")),
        "abraham_A": number(row.get("A")),
        "abraham_B": number(row.get("B")),
        "abraham_V": number(row.get("V")),
        "membrane_charge_density_molm3": number(
            row.get("MB volume charge density, δm (mol·m-3)")
        ),
        "stokes_radius_nm": number(row.get("Compound stokes radius rs (nm)")),
        "diffusion_coeff_m2s": diffusion * 1e-4 if diffusion is not None else None,
        "solute_density_gcm3": number(row.get("Density (g·cm-3)")),
        "log_d_55": number(row.get("log D (pH=5.5)")),
        "log_d_74": number(row.get("log D (pH=7.4)")),
        "min_projection_nm": minimum_projection / 10.0 if minimum_projection is not None else None,
        "max_projection_nm": maximum_projection / 10.0 if maximum_projection is not None else None,
        "delta_gs_m": number(row.get("∆Gs-m (J·m-2)")),
        "surface_tension_solute": number(row.get("Surface tension γs (dyne·cm-1) ")),
        "surface_energy_membrane": number(row.get("MB surface energy, γm (J·m-2)")),
        "rms_roughness_nm": number(row.get("RMS roughness (nm)")),
        "measurement_time_min": number(row.get("Measurement time (min)")),
        "mwco_da": number(row.get("MB MWCO (Da)")),
        "solute_charge_is_effective": True,
        "parameter_context": {
            "compound_name": str(row.get("Types of contaminants", "")),
            "membrane_name": str(row.get("Name of MB", "")),
            "membrane_type": str(row.get("Type of MB", "")),
            "reference": str(row.get("Reference", "")),
        },
    }


def metrics(actual, prediction):
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    mask = np.isfinite(actual) & np.isfinite(prediction)
    actual, prediction = actual[mask], prediction[mask]
    error = prediction - actual
    denominator = np.sum((actual - np.mean(actual)) ** 2)
    return {
        "n": int(len(actual)),
        "mae": round(float(np.mean(np.abs(error))), 4),
        "rmse": round(float(np.sqrt(np.mean(error ** 2))), 4),
        "bias": round(float(np.mean(error)), 4),
        "r2": round(float(1.0 - np.sum(error ** 2) / denominator), 4) if denominator else None,
        "within_20_pct": round(float(np.mean(np.abs(error) <= 20) * 100), 2),
    }


def grouped_metrics(frame, column, prediction_columns):
    output = []
    for group, part in frame.groupby(column, observed=True, dropna=False):
        record = {"group": str(group), "n": int(len(part))}
        for prediction in prediction_columns:
            record[prediction] = metrics(part["actual"], part[prediction])
        output.append(record)
    return output


def main():
    started = time.time()
    source = pd.read_excel(ROOT / "data" / "Nature paper.xlsx", header=1)
    source = source.dropna(subset=["SMILES", "Removal rate (%)"]).copy().reset_index(drop=True)
    legacy = OmniMembraneSimulator(
        feed_pressure_bar=10.0, pore_radius_nm=0.4,
        learnable_params={}, missing_parameter_policy="legacy", n_quad=10,
    )
    inferred = OmniMembraneSimulator(
        feed_pressure_bar=10.0, pore_radius_nm=0.4,
        learnable_params={}, missing_parameter_policy="infer", n_quad=10,
    )

    records = []
    source_counter = Counter()
    for index, row in source.iterrows():
        conditions = row_conditions(row)
        smiles = str(row["SMILES"])
        try:
            legacy_prediction = legacy.simulate_mode_RO(smiles, verbose=False, **conditions)
        except Exception:
            legacy_prediction = np.nan
        try:
            inferred_prediction = inferred.simulate_mode_RO(smiles, verbose=False, **conditions)
            resolution = inferred.parameter_resolver.serialize(
                inferred._last_parameter_resolution
            )
            source_counter.update(item["source"] for item in resolution.values())
        except Exception:
            inferred_prediction = np.nan
            resolution = {}
        records.append({
            "row_id": int(index),
            "compound": str(row.get("Types of contaminants", "")),
            "membrane": str(row.get("Name of MB", "")),
            "membrane_type": str(row.get("Type of MB", "")),
            "reference": str(row.get("Reference", "")),
            "smiles": smiles,
            "actual": float(row["Removal rate (%)"]),
            "legacy": legacy_prediction,
            "inferred": inferred_prediction,
            "inferred_parameter_sources": json.dumps(
                {name: item["source"] for name, item in resolution.items()},
                ensure_ascii=False,
            ),
        })

    result_frame = pd.DataFrame(records)
    result_frame["actual_band"] = pd.cut(
        result_frame["actual"], [-0.001, 20, 40, 60, 80, 100.001],
        labels=["0-20", "20-40", "40-60", "60-80", "80-100"],
        right=False,
    )

    # Stratified uncertainty audit: up to 20 observations per rejection band.
    rng = np.random.default_rng(20260824)
    audit_indices = []
    for _, part in result_frame.groupby("actual_band", observed=True):
        count = min(20, len(part))
        audit_indices.extend(rng.choice(part.index, size=count, replace=False).tolist())
    interval_records = []
    for index in audit_indices:
        row = source.iloc[index]
        distribution = inferred.simulate_mode_RO_distribution(
            str(row["SMILES"]), samples=16, **row_conditions(row)
        )
        interval = distribution["prediction_interval"]
        actual = float(row["Removal rate (%)"])
        interval_records.append({
            "row_id": int(index),
            "actual": actual,
            "prediction": distribution["prediction"],
            "lower": interval["lower"],
            "upper": interval["upper"],
            "covered": bool(interval["lower"] <= actual <= interval["upper"]),
            "width": interval["upper"] - interval["lower"],
        })
    interval_frame = pd.DataFrame(interval_records)

    payload = {
        "dataset": {
            "source": "data/Nature paper.xlsx",
            "rows": int(len(result_frame)),
            "references": int(result_frame["reference"].nunique()),
            "molecules": int(result_frame["smiles"].nunique()),
            "evaluation_type": "same-dataset descriptive benchmark; not an external holdout",
        },
        "overall": {
            "legacy": metrics(result_frame["actual"], result_frame["legacy"]),
            "inferred": metrics(result_frame["actual"], result_frame["inferred"]),
        },
        "by_rejection_band": grouped_metrics(
            result_frame, "actual_band", ["legacy", "inferred"]
        ),
        "by_membrane_type": grouped_metrics(
            result_frame, "membrane_type", ["legacy", "inferred"]
        ),
        "parameter_source_counts": dict(source_counter),
        "uncertainty_audit": {
            "n": int(len(interval_frame)),
            "nominal_coverage_pct": 80.0,
            "empirical_coverage_pct": round(float(interval_frame["covered"].mean() * 100), 2),
            "median_width": round(float(interval_frame["width"].median()), 4),
            "mean_width": round(float(interval_frame["width"].mean()), 4),
        },
        "seconds": round(time.time() - started, 1),
    }

    result_path = ROOT / "results" / "missing_parameter_simulation_full.csv"
    interval_path = ROOT / "results" / "missing_parameter_uncertainty_audit.csv"
    json_path = ROOT / "results" / "missing_parameter_simulation_detailed.json"
    result_frame.to_csv(result_path, index=False)
    interval_frame.to_csv(interval_path, index=False)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"Saved {json_path}")


if __name__ == "__main__":
    main()
