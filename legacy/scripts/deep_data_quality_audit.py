"""Deep chemistry and condition-grain audit for the Nature RO/NF workbook."""

import json
import math

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors


SOURCE = "data/Nature paper.xlsx"
SUMMARY = "results/deep_data_quality_audit.json"
IDENTITY_ROWS = "results/chemical_identity_anomalies.csv"
CONTRADICTION_ROWS = "results/condition_aware_contradictions.csv"

SMILES = "SMILES"
NAME = "Types of contaminants"
MW = "Compound Mw (g/mol)"
TARGET = "Removal rate (%)"


def _number(series):
    return pd.to_numeric(series, errors="coerce")


def _rate(count, denominator):
    return round(100.0 * count / denominator, 3) if denominator else 0.0


def main():
    frame = pd.read_excel(SOURCE, header=1)
    model_frame = frame.dropna(subset=[SMILES, TARGET]).copy()
    model_frame[SMILES] = model_frame[SMILES].astype(str).str.strip()
    model_frame[NAME] = model_frame[NAME].astype(str).str.strip()
    n = len(model_frame)

    canonical, calculated_mw, valid = [], [], []
    for smiles in model_frame[SMILES]:
        molecule = Chem.MolFromSmiles(smiles)
        valid.append(molecule is not None)
        canonical.append(Chem.MolToSmiles(molecule) if molecule is not None else None)
        calculated_mw.append(Descriptors.MolWt(molecule) if molecule is not None else np.nan)
    model_frame["canonical_smiles"] = canonical
    model_frame["smiles_valid"] = valid
    model_frame["calculated_mw"] = calculated_mw
    model_frame["supplied_mw"] = _number(model_frame[MW])
    model_frame["mw_absolute_difference"] = (
        model_frame["supplied_mw"] - model_frame["calculated_mw"]
    ).abs()
    model_frame["mw_relative_difference"] = (
        model_frame["mw_absolute_difference"]
        / model_frame[["supplied_mw", "calculated_mw"]].mean(axis=1)
    )
    model_frame["identity_severity"] = np.select(
        [
            ~model_frame["smiles_valid"],
            (model_frame["mw_absolute_difference"] > 20)
            & (model_frame["mw_relative_difference"] > 0.10),
            (model_frame["mw_absolute_difference"] > 5)
            & (model_frame["mw_relative_difference"] > 0.05),
        ],
        ["critical_invalid_smiles", "high_mw_mismatch", "medium_mw_mismatch"],
        default="pass",
    )

    identity = model_frame[model_frame["identity_severity"] != "pass"].copy()
    identity_columns = [
        NAME, "Name of MB", SMILES, "canonical_smiles", "supplied_mw",
        "calculated_mw", "mw_absolute_difference", "mw_relative_difference",
        "identity_severity", TARGET, "Reference",
    ]
    identity[identity_columns].to_csv(IDENTITY_ROWS, index=False)

    # Entity consistency: one normalized name should not silently represent
    # multiple structures, and one structure should not acquire unrelated names.
    name_structure = (
        model_frame[model_frame["smiles_valid"]]
        .groupby(NAME)["canonical_smiles"].nunique().sort_values(ascending=False)
    )
    structure_name = (
        model_frame[model_frame["smiles_valid"]]
        .groupby("canonical_smiles")[NAME].nunique().sort_values(ascending=False)
    )

    # Reproduce the current coarse contradiction test.
    model_frame["pore_round"] = _number(
        model_frame["MB pore radius rp (nm)"]
    ).round(2)
    coarse = (
        model_frame.groupby([SMILES, "pore_round"], dropna=False)[TARGET]
        .agg(["min", "max", "count"]).reset_index()
    )
    coarse["spread"] = coarse["max"] - coarse["min"]
    coarse_bad = coarse[(coarse["count"] > 1) & (coarse["spread"] > 30)].copy()

    # Condition-aware key. Rounding tolerances prevent irrelevant floating noise
    # while retaining membrane/study and operating-state differences.
    grouping = {
        "membrane": model_frame["Name of MB"].astype(str).str.strip().str.upper(),
        "membrane_type": model_frame["Type of MB"].astype(str).str.strip().str.upper(),
        "pore": _number(model_frame["MB pore radius rp (nm)"]).round(2),
        "pressure": _number(model_frame["Pressure (kPa)"]).round(0),
        "pH": _number(model_frame["pH"]).round(1),
        "concentration": _number(
            model_frame["Initial concentration of compound (mg/L)"]
        ).round(3),
        "time": _number(model_frame["Measurement time (min)"]).round(0),
        "reference": model_frame["Reference"].astype(str).str.strip(),
    }
    for name, values in grouping.items():
        model_frame[f"key_{name}"] = values
    condition_keys = [SMILES] + [f"key_{name}" for name in grouping]
    aware = (
        model_frame.groupby(condition_keys, dropna=False)[TARGET]
        .agg(["min", "max", "count"]).reset_index()
    )
    aware["spread"] = aware["max"] - aware["min"]
    aware_bad = aware[(aware["count"] > 1) & (aware["spread"] > 30)].copy()
    aware_bad.to_csv(CONTRADICTION_ROWS, index=False)

    # Missingness of inputs that activate or materially constrain mechanisms.
    important = [
        "Compound stokes radius rs (nm)", "Compound charge", "Compound log K ow",
        "pKa1 ", "log D (pH=7.4)", "WS (mg/L)", "E", "S", "A", "B", "V",
        "MB pore radius rp (nm)", "MB contact angle (°)",
        "MB zeta potential (mV)", "Pressure (kPa)", "Measurement time (min)",
        "Initial concentration of compound (mg/L)", "pH", "Reference",
    ]
    missingness = {}
    for column in important:
        missing = int(model_frame[column].isna().sum())
        missingness[column] = {
            "missing_rows": missing,
            "missing_rate_pct": _rate(missing, n),
        }

    target = _number(model_frame[TARGET])
    pore = _number(model_frame["MB pore radius rp (nm)"])
    pressure = _number(model_frame["Pressure (kPa)"])
    ph = _number(model_frame["pH"])
    angle = _number(model_frame["MB contact angle (°)"])
    ranges = {
        "rejection_outside_0_100": int(((target < 0) | (target > 100)).sum()),
        "nonpositive_pore_radius": int((pore <= 0).sum()),
        "nonpositive_pressure": int((pressure <= 0).sum()),
        "pH_outside_0_14": int(((ph < 0) | (ph > 14)).sum()),
        "contact_angle_outside_0_180": int(((angle < 0) | (angle > 180)).sum()),
    }

    exact_duplicates = int(model_frame.duplicated().sum())
    summary = {
        "source": SOURCE,
        "grain_assumption": "one compound–membrane–condition–reference rejection observation",
        "profile": {
            "source_rows": int(len(frame)),
            "model_eligible_rows": n,
            "columns": int(len(frame.columns)),
            "unique_names": int(model_frame[NAME].nunique()),
            "unique_raw_smiles": int(model_frame[SMILES].nunique()),
            "unique_canonical_smiles": int(model_frame["canonical_smiles"].nunique()),
            "exact_duplicate_rows": exact_duplicates,
            "exact_duplicate_rate_pct": _rate(exact_duplicates, n),
        },
        "chemical_identity": {
            "invalid_smiles_rows": int((~model_frame["smiles_valid"]).sum()),
            "high_mw_mismatch_rows": int((model_frame["identity_severity"] == "high_mw_mismatch").sum()),
            "medium_mw_mismatch_rows": int((model_frame["identity_severity"] == "medium_mw_mismatch").sum()),
            "affected_unique_names": int(identity[NAME].nunique()),
            "names_with_multiple_structures": {
                str(name): int(count) for name, count in name_structure[name_structure > 1].items()
            },
            "structures_with_multiple_names_count": int((structure_name > 1).sum()),
            "artifact": IDENTITY_ROWS,
        },
        "contradictions": {
            "coarse_groups": int(len(coarse_bad)),
            "coarse_rows": int(coarse_bad["count"].sum()),
            "condition_aware_groups": int(len(aware_bad)),
            "condition_aware_rows": int(aware_bad["count"].sum()),
            "coarse_rows_removed_after_condition_matching_pct": round(
                100.0 * (1.0 - aware_bad["count"].sum() / coarse_bad["count"].sum())
                if coarse_bad["count"].sum() else 0.0,
                3,
            ),
            "condition_aware_artifact": CONTRADICTION_ROWS,
        },
        "missingness": missingness,
        "range_validity": ranges,
    }
    with open(SUMMARY, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
