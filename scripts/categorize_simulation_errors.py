"""Categorize HeatDraft rejection-simulation errors.

The main-set predictions come from failure_rows.csv, produced by failure_analysis.py
with the calibrated per-row simulator. The external WATRES set is rescored with the
same simulator and its nominal integer charges are pH-speciated explicitly.
"""

import json
import math
import sqlite3

import numpy as np
import pandas as pd

from simulate_removal import OmniMembraneSimulator


MAIN_PATH = "Nature paper.xlsx"
MAIN_RESULTS_PATH = "failure_rows.csv"
EXTERNAL_PATH = "datasets/radjenovic_2008_watres.csv"
OUTPUT_PATH = "simulation_error_categories.json"
DATABASE_PATH = "simulation_error_analysis.db"


def metrics(frame):
    err = frame["pred"] - frame["actual"]
    abs_err = err.abs()
    denom = ((frame["actual"] - frame["actual"].mean()) ** 2).sum()
    return {
        "n": int(len(frame)),
        "mae": round(float(abs_err.mean()), 3),
        "rmse": round(float(np.sqrt((err**2).mean())), 3),
        "bias": round(float(err.mean()), 3),
        "r2": round(float(1.0 - (err**2).sum() / denom), 3)
        if denom > 0
        else None,
        "within_20_pct": round(float((abs_err <= 20).mean() * 100), 1),
    }


def summarize(frame, column, min_n=1):
    rows = []
    for category, part in frame.groupby(column, observed=True, dropna=False):
        if len(part) < min_n:
            continue
        row = {"category": str(category)}
        row.update(metrics(part))
        rows.append(row)
    return sorted(rows, key=lambda row: (-row["mae"], -row["n"]))


def add_categories(frame):
    frame = frame.copy()
    frame["rejection_band"] = pd.cut(
        frame["actual"],
        bins=[-0.001, 20, 40, 60, 80, 100.001],
        labels=["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"],
        right=False,
    )
    frame["charge_class"] = pd.cut(
        frame["charge"],
        bins=[-np.inf, -0.1, 0.1, np.inf],
        labels=["negative", "neutral", "positive"],
        right=False,
    )
    frame["solute_size_band"] = pd.cut(
        frame["r_s_nm"],
        bins=[0, 0.30, 0.35, 0.45, np.inf],
        labels=["<0.30 nm", "0.30–0.35 nm", "0.35–0.45 nm", "≥0.45 nm"],
        right=False,
    )
    frame["pore_band"] = pd.cut(
        frame["rp"],
        bins=[0, 0.25, 0.30, 0.40, np.inf],
        labels=["<0.25 nm", "0.25–0.30 nm", "0.30–0.40 nm", "≥0.40 nm"],
        right=False,
    )
    return frame


def load_main():
    source = pd.read_excel(MAIN_PATH, header=1)
    source = source.dropna(subset=["SMILES", "Removal rate (%)"]).reset_index(drop=True)
    results = pd.read_csv(MAIN_RESULTS_PATH).reset_index(drop=True)
    if len(source) != len(results):
        raise ValueError(
            f"Main source/results row mismatch: {len(source)} versus {len(results)}"
        )

    frame = pd.DataFrame(
        {
            "dataset": "Nature main set",
            "name": source["Types of contaminants"].astype(str),
            "smiles": results["smiles"],
            "membrane": source["Name of MB"].astype(str),
            "membrane_type": source["Type of MB"].astype(str),
            "actual": results["actual"],
            "pred": results["pred"],
            "charge": results["charge"],
            "r_s_nm": results["r_s_nm"],
            "rp": results["rp"],
        }
    )
    return add_categories(frame)


def _number(value, default=None):
    try:
        number = float(value)
        return default if not math.isfinite(number) else number
    except (TypeError, ValueError):
        return default


def load_external():
    source = pd.read_csv(EXTERNAL_PATH)
    sim = OmniMembraneSimulator(feed_pressure_bar=10.0, pore_radius_nm=0.4)
    rows = []
    for _, row in source.iterrows():
        smiles = str(row["SMILES"])
        pred = sim.simulate_mode_RO(
            smiles,
            pore_radius_nm=_number(row["MB pore radius rp (nm)"]),
            pressure_bar=_number(row["Pressure (bar)"]),
            solute_charge=_number(row["Compound charge"]),
            contact_angle_deg=_number(row["MB contact angle (deg)"]),
            pka=_number(row["pKa1"]),
            pH=_number(row["pH"]),
            solute_charge_is_effective=False,
            verbose=False,
        )
        _, radius, _, _, _, _, _, _, _, _ = sim.estimate_molecule(smiles)
        rows.append(
            {
                "dataset": "Radjenović/WATRES external",
                "name": str(row["name"]),
                "smiles": smiles,
                "membrane": str(row["Membrane"]),
                "membrane_type": "NF"
                if "NF" in str(row["Membrane"]).upper()
                else "RO",
                "actual": float(row["Rejection (%)"]),
                "pred": pred,
                "charge": float(row["Compound charge"]),
                "r_s_nm": radius * 1e9,
                "rp": float(row["MB pore radius rp (nm)"]),
            }
        )
    return add_categories(pd.DataFrame(rows))


def worst_rows(frame, count=10):
    rows = frame.assign(
        error=frame["pred"] - frame["actual"],
        absolute_error=(frame["pred"] - frame["actual"]).abs(),
    ).nlargest(count, "absolute_error")
    return [
        {
            "dataset": row.dataset,
            "name": row["name"],
            "membrane": row.membrane,
            "actual": round(float(row.actual), 1),
            "predicted": round(float(row.pred), 1),
            "error": round(float(row.error), 1),
            "absolute_error": round(float(row.absolute_error), 1),
            "failure": "overprediction" if row.error > 0 else "underprediction",
        }
        for _, row in rows.iterrows()
    ]


def main():
    main_set = load_main()
    external = load_external()
    combined = pd.concat([main_set, external], ignore_index=True)

    report = {
        "metric_definition": {
            "error": "predicted rejection minus measured rejection, percentage points",
            "mae": "mean absolute error in rejection percentage points",
            "bias": "mean signed error; positive means overprediction",
        },
        "dataset_summary": [
            {"category": "Nature main set", **metrics(main_set)},
            {"category": "Radjenović/WATRES external", **metrics(external)},
        ],
        "main_rejection_bands": summarize(main_set, "rejection_band"),
        "main_charge_classes": summarize(main_set, "charge_class"),
        "main_solute_size_bands": summarize(main_set, "solute_size_band"),
        "main_pore_bands": summarize(main_set, "pore_band"),
        "main_membrane_types": summarize(main_set, "membrane_type"),
        "main_membranes": summarize(main_set, "membrane", min_n=10),
        "external_membranes": summarize(external, "membrane"),
        "external_rejection_bands": summarize(external, "rejection_band"),
        "worst_main_rows": worst_rows(main_set, 10),
        "worst_external_rows": worst_rows(external, 10),
        "combined_row_count": int(len(combined)),
    }
    rejection_bands = pd.DataFrame(report["main_rejection_bands"]).rename(
        columns={"category": "band", "within_20_pct": "within20"}
    )
    selected_membranes = ["DK", "NF70", "TS80", "XLE440", "UTC60",
                          "CPA3", "BW30", "ESPA1", "LFC1", "SWC1"]
    membrane_ranking = pd.DataFrame(
        [row for row in report["main_membranes"]
         if row["category"] in selected_membranes]
    ).rename(columns={"category": "membrane", "within_20_pct": "within20"})

    category_rows = []
    category_sources = [
        ("Dataset", report["dataset_summary"]),
        ("Membrane type", report["main_membrane_types"]),
        ("Charge", report["main_charge_classes"]),
        ("Solute size", report["main_solute_size_bands"]),
        ("Pore size", report["main_pore_bands"]),
    ]
    for dimension, rows in category_sources:
        for row in rows:
            category_rows.append(
                {
                    "dimension": dimension,
                    "category": row["category"],
                    "n": row["n"],
                    "mae": row["mae"],
                    "bias": row["bias"],
                    "within20": row["within_20_pct"],
                }
            )
    category_summary = pd.DataFrame(category_rows)
    external_membranes = pd.DataFrame(report["external_membranes"]).rename(
        columns={"category": "membrane", "within_20_pct": "within20"}
    )
    worst = pd.DataFrame(
        report["worst_main_rows"][:5] + report["worst_external_rows"][:5]
    ).rename(columns={"name": "compound"})

    # Persist the exact report datasets in SQLite so every rendered chart/table
    # has runnable source SQL rather than prose-only provenance.
    with sqlite3.connect(DATABASE_PATH) as connection:
        rejection_bands.to_sql("rejection_bands", connection, if_exists="replace", index=False)
        membrane_ranking.to_sql("membrane_ranking", connection, if_exists="replace", index=False)
        category_summary.to_sql("category_summary", connection, if_exists="replace", index=False)
        external_membranes.to_sql("external_membranes", connection, if_exists="replace", index=False)
        worst.to_sql("worst_rows", connection, if_exists="replace", index=False)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
