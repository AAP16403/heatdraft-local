"""Run bounded inverse calibration for one membrane/reference group."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inverse_calibration import BoundedInverseCalibrator
from simulate_removal import OmniMembraneSimulator


def number(value, default=None):
    try:
        value = float(value)
        return default if not math.isfinite(value) else value
    except (TypeError, ValueError):
        return default


def observations(frame):
    output = []
    for _, row in frame.iterrows():
        mw = number(row.get("Compound Mw (g/mol)"), 200.0) or 200.0
        concentration = number(row.get("Initial concentration of compound (mg/L)"), 10.0) or 10.0
        pressure = number(row.get("Pressure (kPa)"))
        output.append({
            "smiles": str(row["SMILES"]),
            "actual": float(row["Removal rate (%)"]),
            "uncertainty": 5.0,
            "conditions": {
                "C_feed": max(concentration / mw, 1e-3),
                "pore_radius_nm": number(row.get("MB pore radius rp (nm)")),
                "pressure_bar": pressure / 100.0 if pressure else None,
                "membrane_zeta_mv": number(row.get("MB zeta potential (mV)")),
                "solute_charge": number(row.get("Compound charge")),
                "contact_angle_deg": number(row.get("MB contact angle (°)")),
                "pka": number(row.get("pKa1 ")),
                "pH": number(row.get("pH")),
                "solute_charge_is_effective": True,
            },
        })
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--membrane")
    parser.add_argument("--reference")
    parser.add_argument("--max-rows", type=int, default=12)
    parser.add_argument("--sobol", type=int, default=64)
    parser.add_argument("--starts", type=int, default=4)
    parser.add_argument(
        "--parameters",
        default="defect_fraction,pore_scale,donnan_screening",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "results" / "missing_parameter_group_calibration.json"),
    )
    args = parser.parse_args()

    frame = pd.read_excel(ROOT / "data" / "Nature paper.xlsx", header=1)
    frame = frame.dropna(subset=["SMILES", "Removal rate (%)", "Reference", "Name of MB"])
    if args.membrane:
        frame = frame[frame["Name of MB"].astype(str) == args.membrane]
    if args.reference:
        frame = frame[frame["Reference"].astype(str) == args.reference]
    if frame.empty:
        raise ValueError("No rows match the requested membrane/reference")

    if not args.membrane and not args.reference:
        counts = frame.groupby(["Reference", "Name of MB"]).size().sort_values(ascending=False)
        reference, membrane = counts.index[0]
        frame = frame[
            (frame["Reference"] == reference) & (frame["Name of MB"] == membrane)
        ]
    frame = frame.head(max(1, args.max_rows))
    obs = observations(frame)

    simulator = OmniMembraneSimulator(
        feed_pressure_bar=10.0,
        pore_radius_nm=0.4,
        missing_parameter_policy="legacy",
        n_quad=8,
    )
    names = [name.strip() for name in args.parameters.split(",") if name.strip()]
    result = BoundedInverseCalibrator(simulator, names).fit(
        obs,
        sobol_candidates=args.sobol,
        starts=args.starts,
        maxiter=60,
    )
    payload = {
        "group": {
            "reference": str(frame.iloc[0]["Reference"]),
            "membrane": str(frame.iloc[0]["Name of MB"]),
            "rows": len(frame),
        },
        "result": result.to_dict(),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
