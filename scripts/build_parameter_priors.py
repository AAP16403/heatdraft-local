"""Build hierarchical measured-parameter priors for runtime resolution."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "Nature paper.xlsx"
OUTPUT = ROOT / "models" / "parameter_priors.json"

FIELDS = {
    "pore_radius_nm": ("MB pore radius rp (nm)", 1.0),
    "pressure_bar": ("Pressure (kPa)", 0.01),
    "membrane_zeta_mv": ("MB zeta potential (mV)", 1.0),
    "contact_angle_deg": ("MB contact angle (°)", 1.0),
    "pH": ("pH", 1.0),
    "pka": ("pKa1 ", 1.0),
    "rms_roughness_nm": ("RMS roughness (nm)", 1.0),
    "measurement_time_min": ("Measurement time (min)", 1.0),
    "mwco_da": ("MB MWCO (Da)", 1.0),
}


def summarize(frame):
    result = {}
    for parameter, (column, factor) in FIELDS.items():
        values = pd.to_numeric(frame[column], errors="coerce").dropna().to_numpy() * factor
        if not len(values):
            continue
        confidence = min(0.95, 0.55 + 0.08 * np.log1p(len(values)))
        result[parameter] = {
            "value": float(np.median(values)),
            "low": float(np.quantile(values, 0.10)),
            "high": float(np.quantile(values, 0.90)),
            "confidence": round(float(confidence), 4),
            "n": int(len(values)),
        }
    return result


def grouped(frame, keys, label):
    output = {}
    for key, part in frame.groupby(keys, dropna=False):
        if isinstance(key, tuple):
            normalized = "|".join(str(value).strip() for value in key)
        else:
            normalized = str(key).strip()
        values = summarize(part)
        if values:
            output[normalized] = values
    return output


def main():
    frame = pd.read_excel(SOURCE, header=1)
    frame = frame.dropna(subset=["SMILES", "Name of MB"]).copy()
    payload = {
        "version": 1,
        "source": str(SOURCE.relative_to(ROOT)),
        "compound_membrane": grouped(
            frame, ["Types of contaminants", "Name of MB"], "compound_membrane"
        ),
        "membrane": grouped(frame, "Name of MB", "membrane"),
        "compound": grouped(frame, "Types of contaminants", "compound"),
        "membrane_type": grouped(frame, "Type of MB", "membrane_type"),
        "global": {"default": summarize(frame)},
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
