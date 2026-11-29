"""Benchmark the physics and bounded hybrid models on an external PFAS corpus.

Source
------
Tomsovic et al. (2026), Environmental Science & Technology
DOI: 10.1021/acs.est.6c02287
CC-BY 4.0 source workbook: es6c02287_si_002.xlsx

The workbook reports lower-bound rejection values for observations at the
analytical limit of quantification. Those rows are evaluated with a one-sided
loss and are excluded from ordinary MAE/RMSE/R2.
"""

from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from hybrid_rejection import HybridRejectionPredictor


ROOT = Path(__file__).resolve().parent
SOURCE = (
    ROOT
    / "datasets"
    / "external"
    / "PMC13173650_supplementary"
    / "es6c02287_si_002.xlsx"
)
SMILES_CACHE = ROOT / "datasets" / "external" / "pfas_pubchem_smiles.json"
ROW_OUTPUT = ROOT / "pfas_external_predictions.csv"
RESULT_OUTPUT = ROOT / "pfas_external_results.json"

SOURCE_URL = "https://pmc.ncbi.nlm.nih.gov/articles/PMC13173650/"
PUBCHEM_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
    "{name}/property/CanonicalSMILES/JSON"
)

# The source workbook uses abbreviations. Expanded names prevent ambiguous
# PubChem matches. The two proprietary identifiers absent from PubChem remain
# unresolved and are excluded explicitly.
PUBCHEM_ALIASES = {
    "DONA": "ADONA",
    "PFBSAm": "perfluorobutane sulfonamide",
    "PFBS_K": "perfluorobutanesulfonic acid",
    "PFMOBA": "perfluoro-4-methoxybutanoic acid",
    "PFMOPrA": "perfluoro-3-methoxypropanoic acid",
    "PFTA": "perfluorotetradecanoic acid",
}

STATIC_SMILES = {
    # CAS 68555-77-1; the bare "perfluorobutane sulfonamide" name resolves
    # to a different 299.12 Da compound, while the workbook reports 384.264 Da.
    "PFBSAm": "CN(C)CCCNS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
}

# The source does not report membrane pore radius. Instead of one global
# constant, map each membrane's pure-water permeance monotonically into bounded
# class-specific ranges. Results must be read as a proxy-based benchmark.
PORE_BOUNDS_NM = {
    "RO": (0.20, 0.35),
    "NF": (0.35, 0.80),
}


def _num(value, default=None):
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _canonical(smiles):
    molecule = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToSmiles(molecule) if molecule is not None else None


def _resolve_smiles(names):
    cache = {}
    if SMILES_CACHE.exists():
        cache = json.loads(SMILES_CACHE.read_text(encoding="utf-8"))
    changed = False
    for abbreviation in sorted(set(names)):
        if abbreviation in STATIC_SMILES:
            smiles = STATIC_SMILES[abbreviation]
            record = {
                "query": PUBCHEM_ALIASES.get(abbreviation, abbreviation),
                "smiles": smiles,
                "canonical_smiles": _canonical(smiles),
                "source_url": "https://pubchem.ncbi.nlm.nih.gov/",
            }
            if cache.get(abbreviation) != record:
                cache[abbreviation] = record
                changed = True
            continue
        if abbreviation in cache:
            continue
        query = PUBCHEM_ALIASES.get(abbreviation, abbreviation)
        url = PUBCHEM_URL.format(name=urllib.parse.quote(query, safe=""))
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                record = json.load(response)["PropertyTable"]["Properties"][0]
            smiles = (
                record.get("ConnectivitySMILES")
                or record.get("CanonicalSMILES")
                or record.get("SMILES")
            )
            cache[abbreviation] = {
                "query": query,
                "smiles": smiles,
                "canonical_smiles": _canonical(smiles),
                "source_url": url,
            }
        except Exception:
            cache[abbreviation] = {
                "query": query,
                "smiles": None,
                "canonical_smiles": None,
                "source_url": url,
            }
        changed = True
        time.sleep(0.12)
    if changed:
        SMILES_CACHE.write_text(
            json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return cache


def _pore_proxy(frame):
    result = pd.Series(np.nan, index=frame.index, dtype=float)
    for membrane_class, (low, high) in PORE_BOUNDS_NM.items():
        mask = frame["mem_class"].eq(membrane_class)
        permeance = pd.to_numeric(frame.loc[mask, "pwp_LMH/bar"], errors="coerce")
        log_permeance = np.log1p(permeance.clip(lower=0))
        q05, q95 = log_permeance.quantile([0.05, 0.95])
        if not math.isfinite(q05) or not math.isfinite(q95) or q95 <= q05:
            position = pd.Series(0.5, index=permeance.index)
        else:
            position = ((log_permeance - q05) / (q95 - q05)).clip(0, 1)
            position = position.fillna(0.5)
        result.loc[mask] = low + position * (high - low)
    return result


def _metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - actual
    denominator = np.sum((actual - actual.mean()) ** 2)
    return {
        "n": int(len(actual)),
        "mae": round(float(np.mean(np.abs(error))), 4),
        "rmse": round(float(np.sqrt(np.mean(error**2))), 4),
        "bias": round(float(np.mean(error)), 4),
        "r2": (
            round(float(1 - np.sum(error**2) / denominator), 4)
            if denominator > 0
            else None
        ),
        "within_20_pct": round(float(np.mean(np.abs(error) <= 20) * 100), 2),
        "over_by_more_than_20": int(np.sum(error > 20)),
        "under_by_more_than_20": int(np.sum(error < -20)),
    }


def _censored_metrics(frame, prediction_column):
    actual = frame["actual_rejection"].to_numpy(dtype=float)
    predicted = frame[prediction_column].to_numpy(dtype=float)
    censored = frame["right_censored"].to_numpy(dtype=bool)
    error = np.abs(predicted - actual)
    error[censored] = np.maximum(actual[censored] - predicted[censored], 0)
    return {
        "n": int(len(frame)),
        "right_censored_n": int(censored.sum()),
        "one_sided_mae": round(float(error.mean()), 4),
        "within_20_or_above_limit_pct": round(float(np.mean(error <= 20) * 100), 2),
    }


def _segments(frame, column):
    output = []
    for value, group in frame.groupby(column, dropna=False):
        uncensored = group.loc[~group["right_censored"]]
        if len(uncensored) < 3:
            continue
        physics = _metrics(
            uncensored["actual_rejection"], uncensored["physics_prediction"]
        )
        hybrid = _metrics(
            uncensored["actual_rejection"], uncensored["hybrid_prediction"]
        )
        output.append(
            {
                "segment": str(value),
                "n": int(len(uncensored)),
                "physics_mae": physics["mae"],
                "hybrid_mae": hybrid["mae"],
                "hybrid_minus_physics_mae": round(
                    hybrid["mae"] - physics["mae"], 4
                ),
                "hybrid_bias": hybrid["bias"],
            }
        )
    return sorted(output, key=lambda row: row["hybrid_mae"], reverse=True)


def _actual_band(value):
    if value < 20:
        return "0-20"
    if value < 40:
        return "20-40"
    if value < 60:
        return "40-60"
    if value < 80:
        return "60-80"
    return "80-100"


def _training_overlap(canonical_smiles):
    training = pd.read_excel(ROOT / "Nature paper.xlsx", header=1)
    training_smiles = {
        canonical
        for canonical in training["SMILES"].dropna().map(_canonical)
        if canonical is not None
    }
    external = {value for value in canonical_smiles if value}
    return {
        "unique_external_molecules": len(external),
        "canonical_molecule_overlap_count": len(external & training_smiles),
        "overlapping_canonical_smiles": sorted(external & training_smiles),
    }


def _structure_mass_check(frame, smiles_cache):
    checks = []
    for label, group in frame.groupby("PFAS"):
        smiles = smiles_cache.get(label, {}).get("smiles")
        reported = pd.to_numeric(group["mw_g/mol"], errors="coerce").median()
        molecule = Chem.MolFromSmiles(smiles) if smiles else None
        if molecule is None or not math.isfinite(reported):
            continue
        from rdkit.Chem import Descriptors

        calculated = float(Descriptors.MolWt(molecule))
        relative_error = abs(calculated - reported) / reported
        checks.append(
            {
                "pfas": label,
                "reported_mw": round(float(reported), 4),
                "structure_mw": round(calculated, 4),
                "relative_error_pct": round(relative_error * 100, 3),
            }
        )
    return {
        "checked_labels": len(checks),
        "median_relative_error_pct": round(
            float(np.median([row["relative_error_pct"] for row in checks])), 4
        ),
        "labels_over_5pct": [
            row for row in checks if row["relative_error_pct"] > 5
        ],
    }


def main():
    started = time.time()
    raw = pd.read_excel(SOURCE, sheet_name="PFAS_literature_dataset_2b")
    source_rows = len(raw)
    exact_duplicates = int(raw.duplicated().sum())
    frame = raw.drop_duplicates().copy()
    frame["pore_proxy_nm"] = _pore_proxy(frame)

    smiles_cache = _resolve_smiles(frame["PFAS"].dropna())
    structure_mass_check = _structure_mass_check(frame, smiles_cache)
    frame["smiles"] = frame["PFAS"].map(
        lambda name: smiles_cache.get(name, {}).get("smiles")
    )
    frame["canonical_smiles"] = frame["PFAS"].map(
        lambda name: smiles_cache.get(name, {}).get("canonical_smiles")
    )
    frame["actual_rejection"] = (
        pd.to_numeric(frame["Rejection"], errors="coerce") * 100
    )
    frame["right_censored"] = frame["LOQ"].astype(str).str.lower().eq("right")

    unresolved = sorted(
        frame.loc[frame["smiles"].isna(), "PFAS"].dropna().unique().tolist()
    )
    eligible = frame[
        frame["mem_class"].isin(PORE_BOUNDS_NM)
        & frame["smiles"].notna()
        & frame["actual_rejection"].between(0, 100)
        & frame["pore_proxy_nm"].notna()
    ].copy()

    predictor = HybridRejectionPredictor.load(ROOT / "hybrid_residual_model.joblib")
    output = []
    for source_index, row in eligible.iterrows():
        molecular_weight = _num(row["mw_g/mol"])
        concentration_ug_l = _num(row.iloc[7])
        concentration_mol_m3 = (
            concentration_ug_l * 1e-3 / molecular_weight
            if concentration_ug_l is not None
            and molecular_weight is not None
            and molecular_weight > 0
            else None
        )
        concentration_clipped = (
            concentration_mol_m3 is not None and concentration_mol_m3 < 1e-6
        )
        if concentration_clipped:
            concentration_mol_m3 = 1e-6
        conditions = {
            "C_feed": concentration_mol_m3,
            "pore_radius_nm": _num(row["pore_proxy_nm"]),
            "pressure_bar": _num(row["tmp_bar"]),
            "membrane_zeta_mv": _num(row["zp_mV"]),
            "solute_charge": -1.0,
            "contact_angle_deg": _num(row["wca_º"]),
            "pka": _num(row["pKa"]),
            "pH": _num(row["pH"]),
            "membrane_type": row["mem_class"],
            "solute_charge_is_effective": False,
        }
        details = predictor.predict(
            row["smiles"], return_details=True, **conditions
        )

        # Bound sensitivity: class endpoints reveal how much the unreported pore
        # radius can move the physics prediction.
        low_pore, high_pore = PORE_BOUNDS_NM[row["mem_class"]]
        physics_conditions = {
            key: value
            for key, value in conditions.items()
            if key != "membrane_type"
        }
        low_conditions = dict(physics_conditions, pore_radius_nm=low_pore)
        high_conditions = dict(physics_conditions, pore_radius_nm=high_pore)
        low_prediction = predictor.simulator.simulate_mode_RO(
            row["smiles"], verbose=False, **low_conditions
        )
        high_prediction = predictor.simulator.simulate_mode_RO(
            row["smiles"], verbose=False, **high_conditions
        )
        output.append(
            {
                "source_row": int(source_index + 2),
                "reference": row["ref_id"],
                "reference_year": int(row["ref_year"]),
                "pfas": row["PFAS"],
                "canonical_smiles": row["canonical_smiles"],
                "pfas_class": row["pfas_class"],
                "membrane": row["mem"],
                "membrane_class": row["mem_class"],
                "feed_type": row["feed_type"],
                "right_censored": bool(row["right_censored"]),
                "conditions_complete": bool(
                    all(
                        _num(row[column]) is not None
                        for column in ("pH", "zp_mV", "wca_º", "tmp_bar")
                    )
                ),
                "feed_concentration_clipped_to_model_minimum": bool(
                    concentration_clipped
                ),
                "actual_rejection": float(row["actual_rejection"]),
                "pore_proxy_nm": float(row["pore_proxy_nm"]),
                "physics_prediction": details["physics_prediction"],
                "hybrid_prediction": details["prediction"],
                "applied_ml_correction": details["applied_ml_correction"],
                "situation_gate": details["situation_gate"],
                "ood_distance": details["ood_distance"],
                "physics_at_class_low_pore": low_prediction,
                "physics_at_class_high_pore": high_prediction,
            }
        )

    scored = pd.DataFrame(output)
    scored["actual_band"] = scored["actual_rejection"].map(_actual_band)
    scored["physics_error"] = (
        scored["physics_prediction"] - scored["actual_rejection"]
    )
    scored["hybrid_error"] = (
        scored["hybrid_prediction"] - scored["actual_rejection"]
    )
    scored["pore_sensitivity_span"] = (
        scored["physics_at_class_low_pore"]
        - scored["physics_at_class_high_pore"]
    ).abs()
    overlap = _training_overlap(scored["canonical_smiles"])
    overlapping_smiles = set(overlap["overlapping_canonical_smiles"])
    scored["molecule_seen_in_training"] = scored["canonical_smiles"].isin(
        overlapping_smiles
    )
    scored.to_csv(ROW_OUTPUT, index=False)

    uncensored = scored.loc[~scored["right_censored"]].copy()
    complete = uncensored.loc[uncensored["conditions_complete"]].copy()
    unseen = uncensored.loc[~uncensored["molecule_seen_in_training"]].copy()

    per_reference = []
    for reference, group in uncensored.groupby("reference"):
        per_reference.append(
            {
                "reference": reference,
                "n": int(len(group)),
                "physics_mae": float(group["physics_error"].abs().mean()),
                "hybrid_mae": float(group["hybrid_error"].abs().mean()),
            }
        )
    per_reference_frame = pd.DataFrame(per_reference)

    results = {
        "source": {
            "citation": (
                "Tomsovic et al. (2026), Mechanistic Insights into PFAS "
                "Rejection in Nanofiltration and Reverse Osmosis from "
                "Data-Driven Analysis"
            ),
            "doi": "10.1021/acs.est.6c02287",
            "article_url": SOURCE_URL,
            "license": "CC-BY 4.0",
            "workbook": str(SOURCE.relative_to(ROOT)),
            "downloaded_as_of": "2026-07-28",
        },
        "quality": {
            "workbook_rows": source_rows,
            "paper_claimed_rows": 2353,
            "workbook_minus_paper_claim": source_rows - 2353,
            "exact_duplicate_rows": exact_duplicates,
            "unique_references": int(raw["ref_id"].nunique()),
            "unique_pfas_labels": int(raw["PFAS"].nunique()),
            "unresolved_pfas_labels": unresolved,
            "unresolved_rows": int(frame["smiles"].isna().sum()),
            "excluded_uf_rows": int(frame["mem_class"].eq("UF").sum()),
            "right_censored_source_rows": int(frame["right_censored"].sum()),
            "eligible_ro_nf_rows": int(len(scored)),
            "uncensored_scored_rows": int(len(uncensored)),
            "complete_condition_uncensored_rows": int(len(complete)),
            "unseen_molecule_uncensored_rows": int(len(unseen)),
            "overlapping_molecule_rows": int(
                scored["molecule_seen_in_training"].sum()
            ),
            "feed_concentration_clipped_rows": int(
                scored["feed_concentration_clipped_to_model_minimum"].sum()
            ),
            "pore_radius_reported": False,
            "pore_proxy_method": (
                "log pure-water-permeance percentile mapped into bounded "
                "RO 0.20-0.35 nm and NF 0.35-0.80 nm ranges"
            ),
            "structure_mass_check": structure_mass_check,
        },
        "training_overlap": overlap,
        "uncensored_all": {
            "physics": _metrics(
                uncensored["actual_rejection"], uncensored["physics_prediction"]
            ),
            "hybrid": _metrics(
                uncensored["actual_rejection"], uncensored["hybrid_prediction"]
            ),
        },
        "censoring_aware_all": {
            "physics": _censored_metrics(scored, "physics_prediction"),
            "hybrid": _censored_metrics(scored, "hybrid_prediction"),
        },
        "complete_conditions_uncensored": {
            "physics": _metrics(
                complete["actual_rejection"], complete["physics_prediction"]
            ),
            "hybrid": _metrics(
                complete["actual_rejection"], complete["hybrid_prediction"]
            ),
        },
        "unseen_molecules_uncensored": {
            "physics": _metrics(
                unseen["actual_rejection"], unseen["physics_prediction"]
            ),
            "hybrid": _metrics(
                unseen["actual_rejection"], unseen["hybrid_prediction"]
            ),
        },
        "equal_reference_weighted": {
            "references": int(len(per_reference_frame)),
            "physics_macro_mae": round(
                float(per_reference_frame["physics_mae"].mean()), 4
            ),
            "hybrid_macro_mae": round(
                float(per_reference_frame["hybrid_mae"].mean()), 4
            ),
        },
        "by_membrane_class": _segments(uncensored, "membrane_class"),
        "by_pfas_class": _segments(uncensored, "pfas_class"),
        "by_actual_rejection_band": _segments(uncensored, "actual_band"),
        "by_feed_type": _segments(uncensored, "feed_type"),
        "by_reference": sorted(
            per_reference,
            key=lambda row: row["hybrid_mae"],
            reverse=True,
        ),
        "safeguards": {
            "mean_situation_gate": round(
                float(scored["situation_gate"].mean()), 4
            ),
            "median_situation_gate": round(
                float(scored["situation_gate"].median()), 4
            ),
            "mean_ood_distance": round(float(scored["ood_distance"].mean()), 4),
            "median_pore_sensitivity_span": round(
                float(scored["pore_sensitivity_span"].median()), 4
            ),
            "p90_pore_sensitivity_span": round(
                float(scored["pore_sensitivity_span"].quantile(0.9)), 4
            ),
        },
        "seconds": round(time.time() - started, 1),
    }
    RESULT_OUTPUT.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
