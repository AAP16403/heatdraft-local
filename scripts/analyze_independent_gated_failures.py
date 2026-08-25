"""Create reproducible molecule- and equation-level failure artifacts."""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")

from gated_hybrid_simulator import IndependentGatedHybrid  # noqa: E402
from train_independent_gated_hybrid import load_main_rows  # noqa: E402


PREDICTION_PATH = "results/independent_gated_holdout_predictions.csv"
SUMMARY_PATH = "results/independent_gated_compound_summary.csv"
TRACE_PATH = "results/independent_gated_failure_trace.json"


def _scalar(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def main():
    predictions = pd.read_csv(PREDICTION_PATH)
    predictions["new_error"] = predictions["NewHybrid"] - predictions["Actual"]
    predictions["old_error"] = predictions["ExistingHybrid"] - predictions["Actual"]
    predictions["new_absolute_error"] = predictions["new_error"].abs()
    predictions["old_absolute_error"] = predictions["old_error"].abs()
    predictions["absolute_error_gain"] = (
        predictions["old_absolute_error"] - predictions["new_absolute_error"]
    )
    summary = predictions.groupby("Compound", dropna=False).agg(
        rows=("Actual", "size"),
        actual_mean=("Actual", "mean"),
        new_physics_mae=("NewPhysics", lambda x: float(np.mean(np.abs(
            x.to_numpy() - predictions.loc[x.index, "Actual"].to_numpy()
        )))),
        new_hybrid_mae=("new_absolute_error", "mean"),
        existing_hybrid_mae=("old_absolute_error", "mean"),
        new_hybrid_bias=("new_error", "mean"),
        residual_gate_mean=("ResidualGate", "mean"),
    ).sort_values("new_hybrid_mae", ascending=False)
    summary.to_csv(SUMMARY_PATH)

    rows, audit = load_main_rows()
    actual = np.asarray([row["actual"] for row in rows])
    groups = np.asarray([row["canonical_smiles"] for row in rows])
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    _, test_indices = next(split.split(np.zeros(len(rows)), actual, groups=groups))
    predictor = IndependentGatedHybrid.load()

    traces = []
    for index in test_indices:
        row = rows[index]
        detail = predictor.predict(
            row["smiles"], return_details=True, **row["conditions"]
        )
        traces.append({
            "compound": row["name"],
            "smiles": row["smiles"],
            "membrane": row["membrane"],
            "actual": row["actual"],
            "physics_prediction": detail["physics_prediction"],
            "hybrid_prediction": detail["prediction"],
            "error": detail["prediction"] - row["actual"],
            "absolute_error": abs(detail["prediction"] - row["actual"]),
            "raw_residual_correction": detail["raw_residual_correction"],
            "applied_correction": detail["applied_correction"],
            "residual_gate": detail["residual_gate"],
            "domain_gate": detail["domain_gate"],
            "confidence_gate": detail["confidence_gate"],
            "equation_status": detail["equation_status"],
            "guards": detail["guards"],
            "warnings": detail["warnings"],
            "resolved_state": {
                key: _scalar(value)
                for key, value in detail["resolved_state"].items()
            },
            "mechanisms": detail["mechanisms"],
        })
    traces.sort(key=lambda row: row["absolute_error"], reverse=True)

    payload = {
        "data_audit": audit,
        "trace_rows": len(traces),
        "worst_50": traces[:50],
        "false_high_20": sorted(
            (row for row in traces if row["error"] > 0),
            key=lambda row: row["error"], reverse=True,
        )[:20],
        "false_low_20": sorted(
            (row for row in traces if row["error"] < 0),
            key=lambda row: row["error"],
        )[:20],
    }
    with open(TRACE_PATH, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print(json.dumps({
        "compound_summary": SUMMARY_PATH,
        "failure_trace": TRACE_PATH,
        "traced_holdout_rows": len(traces),
    }, indent=2))


if __name__ == "__main__":
    main()
