# Situation-Aware Hybrid Rejection Model

The hybrid predictor keeps the calibrated RO/NF physics simulator as its
baseline and uses a small `HistGradientBoostingRegressor` only to predict the
remaining rejection error.

## Why this design

- It captures nonlinear interdependencies between molecule, membrane, and
  operating conditions.
- It does not use contaminant names or membrane product names as features.
- Train, validation, and test partitions are molecule-disjoint.
- ML correction is capped at ±45 rejection points.
- Validation-derived regime gates disable corrections that do not improve a
  predicted-rejection situation.
- Missing or out-of-range feature combinations shrink the correction toward
  the physics result.
- The API can return the physics baseline, correction, gate, and final result.

## Features

The 27 features include the physics prediction, molecular weight, Stokes
radius, LogP, TPSA, hydrogen bonding, shape descriptors, aromaticity, pore
radius, pressure, zeta potential, contact angle, charge, pH, pKa,
concentration, membrane class, size/pore ratio, pressure/pore ratio,
charge–zeta interaction, LogP–wetting interaction, and missing-condition
indicators.

## Training

```powershell
python train_hybrid_residual.py
```

This produces:

- `hybrid_residual_model.joblib`
- `hybrid_training_results.json`
- `hybrid_holdout_predictions.csv`
- `hybrid_external_predictions.csv`

## Inference

```python
from hybrid_rejection import HybridRejectionPredictor

model = HybridRejectionPredictor.load()
result = model.predict(
    "CC(=O)O",
    pore_radius_nm=0.34,
    pressure_bar=5.9,
    solute_charge=-1,
    pH=5.9,
    pka=4.76,
    membrane_type="NF",
    solute_charge_is_effective=False,
    return_details=True,
)
```

`result` contains the final prediction, physics prediction, raw and applied
corrections, situation gate, feature coverage, and out-of-distribution score.

## Validation result

The clean holdout contains 205 rows from 39 molecules absent from training and
validation.

| Evaluation | Physics MAE | Hybrid MAE | Physics RMSE | Hybrid RMSE |
|---|---:|---:|---:|---:|
| Molecule-disjoint holdout | 17.95 | 16.01 | 28.16 | 24.80 |
| Radjenović/WATRES external | 15.17 | 14.49 | 22.28 | 21.63 |

On the held-out molecules, MAE improves most for the known failure cases:

- Actual rejection 0–20%: 37.72 → 27.39.
- Actual rejection 20–40%: 38.39 → 31.19.
- Actual rejection 40–60%: 30.10 → 25.49.
- Actual rejection 60–80%: 21.85 → 18.52.
- Actual rejection 80–100%: 10.38 → 10.68, a 0.30-point regression.

The external set contains only 16 rows, and five compounds canonically overlap
with molecules present in the Nature training source. It is therefore a useful
condition-transfer check, not a fully molecule-independent benchmark.

The hybrid also reduces external MAE but decreases the share within 20 points
from 75.0% to 68.75%. Both metrics must be monitored; the small external set is
not sufficient for further tuning.
