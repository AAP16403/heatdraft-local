# Missing-Parameter Inference

The RO/NF simulator supports three missing-parameter policies:

- `legacy`: preserve the historical fixed-default behavior.
- `infer`: resolve missing values from deterministic relations, an optional
  estimator, and bounded theory priors, then propagate their uncertainty.
- `strict`: reject incomplete physical states.

```python
from simulate_removal import OmniMembraneSimulator

sim = OmniMembraneSimulator(missing_parameter_policy="infer")
result = sim.simulate_mode_RO_distribution(
    "CCO",
    pore_radius_nm=0.40,
    pressure_bar=8.0,
    samples=32,
)
```

`result` contains the central equation result, an 80% rejection interval,
resolved parameter values and bounds, provenance, confidence, sensitivities,
and warnings. The numeric `simulate_mode_RO` return remains compatible.

## Resolution order

1. explicit measured input;
2. deterministic physical derivation;
3. optional fitted/ML estimator;
4. bounded theory prior or legacy default.

No runtime resolution step has access to measured rejection.

## Offline inverse calibration

`BoundedInverseCalibrator` in `src/inverse_calibration.py` is the only component
allowed to use measured rejection. It uses Sobol multi-start search followed by
bounded L-BFGS-B refinement, with differential evolution as a fallback. It
returns the closest plausible shared parameter set, near-optimal ranges,
boundary hits, and identifiability classifications.

Inverse fitting must be performed at a physically meaningful group level such
as membrane/reference or compound/membrane. Fitting every parameter freely for
every individual observation is not considered predictive validation.

## API opt-in

`POST /api/predict` accepts:

```json
{
  "inferMissingParameters": true,
  "uncertaintySamples": 32
}
```

The response includes `prediction_interval`, `resolved_parameters`,
`parameter_confidences`, `sensitivity`, and `warnings`. Until validation gates
pass, the normal API path continues to use the legacy behavior.
