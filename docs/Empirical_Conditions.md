# Bounded Empirical Conditions

The RO/NF simulator now separates three kinds of values:

1. **Fundamental constants** remain fixed: the gas constant, Faraday constant,
   Boltzmann constant, elementary charge, Avogadro constant, and vacuum
   permittivity.
2. **Calibrated rejection parameters** remain in `DEFAULT_PARAMS` and
   `calibrated_params.json`.
3. **Empirical conditions and correlation assumptions** are stored in
   `EMPIRICAL_DEFAULTS`, checked against `EMPIRICAL_BOUNDS`, and available as
   `sim.empirical`.

This prevents an experiment from silently using an impossible pressure,
temperature, pore size, solver setting, or correlation coefficient.

## Configuration

```python
from simulate_removal import OmniMembraneSimulator

sim = OmniMembraneSimulator(
    feed_pressure_bar=8.0,
    pore_radius_nm=0.34,
    empirical_conditions={
        "sherwood_laminar_coeff": 2.1,
        "langmuir_qmax_logp_scale": 8.0,
        "module_steps": 20,
    },
)
```

Unknown values and values outside the empirical range raise an error. For an
explicit sensitivity analysis, `bounds_policy="clip"` clips values to the
nearest declared bound instead.

```python
sim = OmniMembraneSimulator(
    bounds_policy="clip",
    empirical_conditions={"module_steps": 500},
)
assert sim.empirical["module_steps"] == 100
```

Conditions may also be updated between scenarios:

```python
sim.set_empirical_conditions({
    "osmotic_sqrt_coeff": 0.42,
    "osmotic_linear_coeff": 0.12,
})
```

## Empirical groups

| Group | Configurable values |
|---|---|
| Solvent and temperature | water density, bulk dielectric, reference viscosity, viscosity activation, temperature-correction activation |
| Molecular estimation | fallback solute density, Wilke–Chang association factor, prefactor, and volume exponent |
| Shape and orientation | eccentricity weight, descriptor cap, rotational drag, creep/alignment coupling |
| Thermodynamics | osmotic square-root and linear corrections, Flory–Huggins LogP center |
| Adsorption | Langmuir capacity floor, LogP capacity scale, affinity floor, and LogP affinity scale |
| Membrane wetting | reference contact angle and contact-angle scale |
| Module transport | Reynolds transition, laminar/turbulent Sherwood coefficients and exponents, friction coefficients and exponent, shear factor |
| Numerical controls | axial steps, Picard iterations, relaxation, tolerance, concentration-polarization cap, minimum velocity |

The canonical defaults and numeric bounds live beside the equations in
`OmniMembraneSimulator.EMPIRICAL_DEFAULTS` and
`OmniMembraneSimulator.EMPIRICAL_BOUNDS`. Keeping them in code ensures that
calibration, simulation, feature extraction, and tests use one definition.

## Operating-condition bounds

Constructor and per-row inputs are validated for module dimensions, pore
radius, membrane charge, thickness, temperature, velocity, pressure, hydraulic
diameter, membrane resistance, pump efficiency, dielectric constant,
concentration, contact angle, zeta potential, solute charge, pH, and pKa.

The current bounds target aqueous RO/NF experiments. A new process regime
should introduce a reviewed profile or revised evidence-backed bounds rather
than bypassing validation.

## Baseline behavior

The empirical defaults reproduce the former hardcoded RO/NF equations. The
post-refactor benchmark retains all 1,501 Nature rows and all 16 external rows:

- Nature full-input benchmark: MAE 14.1 points, R² 0.172.
- Nature core per-row benchmark: MAE 13.92 points, R² 0.212.
- Radjenović/WATRES external benchmark: MAE 15.2 points, R² -0.216.

Changing empirical conditions should be evaluated on molecule-disjoint
validation data. Flexibility is not permission to tune on the final external
test set.
