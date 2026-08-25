# Independent Condition-Gated Hybrid Membrane Simulator

## Technical summary

A new RO/NF removal simulator has been implemented independently of the legacy
equation engine. It uses a typed, auditable state; sequential pore-state updates;
condition gates for each mechanism; independent parallel passage paths; and a
separately trained, confidence-gated machine-learning residual.

The new architecture fixes the principal wiring defect found in the previous
engine: one saturated mechanism can no longer erase another active transport
path. Molecular identity mismatches are quarantined before fitting, effective
charge is not speciated twice, all calibrated parameters are bounded, and every
mechanism returns its applicability, input confidence, domain confidence, raw
value, and applied value.

The result is a materially healthier physics baseline and a useful hybrid, but
not yet an automatic production replacement:

- On 369 molecule-disjoint holdout rows, physics MAE is **15.69 points** and the
  guarded hybrid improves it to **11.71 points**.
- Hybrid bias is **-0.51 points**, compared with **+7.03 points** for the saved
  legacy hybrid on the same rows.
- The new hybrid is much better for measured rejection below 60%, but worse for
  the dominant 80–100% band.
- On 16 external rows, new-hybrid MAE is **15.25**, versus **13.37** for the saved
  legacy hybrid. The external sample is too small for a strong promotion claim.
- The promotion rule therefore returns **false**. The new engine should remain a
  parallel challenger until its high-rejection underprediction is corrected.

This is a predictive validation result, not a causal or mechanistic proof. The
gates represent equation applicability and input confidence; they are not
calibrated statistical probabilities.

## The new equation graph preserves value lineage

The complete evaluation sequence is:

```text
SMILES + operating conditions
        |
        v
identity and unit guards
        |
        v
molecular descriptors + charge/logD resolution
        |
        v
raw pore -> scaled pore -> pressure-compacted pore -> gated swelling
        |
        v
steric, Donnan, dielectric, dehydration state factors
        |
        v
independent pore + solution-diffusion + hydrophobic + defect passages
        |
        v
bounded total passage -> time-gated sorption -> physics rejection
        |
        v
OOD gate x input-confidence gate x structure gate
        |
        v
bounded ML residual -> final hybrid rejection
```

No downstream equation reads an ambiguous generic pore or charge value. It
reads an explicitly named state such as `pore_effective_nm` or
`effective_charge`. This prevents a later stage from silently using an earlier,
unmodified value.

## Gate definition and semantics

Every mechanism `m` receives a gate

\[
g_m = A_m C_m D_m, \qquad 0 \le g_m \le 1,
\]

where:

- \(A_m\) is physical applicability under the current chemistry and membrane
  regime;
- \(C_m\) is confidence in the required input values;
- \(D_m\) is confidence that the equation is inside its intended domain.

Each mechanism reports both a raw and applied value:

\[
P_{m,\mathrm{applied}} = g_m P_{m,\mathrm{raw}}.
\]

A low-confidence mechanism is attenuated rather than silently dropped or
allowed to act at full strength. Its reason and warnings remain in the result.

### Gate registry

| Gate | Activating condition | Missing-input behavior | Main role |
|---|---|---|---|
| Plasticization | neutral fraction and sufficiently high logD | fall back from logD to logP at lower confidence | modifies the compacted pore before transport |
| Steric | valid geometry and pore/free-volume regime | estimate cross-section from volume and flexibility | smooth size exclusion without a hard lambda=1 switch |
| Donnan | non-zero effective charge and double-layer overlap | infer low-confidence zeta/ionic strength | co-ion exclusion only when sign and charge support it |
| Dielectric | charged or strongly polar solute | attenuated descriptor-based estimate | confined-water solvation penalty |
| Dehydration | hydrated solute under confinement | attenuated geometry estimate | hydration-stripping penalty |
| Pore transport | aqueous selective path | geometry confidence controls contribution | one independent passage path |
| Solution diffusion | strongest for dense RO, weaker for NF | logP fallback lowers confidence | remains active even if steric entry saturates |
| Hydrophobic partition | neutral and hydrophobic solute | logP fallback lowers confidence | polymer-partition passage path |
| Defect transport | membrane-regime prior | deliberately low confidence without row evidence | bounded non-selective passage |
| Sorption | hydrophobicity plus measurement time | weak gate and no time correction if time is absent | transient passage reduction before breakthrough |

## Core equation wiring

### 1. Molecular size and pore state

Molecular radius is derived consistently from molecular weight and an assumed
organic density:

\[
r_s = \left(\frac{3(MW/\rho)}{4\pi N_A}\right)^{1/3}.
\]

Pore state is updated in a fixed order:

\[
r_{p,1}=s_p r_{p,0},
\]

\[
r_{p,2}=r_{p,1}(1-c_{\Delta P}),
\]

\[
r_{p,\mathrm{eff}}=r_{p,2}(1+g_{\mathrm{plast}}S).
\]

The dimensionless size ratio is calculated only after this sequence:

\[
\lambda = \frac{r_{\mathrm{cross-section}}}{r_{p,\mathrm{eff}}}.
\]

This removes the earlier unit-path risk in which a solute radius in metres was
divided by a pore radius that was multiplied by another \(10^{-9}\).

### 2. Smooth steric entry

The steric path uses a continuous entry probability:

\[
\phi_s = \left[\operatorname{sigmoid}
\left(\frac{1-\lambda}{w_s}\right)\right]^{n_s}.
\]

This avoids a discontinuous all-or-nothing closure. The applied steric passage
also retains an explicit confidence relaxation, so estimated geometry is not
treated as exact geometry.

### 3. Charge is resolved once

If the supplied charge is already an effective fractional charge, it is passed
through unchanged. If it is nominal and pKa/pH are available, Henderson–
Hasselbalch speciation is applied once. The source is recorded as either
`effective_input`, `pka_ph_speciation`, or `nominal_unresolved`.

The Donnan term is then activated only for a charged solute, sufficient
double-layer overlap, and compatible membrane-charge information. Same-sign
solute and membrane charge can lower passage; an opposite-sign pair does not
receive co-ion exclusion.

### 4. Parallel paths are reconciled once

The four independent passage contributions are:

\[
P_{\mathrm{pore}},\quad P_{\mathrm{SD}},\quad
P_{\mathrm{hydro}},\quad P_{\mathrm{defect}}.
\]

They are combined only after every path has been evaluated:

\[
P_{\mathrm{total}} = \operatorname{clip}_{[0,1]}
\left(P_{\mathrm{pore}}+P_{\mathrm{SD}}+
P_{\mathrm{hydro}}+P_{\mathrm{defect}}\right).
\]

If measurement time exists, a bounded early-sorption factor modifies total
passage. Final physics rejection is

\[
R_{\mathrm{physics}}=100(1-P_{\mathrm{total}}).
\]

The important invariant is that a steric saturation flag cannot set solution
diffusion or defect passage to zero.

### 5. ML corrects the assembled physics; it does not replace it

The residual target is

\[
e=R_{\mathrm{observed}}-R_{\mathrm{physics}}.
\]

The final prediction is

\[
R_{\mathrm{hybrid}} = \operatorname{clip}_{[0,100]}
\left(R_{\mathrm{physics}} + g_{\mathrm{ML}}\hat e\right),
\]

with

\[
g_{\mathrm{ML}}=g_{\mathrm{domain}}g_{\mathrm{input}}g_{\mathrm{structure}}.
\]

The ML feature set contains descriptors, resolved conditions, mechanism gate
weights, and individual applied passage values. It therefore learns from the
equation dependency graph rather than from an unexplained final equation score.

## Data scope and validation definitions

The source workbook contains 1,501 rows with a usable structure and target.
Fifty-nine rows are excluded because SMILES-derived molecular weight conflicts
materially with the supplied molecular weight. This leaves 1,442 eligible rows.

The one previously detected condition-matched contradiction is acetic acid on
ES20 at matched operating conditions: 30.00% versus 78.17% removal. The 78.17%
row supplies MW 108.14 g/mol for acetic acid instead of approximately 60.05
g/mol, so it is already removed by the identity gate. Consequently the
second-line condition-conflict gate removes zero additional rows in this run.

The split is by canonical molecule, not by random row:

| Cohort | Rows | Unique molecules | Use |
|---|---:|---:|---|
| Training | 780 | 108 | physics calibration and residual fitting |
| Validation | 293 | 36 | residual algorithm and gate-floor selection |
| Holdout | 369 | 36 | untouched internal evaluation |
| External | 16 | not used in fitting | transfer check |

MAE, RMSE, bias, R², and fraction within ±20 rejection points are calculated in
absolute percentage-point units. The external cohort is small, so its metrics
have high sampling uncertainty. No confidence interval is reported because the
rows are not demonstrably independent replicates.

## Physics calibration remained bounded

Eighty seeded Optuna trials minimized a mixture of overall MAE and equal-weight
MAE across target rejection bands. Only the training cohort was used.

| Parameter | Allowed range | Selected value | Interpretation |
|---|---:|---:|---|
| pore scale | 0.75–2.50 | 0.7980 | shrinks tabulated pore proxy before compaction |
| steric softness | 0.04–0.60 | 0.1760 | smooth transition around size matching |
| pore diffusion scale | 0.005–1.00 | 0.7008 | dominant calibrated aqueous passage scale |
| solution-diffusion scale | 0.0001–0.30 | 0.01079 | small but non-zero dense-polymer path |
| solution-diffusion logD slope | 0–1.5 | 0.1174 | weak hydrophobic dependence |
| solution-diffusion size scale, nm | 0.20–1.20 | 0.7687 | size attenuation length |
| hydrophobic scale | 0.00001–0.30 | 0.0001468 | hydrophobic passage is almost disabled by calibration |
| hydrophobic logD slope | 0–2.0 | 1.1261 | steep response multiplied by a very small scale |
| hydrophobic size scale, nm | 0.20–1.20 | 0.5374 | size attenuation length |
| NF defect prior | 0–0.20 | 0.000752 | very small fitted NF defect passage |
| RO defect prior | 0–0.08 | 0.03996 | larger fitted RO non-selective passage |
| dehydration scale | 0–2.0 | 0.3692 | moderate hydration penalty |

The selected values are plausible only as effective parameters for this
dataset. They are not direct membrane-property measurements. In particular,
the near-zero hydrophobic scale indicates that the current hydrophobic-passage
equation adds little validation value; hydrophobic effects may instead be
appearing through swelling, sorption, or the residual learner.

## Residual learner selection was validation-only

| Candidate | Validation MAE | Selected gate floor |
|---|---:|---:|
| Histogram gradient boosting | **13.39** | 0.75 |
| Extra Trees | 14.47 | 0.80 |
| Random Forest | 14.97 | 0.80 |

Histogram gradient boosting was selected before holdout evaluation. The 0.75
floor means missing or low-confidence inputs reduce the correction but do not
eliminate it. This is empirically favored on the present validation split, but
it is also a warning: the model still relies heavily on ML correction when
ionic strength, logD, or geometry are inferred.

## Holdout accuracy improves strongly over physics but misses the promotion bar

| Model | MAE | RMSE | Bias | R² | Within ±20 points |
|---|---:|---:|---:|---:|---:|
| New physics | 15.69 | 20.78 | -3.94 | 0.274 | 66.67% |
| New gated hybrid | **11.71** | **17.36** | **-0.51** | **0.493** | **83.47%** |
| Saved legacy hybrid, same rows | 10.55 | 18.53 | +7.03 | 0.423 | 84.55% |

The new hybrid has lower RMSE, lower absolute bias, and higher R² than the saved
legacy hybrid on these rows, but its MAE is 1.16 points worse. The metrics do
not all choose the same winner because the legacy model is excellent on the
large high-rejection cohort but makes severe positive errors on low-removal
rows.

The comparison with the saved legacy artifact is not a fully independent model
contest: its historical training split may include some molecules or rows in
this new holdout. It is retained as an operational baseline, not treated as an
unbiased estimate of legacy generalization.

## The new model's advantage is below 60% rejection

| Actual rejection band | Rows | New physics MAE | New hybrid MAE | Saved legacy MAE |
|---|---:|---:|---:|---:|
| 0–20% | 16 | 39.38 | **33.09** | 52.77 |
| 20–40% | 24 | 28.85 | **26.64** | 43.74 |
| 40–60% | 22 | **14.21** | 15.63 | 22.73 |
| 60–80% | 47 | 15.13 | 15.09 | **12.78** |
| 80–100% | 260 | 13.24 | 8.07 | **3.46** |

The distribution is highly concentrated at high rejection: 260 of 369 holdout
rows are in the 80–100% band. This explains why high-rejection underprediction
dominates the overall MAE even though the new architecture corrects the old
model's saturation-driven false positives at lower rejection.

## External transfer remains inconclusive

| Model | MAE | RMSE | Bias | R² | Within ±20 points |
|---|---:|---:|---:|---:|---:|
| New physics | 15.33 | 21.15 | +1.31 | -0.096 | 75.0% |
| New gated hybrid | 15.25 | 21.16 | +3.34 | -0.097 | 75.0% |
| Saved legacy hybrid | **13.37** | **20.71** | +7.32 | -0.051 | 75.0% |

The residual improves external physics by only 0.08 points. All models have
negative external R², indicating that none beats the external-sample mean under
that metric. With only 16 rows, the external result is useful as a warning but
not sufficient for selecting a final architecture.

## Molecular failures reveal missing membrane-specific state

### False-high rejection: passage is suppressed too strongly

| Representative row | Actual | Physics | Hybrid | Equation-flow diagnosis |
|---|---:|---:|---:|---|
| Benzoic acid / UTC20 | 6.50 | 81.97 | 77.74 | anionic solute plus effective pore 0.223 nm yields pore passage 0.177; inferred ionic strength and generic membrane charge cannot explain the observed high passage |
| Sulfamethoxazole / TS80 | 21.50 | 94.54 | 86.31 | estimated cross-section, high polarity, and fractional anionic charge suppress pore passage to 0.051; residual correction is too small |
| Benzoic acid / NTR7450 | 2.60 | 73.11 | 65.44 | generic NF regime misses membrane-specific permeability/charge behavior |
| PFOS / NF70 | 42.46 | 69.83 | 96.32 | large, strongly charged PFAS is pushed toward exclusion and ML over-corrects upward; counter-ion form and ionic strength are unresolved |
| Bisphenol A / UTC60 | 32.04 | 69.71 | 85.45 | strong inferred sorption/plasticization signal is not reconciled with membrane-specific breakthrough; residual adds +15.74 in the wrong direction |

Benzoic acid is expected to be substantially ionized near neutral pH. The low
measured removals therefore do not prove that electrostatics are irrelevant;
they indicate that the current row lacks enough membrane charge, ionic strength,
orientation, and possibly protocol information to distinguish exclusion from
enhanced passage. The generic NF label is not a substitute for these properties.

### False-low rejection: aqueous pore passage is too permissive

| Representative row | Actual | Physics | Hybrid | Equation-flow diagnosis |
|---|---:|---:|---:|---|
| Pentoxifylline / NF270 | 94.00 | 41.48 | 35.17 | neutral polar solute receives pore passage 0.603; logD falls back to logP and the residual wrongly lowers rejection further |
| Sulfamethazine / NF270 | 88.00 | 63.50 | 43.41 | effective charge is only +0.091 and pore passage is 0.466; missing shape/hydration and membrane-specific terms dominate, then ML applies -20.09 |
| Sulfamethazine / NF270 | 93.14 | 58.43 | 51.36 | repeated high-removal NF270 behavior is not captured by the generic pore proxy |
| Tryptophan / Desal51HL | 95.00 | not the main issue | 59.68 | zwitterionic state cannot be represented well by one scalar net charge |
| Caprolactam / NF70 | 71.20 | underpredicted | 34.27 | small neutral molecule needs membrane-specific partition/diffusion state rather than size alone |

Sulfamethazine is the clearest systematic miss: 29 holdout rows have mean
actual rejection 87.39%, new-hybrid MAE 16.78%, and saved-legacy MAE 5.95%.
The residual learner is not merely failing to correct the equations; on the
worst rows it strengthens the wrong-direction error. This supports a dedicated
residual sign guard or a chemistry/regime expert rather than a larger global
residual model.

### Compound-level error concentration

| Compound | Rows | Mean actual | New hybrid MAE | Saved legacy MAE | New bias |
|---|---:|---:|---:|---:|---:|
| Benzoic acid | 3 | 26.13 | 45.00 | 47.86 | +44.39 |
| 4-Chloro-3-nitrobenzaldehyde | 3 | 12.00 | 39.03 | 43.54 | +39.03 |
| Benzylparaben | 2 | 26.00 | 31.61 | 58.12 | +31.61 |
| 2,4-Dichlorophenol | 5 | 50.12 | 24.88 | 34.28 | +24.88 |
| Glutamine | 6 | 60.00 | 24.84 | 21.53 | -0.79 |
| Pentoxifylline | 3 | 90.94 | 24.77 | 11.48 | -23.17 |
| Sulfamethazine | 29 | 87.39 | 16.78 | 5.95 | -8.11 |

The failures are clustered by chemical family and membrane, so treating all
rows as independent random errors would understate uncertainty.

## How error propagates through the new equations

### False-high path

1. A tabulated pore proxy is scaled below one by the fitted pore factor.
2. Pressure compaction makes the pore slightly smaller.
3. Cross-section is estimated from spherical volume when projection is absent.
4. The resulting size ratio activates steric and dehydration penalties.
5. Missing ionic strength is filled with 10 mM; Donnan confidence is lowered,
   but the geometry-controlled pore path remains influential.
6. Pore passage becomes too small, so physics rejection becomes too high.
7. The residual gate remains near 0.9 because its confidence floor is 0.75.
8. If training analogues are mostly high-rejection, ML cannot supply the large
   negative correction needed for the anomalous membrane/solute pair.

### False-low path

1. A relatively open NF pore and neutral or near-neutral scalar charge produce
   a moderate size ratio.
2. Donnan exclusion is weak or inactive.
3. The calibrated pore-diffusion scale of 0.701 allows substantial passage.
4. Specific hydration, orientation, zwitterionic character, and membrane
   chemistry are only partially represented by global descriptors.
5. Physics rejection becomes too low.
6. The global residual model associates similar feature states with still lower
   rejection and applies a negative correction.
7. The hybrid therefore worsens rather than repairs the mechanistic error.

This is now an auditable error chain. Unlike the old engine, it is possible to
identify whether the error originates in input resolution, a mechanism gate,
parallel-path assembly, or residual correction.

## Implemented guards and invariants

- Invalid SMILES fail immediately.
- Material SMILES/MW conflicts generate `IDENTITY_SMILES_MW_MISMATCH`; such
  rows are excluded before training.
- Parameter names are allow-listed and every value is range-checked.
- Effective fractional charge cannot be speciated twice.
- Pore state is explicitly named at each transformation.
- Geometry, logD, membrane regime, zeta, ionic strength, and time fallbacks
  lower confidence and emit warnings.
- Every passage and final rejection is bounded.
- Parallel passage reconciliation is tested numerically.
- Solution diffusion is tested to remain active under steric saturation.
- Increasing pore radius is tested not to increase steric exclusion.
- Constant-feature out-of-domain distance is finite and bounded.
- Runtime feature schema must exactly match the training schema.
- ML correction is bounded to ±80 points and further reduced by domain,
  confidence, and structure gates.

All 31 repository tests pass, including six tests dedicated to the new engine.

## What is still weak

1. **Membrane identity is too coarse.** RO/NF regime is represented, but
   membrane material, skin thickness, charge-density curve, free-volume
   distribution, and defect evidence are not.
2. **Ionic strength is usually missing.** A 10 mM fallback is useful for
   stability, not a faithful reconstruction of every experiment.
3. **Net scalar charge is inadequate for zwitterions and distributed charge.**
   Tryptophan-like molecules need site-specific speciation or multipole-aware
   descriptors.
4. **Cross-section is frequently estimated.** A volume-derived radius cannot
   capture molecular orientation or minimum projected area reliably.
5. **The hydrophobic path calibrates close to zero.** Its current equation is
   either redundant or misspecified.
6. **Parallel passages are additive effective fractions.** This is auditable
   and stable, but future work should introduce normalized path fractions or
   permeability units when the required physical measurements exist.
7. **The residual gate is not calibrated confidence.** A high gate means the
   input is near the training feature domain and mechanisms have usable inputs;
   it does not mean the prediction has 90% probability of being accurate.
8. **No membrane-disjoint validation has been run.** The split prevents molecule
   leakage but can still share membranes across cohorts.
9. **The external set is only 16 rows.** It cannot resolve family-specific or
   membrane-specific generalization.

## Recommended next development sequence

1. Add a membrane registry keyed by exact membrane name with material,
   thickness, MWCO/pore distribution, zeta-versus-pH relation, contact angle,
   and uncertainty. Do not infer all membrane behavior from RO/NF labels.
2. Replace scalar size with minimum projection, maximum projection, and shape
   anisotropy when a conformer is available; preserve the current estimate only
   as a lower-confidence fallback.
3. Add multi-site acid/base and zwitterion state rather than a single net-charge
   number. Include counter-ion and salt form in the identity guard.
4. Split the residual into gated experts for high-rejection NF/RO, low-rejection
   cases, charged solutes, and neutral hydrophobes. Add a residual sign/magnitude
   guard trained only on validation data.
5. Refit with balanced molecule/family/membrane sampling so the 80–100% band
   does not dominate while still preserving its accuracy.
6. Add membrane-disjoint and publication-disjoint tests, then expand the
   external benchmark before promotion.
7. Promote only if the challenger beats the operational baseline on aggregate
   MAE, high-rejection MAE, low-rejection MAE, bias, and at least one genuinely
   external cohort without materially worsening any safety band.

## Reproducibility and artifacts

- Runtime: `src/gated_hybrid_simulator.py`
- Training and benchmark: `scripts/train_independent_gated_hybrid.py`
- Failure tracing: `scripts/analyze_independent_gated_failures.py`
- Dedicated tests: `scripts/test_gated_hybrid_simulator.py`
- Trained model: `models/independent_gated_hybrid.joblib`
- Aggregate results: `results/independent_gated_hybrid_results.json`
- Holdout predictions: `results/independent_gated_holdout_predictions.csv`
- External predictions: `results/independent_gated_external_predictions.csv`
- Compound summary: `results/independent_gated_compound_summary.csv`
- Full equation-level failure trace: `results/independent_gated_failure_trace.json`

The new runtime does not import or call the old simulator. The old model is
loaded only by the benchmark script to produce comparison columns; it is not a
feature, parameter source, training target, fallback, or runtime dependency of
the new hybrid.
