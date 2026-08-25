# Coupled Physics–ML Hybrid V3

## Outcome

The hybrid has been restructured so machine learning no longer predicts or adds
a separate rejection residual. ML predicts bounded modifiers for named equation
parameters, the modifiers are gated by physical confidence, and the complete
equation graph is rerun. The only final prediction is the result of that rerun.

The saved runtime explicitly reports:

```text
no_additive_residual = true
prediction = coupled_physics_prediction = final physics_prediction
```

This fixes the architectural defect in v2 where a separate residual could
override a good physical result without changing or reconciling the mechanisms
that produced it.

## Performance

| Evaluation | Base v2 physics | Coupled v3 | Separate residual v2 | Saved legacy hybrid |
|---|---:|---:|---:|---:|
| Holdout MAE, 369 rows | 13.20 | **12.29** | 12.68 | 10.55 |
| Holdout RMSE | 19.59 | 17.40 | **17.26** | 18.53 |
| Holdout bias | +2.86 | **-0.15** | -5.19 | +7.03 |
| Holdout R² | 0.355 | 0.491 | **0.499** | 0.423 |
| Within ±20 points | 78.05% | 78.05% | 76.42% | **84.55%** |
| External MAE, 16 rows | **13.80** | 14.12 | 15.81 | 13.37 |

The coupled model improves base physics by 0.91 MAE points and reduces bias to
almost zero. It also outperforms the separate residual by 0.40 MAE points and
preserves high-rejection behavior much better. It does not yet beat the saved
legacy model on aggregate MAE or the small external set, so promotion remains
false.

## The hybrid now operates inside the equation graph

```text
validated inputs
    |
    v
base molecular/membrane state
    |
    v
base gated equation evaluation
    |
    +--> descriptors, conditions, mechanism gates, passage values
    |                         |
    |                         v
    |              ML parameter-modifier model
    |                         |
    |                         v
    |         OOD x completeness x clash x structure gate
    |                         |
    |                         v
    |            bounded equation parameter overrides
    |                         |
    +-------------------------+
                              |
                              v
                   full equation graph rerun
                              |
                              v
                 one coupled physics prediction
```

There is no path from ML directly to final rejection. Every learned change must
travel through a named equation parameter and affect the final result through
the corresponding physical dependency.

## Coupled parameters

The multi-output model predicts log-scale modifiers for 13 parameters:

1. pore scale;
2. pore-diffusion scale;
3. Donnan scale;
4. dielectric scale;
5. dehydration scale;
6. solution-diffusion scale;
7. hydrophobic-passage scale;
8. NF defect prior;
9. RO defect prior;
10. concentration-polarization scale;
11. contact-angle wetting scale;
12. contact-angle partition scale;
13. high-rejection consensus scale.

For parameter \(\theta_j\), ML predicts \(\delta_j\). The applied value is

\[
\theta_{j,row}=\operatorname{bound}_j\left[
\theta_{j,base}\exp(G_{couple}s\delta_j)
\right],
\]

where \(s\) is the validation-selected global coupling strength and
\(G_{couple}\) is the row confidence gate. Each value must also remain inside
the original physical parameter range.

NF defect movement is disabled for RO rows, and RO defect movement is disabled
for non-RO rows. This prevents a learned vector from moving an inapplicable
mechanism.

## Coupling confidence

The coupling gate is

\[
G_{couple}=G_{domain}G_{complete}G_{clash}G_{structure}.
\]

- `domain` measures feature-range distance from fitting data;
- `complete` penalizes inferred ionic strength, missing LogD, estimated
  projection, inferred membrane charge, missing time/contact angle, and unknown
  membrane calibration;
- `clash` reduces coupling when exclusion and alternative-passage mechanisms
  disagree;
- `structure` reduces coupling for saturated or structure-limited states.

Mean coupling gate:

| Cohort | Mean gate |
|---|---:|
| Molecule-disjoint holdout | 0.746 |
| External | 0.285 |

The lower external value is desirable: the external rows omit several physical
inputs, so their learned parameter movement remains closer to base equations.

## Equation-sensitivity training targets

ML is not trained against rejection directly. For every fitting row and every
coupled parameter, the trainer evaluates a bounded positive and negative
perturbation and estimates

\[
S_j=\frac{\partial R}{\partial\log\theta_j}.
\]

Given equation error

\[
e=R_{observed}-R_{base},
\]

the target parameter vector is the regularized minimum-movement solution

\[
\delta=
\frac{eW S}{S^TWS+\lambda},
\]

where \(W\) contains mechanism-specific movement allowances and \(\lambda\)
prevents unstable changes when local sensitivities are weak.

This construction has three important properties:

- parameters with no local effect receive no target movement;
- correction is distributed across mechanisms according to their actual
  equation sensitivity;
- the model cannot learn an arbitrary final rejection offset.

## What the model actually learned to move

Mean absolute sensitivity-derived target movement:

| Parameter | Mean absolute log movement |
|---|---:|
| pore-diffusion scale | 0.3410 |
| pore scale | 0.1952 |
| NF defect prior | 0.0242 |
| concentration-polarization scale | 0.0221 |
| dielectric scale | 0.0204 |
| dehydration scale | 0.0174 |
| Donnan scale | 0.00460 |
| RO defect prior | 0.00407 |
| contact wetting scale | 0.00139 |
| high-rejection scale | 0.000554 |
| solution-diffusion scale | 0.000214 |
| hydrophobic-passage scale | 0.000133 |
| contact partition scale | 0.000018 |

The learned relationship is therefore dominated by pore geometry and aqueous
pore transport. ML is not freely manipulating every mechanism. Charge,
hydration, and defect parameters provide secondary movement, while the current
solution-diffusion and hydrophobic equations have very little local leverage on
the fitting errors.

This is itself a diagnostic result: if chemistry suggests those mechanisms
should matter more, their equations or parameterization need refinement rather
than larger ML weights.

## Validation selection

Sixty-four candidate configurations were evaluated using the 293-row,
36-molecule validation cohort. The selected configuration is:

| Setting | Selected value |
|---|---|
| parameter model | Extra Trees multi-output regression |
| sample weighting | rejection-band balanced |
| coupling strength | 1.0 |
| maximum absolute log movement | 1.0 |
| validation MAE | 15.34 |

A log limit of 1 permits at most an \(e^{-1}\) to \(e^{1}\) proposal before
the confidence gate and original physical bounds are applied. It does not permit
unbounded per-row coefficients.

## Rejection-band behavior

| Actual band | Rows | Base physics | Coupled v3 | Separate residual v2 | Saved legacy |
|---|---:|---:|---:|---:|---:|
| 0–20% | 16 | 46.57 | 39.53 | **27.07** | 52.77 |
| 20–40% | 24 | 39.02 | 29.73 | **23.32** | 43.74 |
| 40–60% | 22 | 23.15 | 15.66 | **12.82** | 22.73 |
| 60–80% | 47 | 14.78 | 12.57 | **9.69** | 12.78 |
| 80–100% | 260 | **7.64** | 8.66 | 11.35 | 3.46 |

The coupled model makes a more conservative tradeoff than the separate
residual. It improves all low/middle bands over base physics, although less
aggressively than a direct residual, and only worsens the high band by 1.02
points rather than 3.71 points.

This is the expected behavior of constrained coupling: it sacrifices some
direct error correction to preserve equation consistency and high-tail safety.

## External behavior

| Actual band | Rows | Base physics | Coupled v3 | Separate residual v2 | Saved legacy |
|---|---:|---:|---:|---:|---:|
| 20–40% | 1 | 59.67 | 58.93 | 55.44 | 60.46 |
| 40–60% | 1 | 42.18 | 41.15 | 36.28 | **22.60** |
| 60–80% | 2 | 23.45 | 22.91 | **19.84** | 29.99 |
| 80–100% | 12 | 6.01 | 6.67 | 10.13 | **5.91** |

The coupled model remains close to base equations because the external
completeness gate averages only 0.285. Its external MAE of 14.12 is slightly
worse than base physics 13.80 but substantially better than separate residual
15.81. The 16-row cohort remains too small for a strong model-selection claim.

## Remaining coupled failures

The largest false-high cases remain sulfamethoxazole/NF270, benzoic acid/UTC20,
sulfamethoxazole/NF, and bromochloroacetic acid/NF270. Parameter coupling lowers
several of these predictions but cannot fully recover the unusually high
reported passage from the available membrane and solution conditions.

Large false-low cases include tryptophan on Desal51HL/NTR7450 and glutamine on
NTR7450. These still indicate limitations in scalar charge, zwitterionic state,
orientation, and membrane-specific partitioning.

The coupled model makes these errors through explicit parameter movement, so
each failure can now be traced to the affected pore, charge, hydration, defect,
or partition equations. It cannot conceal the change inside a final residual.

## Recent-result diagnostic: gains are broad but concentrated below 80%

The coupled model improves absolute error on 210 of 369 holdout rows and worsens
159. Mean row-level gain over base physics is 0.915 rejection points; median gain
is 0.281, showing that a limited number of larger improvements contribute
materially to the aggregate change.

| Actual band | Rows | Mean row gain | Contribution to total MAE improvement |
|---|---:|---:|---:|
| 0–20% | 16 | +7.04 | +0.305 MAE points |
| 20–40% | 24 | +9.29 | +0.604 MAE points |
| 40–60% | 22 | +7.49 | +0.446 MAE points |
| 60–80% | 47 | +2.20 | +0.281 MAE points |
| 80–100% | 260 | -1.02 | -0.722 MAE points |

The low and middle bands together create 1.64 MAE points of improvement, while
the high band gives back 0.72 points. In contribution terms, high-band
degradation offsets approximately 79% of the final net gain. The aggregate
improvement is therefore not evidence that high-rejection behavior is solved.

### Gate strength separates useful from harmful coupling

| Coupling-gate group | Rows | Base MAE | Coupled MAE | Mean gain |
|---|---:|---:|---:|---:|
| Lowest, mean gate 0.546 | 108 | 11.64 | 12.33 | -0.69 |
| Middle, mean gate 0.768 | 89 | 14.52 | 12.93 | +1.59 |
| Highest, mean gate 0.861 | 172 | 13.50 | 11.93 | +1.57 |

Rows finally marked `mechanism_conflict` worsen slightly, from MAE 9.06 to
9.25, while `ok` rows improve from 14.37 to 13.14. This suggests that the
current conflict attenuation factor of 0.65 remains too permissive. A future
validation search should allow near-zero parameter movement for strong clashes.

### Improvement is membrane-dependent

Among membranes with at least five holdout rows, the strongest mean gains occur
for TS80 (+3.64), UTC60 (+3.03), Desal5DL (+2.29), NF270 (+2.11), and BW30
(+1.50) rejection points per row. Desal51HL worsens by 4.01 points and UTC70 by
1.17 points. NF90 changes only slightly (+0.21), despite its large support.

The result supports exact-membrane coupling but also shows that a single global
parameter model does not transfer uniformly across membrane chemistries.

### Chemical-family gains and regressions are systematic

Large compound-level improvements occur for benzylparaben (+10.62), lindane
(+7.92), benzoic acid (+5.90), ethanol (+5.64), PFOS (+3.85 across 44 rows), and
sulfamethoxazole (+2.10 across 63 rows). These gains are meaningful because
several are supported by multiple rows.

The main regressions are tryptophan (-5.41 across six rows), pentoxifylline
(-4.12 across three), thymol (-2.90 across four), sulfamethazine (-2.66 across
29), clofibric acid (-1.21 across 21), and naproxen (-0.81 across 26). The
repeat-row regressions make zwitterionic/ionizable chemistry and high-rejection
pharmaceuticals the highest-value next equation targets.

### External coupling is appropriately small but not yet beneficial

Only four of 16 external rows improve; 12 worsen. Mean external row gain is
-0.317 points, consistent with external MAE moving from 13.80 to 14.12. Mean
coupling gate is only 0.285, so the regression is bounded. The largest external
improvements are gemfibrozil (+1.07), acetaminophen/NF90 (+1.04), and mefenamic
acid (+0.74). Most high-rejection NF90 rows worsen by less than one point.

This is verified evidence that completeness gating limits damage, but it does
not establish transfer improvement. A larger external cohort with more than two
membrane types is needed before tuning external coupling strength.

### Diagnostic confidence

- **Verified:** aggregate, band, row, membrane, molecule, status and gate-group
  results above are reproduced from the saved holdout/external prediction files.
- **Strongly supported interpretation:** pore-scale and pore-diffusion movement
  drive most coupled behavior because their mean target movements exceed all
  other parameters by an order of magnitude.
- **Unresolved:** whether the weak movement of charge, hydrophobic and
  solution-diffusion terms reflects correct irrelevance or insufficient
  sensitivity in their present equations.
- **Not established:** causal physical parameter recovery. The learned modifiers
  are predictive effective parameters derived from one rejection target, not
  independently measured membrane properties.

## Runtime contract

For every prediction the coupled runtime can return:

- base physics prediction;
- raw ML log modifiers by equation parameter;
- applied modifiers after confidence gating;
- final bounded parameter values;
- every final mechanism gate and passage;
- coupling, domain, and completeness gates;
- final coupled physics prediction;
- `no_additive_residual: true`.

The separate residual v2 implementation is retained only as a benchmark. It is
not imported or called by the coupled runtime.

## Promotion decision

The architectural correction is successful and should become the basis for
future hybrid development. Statistical promotion over the saved production
model remains false because coupled MAE is 12.29 versus 10.55 internally and
14.12 versus 13.37 externally.

Recommended next step: improve the underlying charge, zwitterion, projection,
and membrane-partition equations, then retrain the same coupled parameter model.
Do not restore a final additive residual merely to improve one aggregate score.

## Artifacts

- `src/gated_hybrid_simulator.py`
- `scripts/train_coupled_gated_hybrid.py`
- `scripts/test_gated_hybrid_simulator.py`
- `models/coupled_gated_hybrid.joblib`
- `results/coupled_gated_hybrid_results.json`
- `results/coupled_gated_holdout_predictions.csv`
- `results/coupled_gated_external_predictions.csv`
