# Independent Gated Hybrid V2: Parameter Wiring and Clash-Aware Equations

## Result

Version 2 wires the previously unused or underused dataset parameters into the
independent equation graph. It materially improves the equation-only simulator,
particularly for high rejection. The residual ML layer still fails on several
unseen chemical families and is therefore retained as a challenger rather than
promoted as the authoritative result.

| Metric | V1 physics | V2 physics | V1 hybrid | V2 hybrid |
|---|---:|---:|---:|---:|
| Holdout MAE, 369 molecule-disjoint rows | 15.69 | **13.20** | **11.71** | 12.68 |
| Holdout 80–100% MAE, 260 rows | 13.24 | **7.64** | **8.07** | 11.35 |
| External MAE, 16 rows | 15.33 | **13.80** | **15.25** | 15.81 |
| Holdout physics/hybrid bias | -3.94 | +2.86 | -0.51 | -5.19 |

The main target of this revision—high-rejection equation performance—improved
by 5.60 points of MAE. Overall equation MAE improved by 2.48 points and external
equation MAE improved by 1.53 points.

The v2 residual improves the v2 equation MAE from 13.20 to 12.68 overall, but it
worsens the dominant high-rejection band and the external cohort. Promotion is
therefore `false`.

## Parameters are now explicitly routed

| Dataset field | V2 equation destination | Confidence/fallback behavior |
|---|---|---|
| SMILES | identity, MW, logP, TPSA, HBD/HBA, rings, flexibility, volume radius | invalid structure stops evaluation |
| Supplied MW | identity guard and concentration conversion | material SMILES/MW conflicts are quarantined |
| Exact membrane name | train-only, support-shrunk passage-logit offset | unknown membranes receive zero offset and a warning |
| RO/NF type | regime applicability for dense, pore, charge and defect paths | unknown type becomes lower-confidence MIXED |
| Pore radius | scale, pressure compaction, swelling, steric ratio | bounded positive effective pore |
| Pressure | compaction and pressure driving force | bounded defaults when absent |
| Zeta potential | Donnan sign and magnitude | inferred zeta receives low confidence |
| Contact angle | aqueous wetting, polymer affinity, hydrophobic passage and sorption | 55° fallback receives low confidence |
| Effective fractional charge | Donnan, dielectric and dehydration equations | never speciated twice |
| pKa and pH | charge-state sensitivity/confidence and external nominal-charge speciation | pKa does not overwrite an effective charge |
| Concentration | molar feed concentration and concentration-polarization penalty | unit path is mg/L divided by g/mol = mmol/L |
| Measurement time | sorption saturation/breakthrough | missing time disables the time correction and lowers ML completeness |
| LogD 5.5/7.4 | pH interpolation for swelling, dense diffusion, hydrophobic passage and sorption | logP fallback is lower confidence |
| Minimum projection | molecular cross-section and size ratio | volume/flexibility estimate is lower confidence |
| Reference | condition-matched contradiction grouping | not used as a predictive feature |
| Removal rate | calibration/residual target only | never used during inference |

## Correct charge handling

The workbook contains many fractional charges such as -0.8735, +0.8504 and
+0.9892. These are already effective row-condition charges. Applying
Henderson–Hasselbalch again would attenuate them twice.

V2 therefore preserves the supplied effective charge. pKa is used to calculate
a proximity term

\[
q_{\mathrm{sensitivity}}=\exp(-|pH-pK_a|/1.5),
\]

which lowers confidence near a transition where a single pKa and one scalar
charge may not fully describe a multi-site or zwitterionic molecule. Nominal
external charges may still be speciated once when explicitly marked nominal.

## Contact-angle wiring

Membrane hydrophobicity is represented by

\[
H_m=\operatorname{sigmoid}\left(\frac{\theta-55}{10}\right).
\]

It affects four distinct states:

1. Aqueous pore wetting:

\[
f_{\mathrm{wet}}=1-k_{\mathrm{wet}}H_mC_\theta.
\]

2. Polymer/solute affinity, calculated from the distance between membrane and
solute hydrophobicity.
3. Hydrophobic partition passage.
4. Sorption and swelling applicability.

The calibrated wetting scale is 0.0508 and the partition scale is 0.7409. This
means the fitted model uses contact angle more strongly for membrane/solute
affinity than for directly reducing aqueous flux.

## High-rejection consensus gate

Four exclusion contributions are combined with explicit importance weights:

\[
E=0.38E_s+0.27E_D+0.14E_\epsilon+0.21E_h,
\]

where the terms are gated steric, Donnan, dielectric and dehydration exclusion.
Each contribution already contains its own applicability and confidence.

The high-rejection gate requires:

- an exclusion score above a calibrated threshold;
- support from more than one mechanism;
- agreement among the mechanisms;
- sufficient geometry, charge, contact-angle and membrane-regime confidence.

The calibrated threshold is 0.6818 and the passage-attenuation scale is 1.7369.
The aqueous pore passage is modified by

\[
P_{pore,new}=P_{pore,base}\exp(-k_{HR}G_{HR}E).
\]

This gate is responsible for much of the high-band physics improvement. It is
not allowed to erase solution-diffusion, hydrophobic or defect passage.

## Mechanism clash gate

Clash is evaluated when the exclusion equations predict low passage while
solution-diffusion, hydrophobic partition or defect equations predict material
alternative passage:

\[
C=\sigma((E-0.35)/0.08)\,
  \sigma((P_{alt}-0.025)/0.015).
\]

The calibrated clash penalty is 0.5772. A clash lowers the domain confidence of
the high-rejection gate and lowers the ML residual gate. It does not arbitrarily
choose one mechanism as correct.

On the holdout, 108 of 369 rows are marked `mechanism_conflict`; the remaining
261 are `ok`. This count is intentionally visible because it identifies where
additional measurements or a more specific transport model are needed.

## Exact-membrane empirical gate

For each membrane supported by at least four training rows, v2 calculates the
median difference between observed and physics passage logits:

\[
\Delta_m=\operatorname{median}
\left[\operatorname{logit}(P_{obs})-
\operatorname{logit}(P_{physics})\right].
\]

The offset is bounded and multiplied by support confidence

\[
C_m=\frac{n_m}{n_m+18}.
\]

It is then applied as

\[
P_m=\sigma(\operatorname{logit}(P)+G_m\Delta_m).
\]

Only training rows are used. The molecule-disjoint holdout never contributes to
the registry. Thirty-seven membranes have final train-plus-validation support.
Aliases such as `BW30-RO` and `BW30` are canonicalized to the same registry key.

Representative offsets include:

| Membrane | Training support | Confidence | Passage-logit offset |
|---|---:|---:|---:|
| NF270 | 176 | 0.907 | -0.806 |
| NF90 | 189 | 0.913 | -1.109 |
| XLE | 115 | 0.865 | -0.770 |
| NTR7450 | 30 | 0.625 | +1.144 |
| BW30 | 45 | 0.714 | -1.009 |

Negative offsets mean the training evidence supports less passage than the base
equations; positive offsets mean more passage.

## Missing-parameter completeness guard

The residual ML layer receives a multiplicative completeness gate. Missing or
inferred inputs accumulate costs:

| Condition | Cost |
|---|---:|
| ionic strength inferred | 0.50 |
| LogD replaced with logP | 1.00 |
| molecular projection estimated | 1.00 |
| membrane charge inferred | 0.75 |
| measurement time missing | 0.50 |
| contact angle inferred | 0.75 |
| membrane registry unavailable | 0.75 |

The resulting gate is

\[
G_{complete}=\exp(-0.30\sum cost).
\]

This is applied outside the tunable residual-floor parameter, so model selection
cannot silently disable it. It reduced the unguarded v2 external hybrid MAE from
18.86 to 15.81 and improved external physics further by enabling the BW30 alias.

## Calibrated equation parameters

| Parameter | Selected value |
|---|---:|
| pore scale | 0.7867 |
| steric softness | 0.5596 |
| pore diffusion scale | 0.9903 |
| solution-diffusion scale | 0.000296 |
| solution-diffusion logD slope | 0.4988 |
| solution-diffusion size scale | 0.4840 nm |
| hydrophobic passage scale | 0.000376 |
| hydrophobic logD slope | 0.00339 |
| hydrophobic size scale | 1.1846 nm |
| NF defect prior | 0.1568 |
| RO defect prior | 0.0496 |
| Donnan scale | 1.1210 |
| dielectric scale | 0.4029 |
| dehydration scale | 0.7640 |
| concentration-polarization scale | 0.6933 |
| contact wetting scale | 0.0508 |
| contact partition scale | 0.7409 |
| high-rejection scale | 1.7369 |
| high-rejection threshold | 0.6818 |
| clash penalty | 0.5772 |

The relatively high NF defect prior and near-zero independent hydrophobic scale
should be interpreted as effective fitted terms, not direct membrane-property
measurements. They show where the present equation family is still compensating
for unrepresented free-volume distributions or membrane chemistry.

## Final band results

| Actual band | Rows | V2 physics MAE | V2 hybrid MAE | Saved legacy hybrid MAE |
|---|---:|---:|---:|---:|
| 0–20% | 16 | 46.57 | **27.07** | 52.77 |
| 20–40% | 24 | 39.02 | **23.32** | 43.74 |
| 40–60% | 22 | 23.15 | **12.82** | 22.73 |
| 60–80% | 47 | 14.78 | **9.69** | 12.78 |
| 80–100% | 260 | 7.64 | 11.35 | **3.46** |

V2 creates a clearer division of labor:

- the equation layer is strongest for high rejection;
- the residual layer is useful for low and middle rejection;
- a single global residual is unsafe for some unseen high-rejection families.

## Residual selection and remaining failure

Validation selected:

- Extra Trees;
- rejection-band-balanced sample weights;
- residual confidence floor 1.0, with the independent completeness gate still
  active;
- no forced upper-tail protection;
- a ±60-point residual correction cap.

The largest remaining failures show that ±60 is still too permissive for some
unseen families. For example, sulfadiazine/NF270 physics near 76–80% is reduced
by the residual toward 34–38%, while measured rejection is 81–92%. Conversely,
benzoic acid/UTC20 remains a false-high equation case.

This is not an equation-wiring failure of the same form as v1. It is a
family-generalization failure in the global residual learner. The next model
should use cross-fitted chemistry/regime experts or a learned correction-risk
model, rather than adding another unconditional equation multiplier.

## Verification

- 37 repository tests pass.
- 12 tests directly exercise the independent v2 simulator.
- Contact angle changes both pore and hydrophobic states.
- Effective fractional charge is not re-speciated.
- pKa proximity is recorded.
- Exact-membrane offsets have the correct passage direction.
- BW30 aliases resolve consistently.
- Missing inputs reduce the ML completeness gate.
- High-rejection and clash gates remain bounded.
- Larger pores do not increase steric exclusion.
- Solution diffusion remains active under steric saturation.
- Parallel passage values reconcile.
- Diff and whitespace checks pass; only pre-existing line-ending notices remain.

## Promotion decision

Do not replace the existing production hybrid with the v2 hybrid yet. Use v2 as
a side-by-side challenger and treat `physics_prediction` as the preferred v2
output for high-rejection or parameter-poor external cases. Use the guarded
hybrid output as an additional estimate for low- and mid-rejection cases.

The next acceptance target is a cross-fitted expert residual that preserves v2
physics high-band MAE near 7.64 while retaining the current hybrid's low/mid-band
advantages and bringing external MAE below 13.80.

## Artifacts

- `src/gated_hybrid_simulator.py`
- `scripts/train_independent_gated_hybrid.py`
- `scripts/test_gated_hybrid_simulator.py`
- `scripts/analyze_independent_gated_failures.py`
- `models/independent_gated_hybrid.joblib`
- `results/independent_gated_hybrid_results.json`
- `results/independent_gated_holdout_predictions.csv`
- `results/independent_gated_external_predictions.csv`
- `results/independent_gated_compound_summary.csv`
- `results/independent_gated_failure_trace.json`
