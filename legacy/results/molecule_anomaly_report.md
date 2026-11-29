# Molecule-level anomaly and failure diagnosis

## Executive Summary

- **Nineteen molecules account for all 34 large holdout errors.** A large error is defined as an absolute difference greater than 20 rejection percentage points for the existing production hybrid on the 158-row molecule-disjoint holdout.
- **Chloroform is the clearest repeat model failure:** all 6 holdout rows fail, with a mean absolute error of 46.9 points and a maximum of 62.7 points.
- **Contradictory measurements explain only part of the failures.** Seven of the 19 failing molecules occur in the contradictory-source anomaly set, accounting for 13 of the 34 failed holdout rows. The remaining 21 failures cannot be dismissed as contradictions under the current rule.
- **The common equation failure is over-rejection.** The physics baseline is often near 100% while measured rejection is low. The residual model reduces this error but cannot fully correct the most extreme low-rejection cases.

## Repeated holdout failures are concentrated in a short molecule list

The following table ranks every molecule with at least one holdout error above 20 points. “Contradictory source” means that elsewhere in the source workbook the same SMILES and rounded pore radius produced a measured-rejection spread above 30 points.

| Molecule | Holdout rows | Failed rows | Mean abs. error | Maximum abs. error | Contradictory source? |
|---|---:|---:|---:|---:|:---:|
| Chloroform | 6 | 6 | 46.9 | 62.7 | Yes |
| Phenacetine | 13 | 4 | 18.2 | 61.4 | No |
| Benzyl alcohol | 6 | 3 | 21.6 | 42.9 | No |
| Benzoic acid | 3 | 2 | 40.4 | 77.4 | No |
| Benzylparaben | 2 | 2 | 55.3 | 55.9 | No |
| Bisphenol A | 7 | 2 | 14.4 | 47.2 | Yes |
| Benzonitrile | 6 | 2 | 14.3 | 44.9 | No |
| Dichloroacetic acid | 8 | 2 | 12.7 | 31.7 | No |
| Carbadox | 1 | 1 | 62.0 | 62.0 | Yes |
| Sulfachloropyridazine | 1 | 1 | 52.3 | 52.3 | Yes |
| Bromoform | 1 | 1 | 49.0 | 49.0 | Yes |
| Ethylparaben | 2 | 1 | 21.5 | 37.4 | No |
| Propylparaben | 2 | 1 | 23.3 | 37.3 | No |
| Isopropanol | 4 | 1 | 17.5 | 35.0 | No |
| Glutamine | 4 | 1 | 14.5 | 29.4 | Yes |
| Xylitol | 4 | 1 | 12.1 | 29.3 | No |
| Linuron | 5 | 1 | 12.4 | 27.3 | No |
| Indomethacin | 18 | 1 | 3.6 | 21.7 | No |
| Diphenylaminosulfonic acid | 4 | 1 | 9.3 | 20.2 | Yes |

The most actionable non-contradictory failures are phenacetine, benzyl alcohol, benzoic acid, benzylparaben, benzonitrile, and dichloroacetic acid. They repeatedly fail despite not being marked contradictory by the current data rule.

## Chemistry explains several distinct failure modes

Thirty-two of the 34 large holdout misses are overpredictions. This is not one uniform chemical problem; the failing molecules fall into five useful mechanism groups.

### Small neutral compounds pass much more readily than the equations predict

**Chloroform, benzonitrile, benzyl alcohol, isopropanol, and phenacetine** are neutral or predominantly neutral at the reported pH. They are small enough that NF passage can be substantial, and they receive little or no Donnan exclusion. Nevertheless, the physics baseline is commonly near 100% rejection.

- **Chloroform** is the strongest repeat failure: all six holdout rows fail across NE90, NF90, UTC70, and XLE440. It is small (MW 119.4), neutral, has no hydrogen-bond donors or acceptors, zero polar surface area, and moderate hydrophobicity (SMILES-derived logP about 2.0). Its measured rejection is only 1–10%, but the hybrid predicts 36.9–71.7%. This points to an underrepresented neutral diffusive/partitioning passage pathway, compounded by possible volatilization or recovery effects in the experiment.
- **Benzonitrile** is also small and neutral (MW 103.1, logP about 1.56, polar surface area 23.8 Å²). Both failed measurements are around 5%, while predictions are 29–51%. Its compact aromatic shape can pass more readily than a spherical-size approximation suggests.
- **Benzyl alcohol** is neutral and small (MW 108.1, logP about 1.18). Its measured values span 9–76.7% across membranes, which indicates strong membrane/condition dependence. Three of six holdout rows fail. A single molecule-level rejection tendency is therefore insufficient.
- **Isopropanol** is extremely small (MW 60.1) and neutral. The 6.7% measurement is physically consistent with high NF passage; the 41.7% prediction suggests the steric/passage floor remains too restrictive for very small solutes.
- **Phenacetine** is larger (MW 179.2) but neutral, moderately hydrophobic, and relatively flat/aromatic. Four of 13 holdout rows fail across four membranes. Its maximum error of 61.4 points suggests that membrane-specific partitioning and orientation are not being represented consistently.

**Model implication:** add a neutral-solute passage branch governed by size-to-pore ratio, membrane affinity, orientation, and effective diffusivity. Volatile compounds should also carry an experimental-recovery warning rather than being treated as ordinary nonvolatile solutes.

### Weak acids expose a speciation–membrane interaction problem

**Benzoic acid, parabens, bisphenol A, dichloroacetic acid, indomethacin, sulfachloropyridazine, and diphenylaminosulfonic acid** change charge with pH. Small errors in pKa, local membrane pH, or the interpretation of the dataset's charge column can therefore create large rejection errors.

- **Benzoic acid** is mostly anionic near pH 7 (pKa about 4.2). The model predicts strong electrostatic exclusion, yet two measurements are only 2.6–6.5%, with errors up to 77.4 points. Plausible explanations include charge screening, an oppositely charged/local membrane environment, concentration polarization, or a charge column that does not match the experimental pH. This is a genuine equation/condition failure under the current anomaly rule.
- **Ethyl-, propyl-, and benzylparaben** are weak phenolic acids with pKa around 8.2–8.5, so they are mostly neutral at pH 7. They are also increasingly hydrophobic with alkyl/benzyl substitution. The model predicts 74–89% for failed cases, while measurements are 19–50%. This pattern is consistent with excessive steric rejection and insufficient sorption-assisted passage or membrane plasticization.
- **Bisphenol A** is predominantly neutral at pH 7 (pKa around 9.6), hydrophobic (logP about 3.4), and has two aromatic rings. Measurements range from 4.6% to nearly complete rejection across the wider source data. That variability is credible across different membranes and adsorption stages, but the present equations do not capture the transition between initial adsorption, breakthrough, and steady passage.
- **Dichloroacetic acid** is the only repeated large-error molecule whose failed rows average toward underprediction. It is strongly ionized at the reported pH (pKa about 1.26). One condition is predicted too high and another too low, indicating membrane-charge and operating-condition interactions rather than a simple global correction.
- **Sulfachloropyridazine** is partially/mostly anionic around pH 7 and highly polar. Its 13.3% measured rejection versus 65.6% prediction may reflect charge screening, speciation data inconsistency, or a membrane-specific defect/passage pathway.

**Model implication:** compute speciation from pKa and pH when reliable, but do not simultaneously treat a supplied fractional charge as an independent fixed charge. Add ionic-strength uncertainty, local pH uncertainty, and membrane-charge sign/magnitude confidence to the Donnan gate.

### Hydrophobic aromatics need time-dependent sorption and breakthrough

**Bisphenol A, parabens, linuron, and indomethacin** have moderate-to-high hydrophobicity and aromatic surface area. These compounds can show high apparent removal early through adsorption, followed by much lower steady rejection after membrane saturation. A model that combines adsorption and rejection without knowing sampling time can legitimately be wrong in either direction.

- **Benzylparaben** fails both holdout rows, making it one of the clearest family-level misses.
- **Linuron** is neutral and hydrophobic (logP about 3.0); the model overpredicts by 27.3 points.
- **Indomethacin** is large and anionic near pH 7, so high rejection is expected, but the single 21.7-point miss shows that even the correct qualitative regime is overconfident.

**Model implication:** measurement time and membrane exposure history should gate adsorption. When time is missing, the simulator should return a breakthrough range rather than one deterministic adsorption correction.

### Highly polar neutrals and zwitterion-like solutes challenge radius-only sterics

**Xylitol and glutamine** are highly polar (polar surface areas above 100 Å²) and strongly hydrated. The model overpredicts their low-rejection observations by about 29 points.

- **Xylitol** is flexible, neutral, and very hydrophilic. A single spherical Stokes radius may exaggerate exclusion because flexible molecules can orient through a pore.
- **Glutamine** has multiple ionizable groups and may be zwitterionic depending on pH. Reducing this chemistry to one scalar charge misses the simultaneous positive and negative centers and their hydration behavior.

**Model implication:** use minimum cross-sectional projection and flexibility/orientation for polyols, and represent zwitterions separately from molecules with a similar net scalar charge.

### One apparent chemical anomaly is actually an identity error

The source row labeled **Bromoform** uses the SMILES `CCC(CC)OC(=O)C(CC)CC`. That structure is not bromoform (`CHBr3`); it is an ester-like organic molecule. Its SMILES-derived molecular weight is about 186.3, whereas the workbook reports 252.7. The simulator therefore calculates descriptors for the wrong chemical structure while comparing them with a bromoform-labelled measurement.

**Data implication:** quarantine this compound until its name, SMILES, molecular weight, and rejection rows are reconciled. It should not be used for training, calibration, or mechanism conclusions in its present form.

## Molecule-specific diagnostic classification

| Molecule | Chemistry | Observed anomaly | Most likely missing element | Confidence |
|---|---|---|---|---|
| Chloroform | Small, neutral, volatile, nonpolar | 6/6 overpredicted | Neutral diffusion/partition plus recovery/volatility | High |
| Phenacetine | Neutral aromatic, moderately hydrophobic | Membrane-dependent low rejection | Membrane affinity, orientation, membrane identity | Medium-high |
| Benzyl alcohol | Small neutral aromatic alcohol | Very wide rejection across membranes | Membrane-specific pore/partition parameters | High |
| Benzoic acid | Anionic near pH 7 | Very low measured rejection despite predicted charge exclusion | Speciation, charge screening, local pH, membrane charge | Medium |
| Benzylparaben | Mostly neutral, hydrophobic, two rings | Both holdout rows strongly overpredicted | Sorption breakthrough/plasticization and pore passage | High |
| Bisphenol A | Neutral, hydrophobic, two phenols | Source values range from very low to nearly complete removal | Time-dependent adsorption and membrane dependence | High |
| Benzonitrile | Small, neutral, compact aromatic | Both failed measurements near 5% | Neutral passage and nonspherical size | High |
| Dichloroacetic acid | Small, strongly anionic | Errors change direction by condition | Condition-specific electrostatics; not a global bias | High |
| Carbadox | Large, polar, formally charged in data | Single severe low-rejection row plus source contradiction | Verify identity/charge and experimental condition first | Low-medium |
| Sulfachloropyridazine | Polar, ionizable sulfonamide | Low observed rejection despite predicted exclusion | Speciation and ionic screening | Medium |
| Bromoform label | Stored structure does not match name/MW | Chemistry identity mismatch plus contradictory measurements | Correct source identity | Very high |
| Parabens | Weak acids, mostly neutral at pH 7 | Family-wide over-rejection | Neutral hydrophobic passage and breakthrough | High |
| Xylitol | Flexible, neutral polyol | Low observed rejection despite hydration/size barrier | Orientation and flexible cross-section | Medium |
| Glutamine | Polar, potentially zwitterionic | Scalar-charge model overpredicts | Zwitterion and hydration representation | Medium |

## How the error flows through the equations

The equation trace reconstructs the exact molecule-disjoint holdout and reruns all 34 large-error rows through controlled mechanism ablations. The sequence is:

1. Molecular descriptors and operating conditions determine effective pore size, charge, hydration, diffusivity, and shape.
2. Steric, dielectric, Donnan, and dehydration partition factors are multiplied into `Phi_total`.
3. `Phi_total` and hindrance determine the reflection coefficient `sigma`.
4. Pore diffusion and solution–diffusion permeability are summed into `P_s_dynamic`.
5. Spiegler–Kedem converts `sigma`, water flux, and permeability into pore rejection.
6. A hydrophobic polymer-bypass channel may relax rejection.
7. Module averaging, rejection gain, fouling, defects, sorption breakthrough, precipitation, and LSER blending generate the final physics result.
8. The residual ML model applies a bounded, gated correction.

### The steric partition collapses first

Across the 34 failed rows, the median steric partition factor is **0.000556**. A value near zero means the solute is assigned almost no probability of entering the selective pore. The corresponding median Donnan factor is 1.0, dielectric factor 0.899, and dehydration factor 1.0. Thus the typical failed row is already nearly closed by sterics before electrostatics or dehydration can matter.

Because these barriers multiply, simple one-at-a-time removal is misleading: once sterics has closed the pore, removing Donnan alone changes almost nothing. A four-barrier Shapley decomposition accounts for this dependency:

| Barrier | Mean contribution to rejection | Median contribution |
|---|---:|---:|
| Steric/orientation | 65.9 points | 85.0 points |
| Dehydration | 5.1 | 0.0 |
| Dielectric | 1.2 | 0.02 |
| Donnan | 0.05 | 0.0 |

With all four exclusion barriers neutralized, mean physics rejection falls from approximately 100% to 27.65%, close to the failed rows' mean measured rejection of about 27.35%. This aggregate agreement does not mean every row should have zero barriers; it demonstrates that the existing exclusion stack supplies almost the entire systematic error.

### The nominal solution–diffusion pathway is erased by a control-flow shortcut

The code calculates a dense-polymer solution–diffusion permeability and adds it to pore permeability. However, the subsequent condition sets pore rejection directly to 1.0 whenever `sigma >= 0.9999`, regardless of the value of that parallel solution–diffusion permeability. Consequently, multiplying polymer permeability by 10 changes aggregate failed-row MAE by **0.0 points**.

This is an equation-graph inconsistency: a truly parallel dense-polymer pathway should remain capable of carrying solute when the aqueous pore pathway has a reflection coefficient near one. In the current implementation, the steric barrier short-circuits both pathways.

### The explicit hydrophobic bypass exists but is switched off

The simulator contains a hydrophobic permeation bypass intended for small molecules that dissolve into the polymer. Its fitted/default coefficient `hydro_gain` is exactly 0.0, so the branch never changes rejection even when `flag_steric_breakdown` is set. That flag is only passed to ML as a feature; it does not repair the physics result.

Counterfactual activation confirms that this missing edge is material:

| Counterfactual | Failed-row physics MAE | Improvement |
|---|---:|---:|
| Current physics | 72.63 | — |
| Hydrophobic gain 0.00001 | 71.69 | 0.95 |
| Hydrophobic gain 0.0001 | 65.35 | 7.29 |
| Hydrophobic gain 0.001 | 49.12 | 23.51 |
| Defect fraction 0.10 | 65.47 | 7.17 |
| Defect fraction 0.20 | 58.83 | 13.81 |
| Pore scale 1.50 | 71.82 | 0.81 |
| Donnan screening 0.10 | 72.63 | approximately 0 |
| Polymer permeability ×10 | 72.63 | 0.00 |

The 0.001 hydrophobic-gain setting is the best tested single counterfactual for 23 of 34 rows; a defect fraction is best for the other 11. These are diagnostic sweeps, not fitted or validated production parameters.

### The LSER chemical bridge is suppressed by a pore-radius unit error

The LSER combination step calculates a molecular-to-pore size ratio. Molecular radius `r_s` and pore radius `r_p` are already in metres, but the denominator uses `r_p * 1e-9`. This makes the ratio approximately one billion times too large. The resulting exponential size weight collapses toward zero, effectively removing LSER chemical-affinity influence even when Abraham descriptors are available.

Correct dimensional form:

`size_ratio = r_s / r_p`

Current form:

`size_ratio = r_s / (r_p * 1e-9)`

This error is especially relevant to parabens, phenacetine, bisphenol A, linuron, and other compounds where membrane affinity and hydrophobic partitioning should compete with aqueous-pore sterics.

### Defects help but the current bound cannot explain the lowest measurements

A 20% non-selective defect fraction can lower an ideal 100% rejection result only to approximately 80% before later adjustments. It improves failed-row physics MAE by 13.8 points but cannot reproduce 1–20% rejection cases such as chloroform, benzoic acid, carbadox, or xylitol. Therefore, a bounded defect term alone is not an adequate repair.

### The residual ML correction is doing most of the successful recovery

For these failed rows, raw physics MAE is 72.63 points. The current hybrid reduces it to 39.96 points—an improvement of 32.68 points—but still leaves 32 of 34 rows overpredicted. The required average physics correction is about −72.6 points, while the applied ML correction averages only about −32.7 points. The residual is directionally correct but cannot compensate fully for a physics graph that saturates near 100%.

### Molecule-level equation bottlenecks

| Molecule/family | Dominant equation bottleneck | Important interaction |
|---|---|---|
| Chloroform | Steric plus downstream transport floor | Even with four barriers off, mean rejection remains about 60%; neutral bypass/recovery is still missing |
| Phenacetine | Steric | Four-barrier-free rejection averages about 22%, showing that sterics creates most of the excess |
| Benzylparaben | Steric plus dehydration | Hydrophobic gain 0.001 lowers mean physics rejection to about 22%, close to measured 26% |
| Benzoic acid | Steric, dielectric, and dehydration | Donnan itself contributes little under present sign/screening logic; several barriers interact |
| Dichloroacetic acid | Steric with dielectric/dehydration | Row errors change sign after ML, so global passage correction is unsafe |
| Xylitol | Steric–dehydration interaction | Shapley attribution is approximately split between steric and dehydration |
| Indomethacin | Downstream dense-polymer/transport floor | Removing all four barriers still leaves about 92% rejection |
| Parabens/linuron | Steric plus disabled affinity bypass | LSER unit error and zero hydrophobic gain prevent chemical partitioning from relaxing rejection |

The full row-level trace, including partition factors, Shapley contributions, counterfactual predictions, and applied ML corrections, is saved in `results/equation_failure_trace_rows.csv`; the aggregate audit is saved in `results/equation_failure_trace.json`.

## Source-data contradictions are broader than model failures

The scrubber found 67 contradictory molecule–pore settings covering 383 rows and 44 unique molecules. The largest concentrations were:

| Molecule | Contradictory rows removed | Anomalous pore settings | Maximum measured spread |
|---|---:|---:|---:|
| Sulfamethoxazole | 51 | 5 | 88.9 |
| Carbamazepine | 29 | 3 | 89.9 |
| Acetic acid | 28 | 3 | 74.9 |
| 2,4-Dihydroxybenzoic acid | 26 | 2 | 85.2 |
| Glutaric acid | 26 | 2 | 74.8 |
| Bromoform | 23 | 3 | 90.6 |
| Triclosan | 21 | 3 | 57.8 |
| 2-Naphthol | 17 | 1 | 53.5 |
| Gemfibrozil | 13 | 3 | 83.4 |
| Trimethoprim | 12 | 1 | 46.9 |

These rows are not necessarily chemically impossible. The anomaly rule holds only SMILES and rounded pore radius fixed; pressure, pH, membrane chemistry, concentration, time, and study/reference may still differ. Therefore, “contradictory” means under-specified by the available comparison key, not proven erroneous.

## External failures confirm the low-rejection weakness

Four of 16 external cases exceed 20 points of absolute error: mefenamic acid/NF90 (60.8), gemfibrozil/NF90 (36.9), acetaminophen/BW30-RO (23.8), and acetaminophen/NF90 (23.4). In each case, the physics prediction is approximately 100%, reinforcing that the dominant structural failure is excessive predicted rejection when measured passage is appreciable.

## Recommended next steps

1. Model a bounded non-selective passage/defect mechanism specifically for the repeated non-contradictory failures.
2. Replace the current anomaly key with a condition-complete key including membrane identity, pressure, pH, concentration, and reference before deleting rows.
3. Add molecule-disjoint validation slices for volatile halogenated compounds, parabens, weak organic acids, and neutral aromatic compounds.
4. Give low-rejection observations higher training weight, while keeping the external set untouched for final validation.

## Further questions

- Are chloroform and bromoform names/SMILES and measured values correctly aligned in the source workbook?
- Are pore radius and membrane names sufficient to distinguish the UTC/NF experimental systems?
- Are the low measured values true membrane rejection, or do they include adsorption breakthrough, degradation, volatilization, or recovery effects?

## Caveats and assumptions

The holdout failure threshold is greater than 20 percentage points. Rankings use the existing hybrid artifact and its saved molecule-disjoint holdout. The source anomaly definition reproduces the training scrubber: same SMILES, pore radius rounded to 0.01 nm, more than one record, and measured spread above 30 points. This rule does not hold all operating conditions fixed and therefore cannot prove a record is invalid.

Sources: `data/Nature paper.xlsx`, `results/hybrid_holdout_predictions.csv`, `results/hybrid_external_predictions.csv`, and the anomaly rule in `scripts/train_hybrid_residual.py`.
