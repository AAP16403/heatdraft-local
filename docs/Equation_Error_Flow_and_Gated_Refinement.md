# RO/NF Equation Error Flow, Data Guards, and Conditional Gating

## Technical summary

The current RO/NF hybrid fails primarily because the physics graph saturates near 100% rejection before the residual model is applied. On the 34 molecule-disjoint holdout rows where the existing hybrid misses by more than 20 rejection percentage points, raw physics has a mean absolute error (MAE) of 72.63 points and positive bias of 72.63 points. The residual ML correction reduces MAE to 39.96 points, but 32 of 34 rows remain overpredicted.

Dependency-aware attribution identifies steric/orientational exclusion as the dominant source of excess rejection: it contributes 65.9 rejection points on average and 85.0 points at the median. Donnan exclusion contributes only 0.05 points on average in this failure cohort. The median steric partition factor is 0.000556, effectively closing the selective pore before most other mechanisms can influence transport.

Four implementation conditions amplify this saturation:

1. A `sigma >= 0.9999` shortcut forces rejection to 1.0 and prevents the nominally parallel solution–diffusion permeability from carrying solute.
2. The explicit hydrophobic polymer-bypass equation is inactive because `hydro_gain = 0.0`.
3. The LSER bridge contains a pore-radius unit error that makes the molecular-to-pore size ratio approximately (10^9) too large and suppresses chemical-affinity weighting.
4. `flag_steric_breakdown` is diagnostic metadata for ML, but does not gate or relax the physics equation that triggered it.

A fifth root problem is **mechanism-gate incompleteness and poor gate wiring**. Several current gates only create flags, use insufficient evidence, or activate a correction that is later neutralized. Necessary identity, unit, membrane-regime, saturation-escape, solution–diffusion, zwitterion, sorption-stage, domain, and equation-structure gates are absent. Consequently, mechanisms can run when their assumptions are unsupported, remain off when needed, or report activation without affecting transported values.

Data handling also requires stronger guards. The entry labelled “Bromoform” contains a non-bromoform SMILES, creating a direct identity mismatch between name, molecular weight, descriptors, and rejection measurements. The current contradiction scrubber compares only SMILES and rounded pore radius, so it can incorrectly label rows contradictory when pressure, pH, membrane identity, concentration, time, and study differ.

The recommended design is a validated, provenance-aware input layer feeding condition-gated mechanisms that remain genuinely parallel. Mechanism outputs should be combined using confidence weights and physical bounds, followed by a guarded residual correction. Promotion should require improvement on both molecule-disjoint and external validation.

---

## 1. Scope and definitions

### 1.1 Evaluation cohort

This report analyzes the existing production hybrid’s molecule-disjoint holdout:

- Total holdout rows: 158
- Large-error threshold: absolute prediction error greater than 20 rejection percentage points
- Large-error rows: 34
- Unique failing molecules: 19
- Large overpredictions: 32
- Large underpredictions: 2

The error is defined as:

\[
e = R_{prediction} - R_{measured}
\]

Positive error means rejection is overpredicted. MAE is:

\[
MAE = \frac{1}{N}\sum_{i=1}^{N}|e_i|
\]

### 1.2 What “data anomaly” means here

The current scrubber marks a molecule–pore group anomalous when:

- SMILES is identical;
- pore radius rounded to 0.01 nm is identical;
- more than one observation exists; and
- maximum measured rejection minus minimum measured rejection exceeds 30 points.

This is an under-specified contradiction rule, not proof that a measurement is chemically impossible. It does not hold membrane identity, pressure, pH, concentration, ionic strength, measurement time, temperature, or study reference constant.

### 1.3 Evidence artifacts

The quantitative findings are reproduced by:

- `results/hybrid_holdout_predictions.csv`
- `results/hybrid_external_predictions.csv`
- `results/equation_failure_trace_rows.csv`
- `results/equation_failure_trace.json`
- `scripts/trace_equation_failures.py`
- `data/Nature paper.xlsx`

---

## 2. Observed failure concentration

Nineteen molecules generate all 34 large holdout errors.

| Molecule | Failed rows | Maximum error | Source contradiction flag |
|---|---:|---:|:---:|
| Chloroform | 6 | 62.7 | Yes |
| Phenacetine | 4 | 61.4 | No |
| Benzyl alcohol | 3 | 42.9 | No |
| Benzoic acid | 2 | 77.4 | No |
| Benzylparaben | 2 | 55.9 | No |
| Bisphenol A | 2 | 47.2 | Yes |
| Benzonitrile | 2 | 44.9 | No |
| Dichloroacetic acid | 2 | 31.7 | No |
| Carbadox | 1 | 62.0 | Yes |
| Sulfachloropyridazine | 1 | 52.3 | Yes |
| Bromoform label | 1 | 49.0 | Yes; identity mismatch also present |
| Ethylparaben | 1 | 37.4 | No |
| Propylparaben | 1 | 37.3 | No |
| Isopropanol | 1 | 35.0 | No |
| Glutamine | 1 | 29.4 | Yes |
| Xylitol | 1 | 29.3 | No |
| Linuron | 1 | 27.3 | No |
| Indomethacin | 1 | 21.7 | No |
| Diphenylaminosulfonic acid | 1 | 20.2 | Yes |

Only 13 of the 34 failed rows belong to molecules caught by the current contradiction rule. Data ambiguity explains part of the observed failure, but not the majority.

---

## 3. Current equation graph

The simulator evaluates the following dependency chain:

```text
Input values and provenance
        │
        ├── molecular descriptors: MW, radius, LogP, TPSA, HBD/HBA, shape
        ├── operating conditions: pore, pressure, pH, concentration, time
        └── membrane properties: zeta, contact angle, charge, roughness
        │
        ▼
Effective pore geometry
  pore scale → compaction → plasticization → orientation
        │
        ▼
Molecular transport state
  ionization → hydration → diffusivity → steric radius
        │
        ▼
Partition factors
  Φsteric × Φdielectric × ΦDonnan × Φdehydration
        │
        ▼
Reflection coefficient σ and concentration-polarization loop
        │
        ▼
Pore diffusion + nominal solution–diffusion permeability
        │
        ▼
Spiegler–Kedem rejection
        │
        ├── hydrophobic bypass (currently gain = 0)
        ▼
Module-averaged passage
        │
        ├── reject gain
        ├── fouling/time factors
        ├── defect passage
        ├── sorption breakthrough
        ├── precipitation
        └── LSER bridge
        ▼
Physics rejection
        │
        ├── domain/regime gate
        └── residual ML correction
        ▼
Final hybrid rejection
```

The graph is highly nonlinear. When one multiplicative partition factor approaches zero, downstream sensitivity to other parameters collapses. Therefore, independent parameter importance or one-at-a-time ablation is insufficient; interaction-aware attribution is required.

---

## 4. Where the error first enters

### 4.1 Steric partition saturation

For the 34 failed rows, median partition factors are:

| Factor | Median | Interpretation |
|---|---:|---|
| Steric/orientation | 0.000556 | Nearly no entry into the selective pore |
| Donnan | 1.000000 | Usually no additional Donnan exclusion |
| Dielectric | 0.899318 | Mild typical exclusion, stronger in selected ions |
| Dehydration | 1.000000 | Usually inactive, but strong for selected polyols/parabens |

The factors enter multiplicatively:

\[
\Phi_{total}=\Phi_{steric}\Phi_{diel}\Phi_{Donnan}\Phi_{dehyd}
\]

When \(\Phi_{steric}\approx0\), \(\Phi_{total}\approx0\) regardless of the other factors. This drives the reflection coefficient toward one and saturates rejection.

### 4.2 Interaction-aware Shapley attribution

A four-mechanism Shapley analysis evaluates all 16 active/inactive combinations of steric, Donnan, dielectric, and dehydration barriers for every failed row. It distributes interaction effects fairly across mechanisms.

| Barrier | Mean rejection contribution | Median contribution |
|---|---:|---:|
| Steric/orientation | 65.9 points | 85.0 points |
| Dehydration | 5.1 | 0.0 |
| Dielectric | 1.2 | 0.02 |
| Donnan | 0.05 | 0.0 |

Removing all four barriers reduces mean physics rejection from approximately 100% to 27.65%. Mean measured rejection in the same failed-row cohort is approximately 27.35%.

This is an aggregate diagnostic, not evidence that every physical barrier should be removed. It proves that the present barrier graph supplies nearly all aggregate positive bias.

---

## 5. Verified equation and control-flow defects

### 5.1 Near-unity reflection erases parallel solution–diffusion

The simulator computes:

\[
P_{s,dynamic}=P_{s,pore}+P_{SD}
\]

but later applies the branch:

```python
if P_s_dynamic <= 1e-15 or sigma >= 0.9999:
    R_pore = 1.0
```

The `sigma >= 0.9999` condition ignores `P_SD` even though it was described as a parallel dense-polymer pathway. A tenfold polymer-permeability multiplier produces no aggregate change in the failed-row cohort.

Required refinement:

- calculate aqueous-pore passage from pore-specific reflection and permeability;
- calculate dense-polymer passage independently;
- combine solute fluxes or permeate concentrations after each pathway is evaluated;
- never allow aqueous-pore `sigma` to suppress a physically separate polymer path.

### 5.2 Hydrophobic bypass is defined but disabled

The hydrophobic bypass is multiplied by `hydro_gain`, currently 0.0. Consequently, the pathway never alters rejection. The simulator may emit `flag_steric_breakdown = 1`, but that flag only becomes an ML feature.

Diagnostic sweeps show:

| Counterfactual | Failed-row physics MAE | MAE improvement |
|---|---:|---:|
| Current physics | 72.63 | — |
| `hydro_gain = 0.00001` | 71.69 | 0.95 |
| `hydro_gain = 0.0001` | 65.35 | 7.29 |
| `hydro_gain = 0.001` | 49.12 | 23.51 |

The 0.001 value is the best tested single counterfactual for 23 of 34 rows. It is not a validated production value and should not be promoted without training-only fitting and molecule-disjoint validation.

### 5.3 LSER size ratio contains a unit error

Both molecular radius `r_s` and pore radius `r_p` are already in metres, but the current equation uses:

```python
size_ratio = r_s / (r_p * 1e-9)
```

The dimensionally consistent form is:

```python
size_ratio = r_s / r_p
```

The extra multiplication makes the apparent size ratio approximately one billion times too large. The exponential size weight collapses toward zero, suppressing LSER chemical-affinity influence. This disproportionately affects hydrophobic and aromatic compounds such as parabens, phenacetine, bisphenol A, and linuron.

### 5.4 Defect bounds cannot explain very low rejection alone

The defect equation combines selective passage with a non-selective fraction bounded at 0.20. A 20% defect fraction improves failed-row physics MAE by 13.81 points, but a baseline near 100% rejection generally remains near 80% after this correction. It cannot reproduce 1–20% measurements by itself.

### 5.5 Donnan tuning cannot repair steric saturation

Reducing Donnan strength to 10% changes failed-row physics MAE by approximately 0.003 points. This is expected because the median Donnan partition factor is already 1.0 and the steric barrier has closed the pore first.

### 5.6 Pore-scale changes are too weak in the tested range

Increasing inferred pore scale to 1.50 improves failed-row physics MAE by only 0.81 points. This indicates either:

- orientation/steric equations remain too steep;
- the operative polymer pathway is not being represented;
- pore radius values do not describe the effective transport free volume; or
- downstream rejection logic maintains saturation after pore relaxation.

### 5.7 Mechanism gating is itself a root failure

The simulator does not have a complete gate layer between resolved inputs and mechanism equations. Instead, gating is distributed across local `if` statements, continuous flags, default parameters, and ML features. This creates four distinct failure types:

1. **Detection without intervention:** a failure condition is recognized but does not alter physics.
2. **Activation without effective circulation:** a mechanism is calculated but its contribution is overwritten or short-circuited downstream.
3. **Activation with insufficient evidence:** a mechanism runs from weak proxies or default values without confidence attenuation.
4. **Missing mechanism arbitration:** mutually dependent, competing, or parallel mechanisms have no central rule controlling how they coexist.

#### Existing gates that do not function adequately

| Existing gate/condition | Intended purpose | Actual problem | Consequence |
|---|---|---|---|
| `flag_steric_breakdown` | Detect small hydrophobic solutes that violate pore-only assumptions | Becomes an ML feature only | Physics remains saturated after detecting its invalid regime |
| `hydro_gain > 0` | Activate polymer-dissolution bypass | Gain is 0.0 | Bypass is always inactive |
| `sigma >= 0.9999` | Handle limiting Spiegler–Kedem behavior | Forces rejection to one and erases parallel `P_SD` | Solution–diffusion cannot rescue sterically blocked compounds |
| Debye-length Donnan flag | Suppress electrostatics under strong screening | Ionic strength may be inferred from trace feed concentration | Gate can use the wrong physical quantity |
| Co-ion sign test | Apply Donnan exclusion only to repelled ions | Depends on uncertain charge sign and effective membrane charge | Incorrect provenance can silently disable electrostatics |
| Wenzel gate | Activate roughness/wetting correction | Hydrophilic surfaces can be treated as automatically active | Weak roughness evidence can modify contact angle |
| XDLVO threshold | Activate adhesion/fouling | Uses a hard threshold and uncertain surface-energy inputs | False precision around the threshold |
| Plasticization condition | Expand pores for small neutral hydrophobic solutes | Uses MW, scalar charge, and LogP without polymer identity, activity, or time | Can activate outside a supported regime |
| Sorption breakthrough condition | Model time-dependent breakthrough | Missing/zero time returns steady rejection without uncertainty | Unknown stage is treated as known |
| Solubility presence check | Activate precipitation override | Ignores solubility confidence and measurement definition | Unsupported precipitation may become removal |
| LSER descriptor completeness | Activate affinity bridge | Does not guard size units or membrane domain | Complete descriptors still produce effectively zero influence |
| Defect fraction presence | Add non-selective passage | No membrane-evidence gate | Defect becomes a generic fitting knob |
| Residual feature-domain gate | Reduce ML correction out of domain | Operates after saturated physics | Cannot safely repair missing physics |

#### Necessary gates currently absent

| Missing gate | Problem it prevents | Severity if absent |
|---|---|---|
| Chemical identity gate | Wrong name/SMILES/MW entering descriptors | Critical |
| Unit-integrity gate | Double conversions and dimensionally invalid ratios | Critical |
| Parameter provenance gate | Defaults treated like measurements | High |
| Membrane-regime gate | Porous and dense-polymer assumptions mixed | Critical |
| Steric-validity gate | Exclusion applied with uncertain geometry | High |
| Steric-saturation escape gate | Near-zero partition blocking parallel pathways | Critical |
| Independent solution–diffusion gate | Dense-polymer transport erased by pore reflection | Critical |
| Hydrophobic-partition gate | Neutral hydrophobic passage missing or globally activated | High |
| Plasticization evidence gate | Swelling inferred from LogP/MW alone | High |
| Charge-mode gate | Effective and nominal charge interpreted inconsistently | Critical |
| Zwitterion gate | Net charge hiding separated charge centers | High |
| Dielectric-confidence gate | Born exclusion applied from uncertain dielectric/radius | Medium–high |
| Dehydration-validity gate | Flexible polyols treated as rigid hydrated spheres | High |
| Sorption-stage gate | Early adsorption and steady breakthrough conflated | High |
| Fouling-regime gate | Barrier-enhancing fouling and damage conflated | High |
| Defect-evidence gate | Molecule errors absorbed into membrane defects | High |
| Precipitation-evidence gate | Solubility uncertainty converted into removal certainty | Medium–high |
| Concentration-polarization gate | Trace concentration substituted for electrolyte conditions | High |
| Calibration-domain gate | Mechanisms extrapolated beyond training | Critical |
| Equation-structure-failure gate | Parameter search continues after sensitivity collapses | Critical |

#### Why flags are not gates

A diagnostic flag records a condition:

```python
flag_steric_breakdown = 1.0
```

A functional gate controls a declared consumer:

```python
hydro_gate = applicability * input_confidence * domain_confidence
J_hydro = hydro_gate * calculate_hydrophobic_flux(state)
```

For every gate, the runtime must declare inputs and units, provenance requirements, applicability and confidence equations, calibrated domain, controlled flux, fallback behavior, warnings, and tests. If no downstream consumer changes, the item is observability metadata—not a mechanism gate.

#### Gate-circulation invariant

Every mechanism contribution should satisfy:

\[
J_{s,i}^{applied}=g_i\,c_i\,d_i\,J_{s,i}^{raw}
\]

and total transport must reconcile:

\[
J_{s,total}=\sum_iJ_{s,i}^{applied}
\]

Changing a gate must change only its declared contribution and downstream totals. A gate that changes no value is ineffective; a gate that changes undeclared mechanisms is improperly wired.

---

## 6. How chemistry maps to equation failures

### 6.1 Small neutral and volatile solutes

Relevant molecules: chloroform, benzonitrile, benzyl alcohol, isopropanol, phenacetine.

Expected physics:

- little or no Donnan exclusion;
- significant aqueous-pore or polymer diffusion for small solutes;
- membrane-partition effects dependent on polymer chemistry;
- possible recovery bias for volatile compounds.

Observed error flow:

- steric partition approaches zero;
- `sigma` approaches one;
- solution–diffusion is short-circuited;
- hydrophobic bypass is zero;
- residual ML partially lowers rejection but cannot reach the measured range.

Chloroform is especially diagnostic. All six holdout cases fail across four membranes. Mean measured rejection is about 5.2%, physics is approximately 100%, and hybrid prediction averages about 52.1%. Removing the four explicit barriers still leaves about 60% rejection, demonstrating an additional downstream transport floor or experimental-recovery issue.

### 6.2 Weak acids and condition-sensitive ions

Relevant molecules: benzoic acid, dichloroacetic acid, parabens, bisphenol A, sulfachloropyridazine, indomethacin.

Potential input conflicts:

- a fractional charge may already encode experimental pH;
- pKa/pH may independently respeciate nominal charge;
- ionic strength is often missing or derived from solute concentration rather than background electrolyte;
- membrane zeta potential may not represent internal effective charge.

Benzoic acid’s Shapley attribution is dominated by sterics, with dielectric and dehydration each adding roughly 11–12 points on average. Donnan contributes less than one point under current sign and screening logic. This contradicts the intuitive assumption that the benzoic-acid failure is principally Donnan overexclusion.

Dichloroacetic acid includes the two large underprediction cases after ML. Its response is condition-specific; a global bypass gain risks worsening one row while improving another.

### 6.3 Hydrophobic aromatics and breakthrough

Relevant molecules: benzylparaben, ethylparaben, propylparaben, bisphenol A, linuron, indomethacin.

Expected physics:

- membrane sorption can increase early apparent removal;
- saturation and breakthrough can later increase passage;
- polymer swelling or plasticization can modify free volume;
- aromatic rigidity and cross-sectional orientation matter.

Current limitations:

- measurement time is frequently absent;
- LSER weighting is suppressed by the unit error;
- hydrophobic bypass gain is zero;
- plasticization changes pore size but cannot overcome downstream saturation consistently.

Benzylparaben’s mean measured rejection is 26%. Physics is approximately 100%. A diagnostic hydrophobic gain of 0.001 lowers mean physics prediction to about 21.8%, illustrating that a polymer-partition route is structurally capable of explaining this family when properly fitted and gated.

### 6.4 Flexible polyols and zwitterions

Relevant molecules: xylitol and glutamine.

Xylitol’s Shapley attribution is approximately split between steric and dehydration. A spherical-radius description cannot adequately represent a flexible polyol’s minimum cross-section and orientation.

Glutamine can contain separated positive and negative centers while having a modest net charge. Reducing this to one scalar charge loses zwitterionic hydration and local electrostatic interactions.

### 6.5 Large hydrophobic ions with downstream transport floors

Indomethacin remains near 92% predicted rejection even after the four explicit barriers are neutralized. Its bottleneck therefore lies downstream, likely in dense-polymer diffusivity, entanglement suppression, solution–diffusion handling, or post-transport combination logic.

---

## 7. Data-passing failures and required validation guards

### 7.1 Chemical identity guard

The entry labelled Bromoform uses:

```text
CCC(CC)OC(=O)C(CC)CC
```

This is not bromoform (`CHBr3`). The workbook molecular weight is approximately 252.7, consistent with real bromoform, while the stored SMILES produces a molecular weight near 186.3. All calculated descriptors therefore describe the wrong compound.

Required guard:

1. Parse and canonicalize SMILES.
2. Calculate molecular weight from SMILES.
3. Compare calculated and supplied molecular weight using absolute and relative tolerances.
4. Compare formula/name/registry identifiers when available.
5. Quarantine mismatches before simulation or training.

### 7.1.1 Full-workbook identity audit

The complete workbook contains 1,501 model-eligible rows, 176 contaminant names, 191 raw SMILES, and 191 canonical SMILES. All SMILES parse successfully, but parsing success does not establish that the structure matches the stated compound.

Using both an absolute and relative molecular-weight tolerance:

- high mismatch: absolute difference above 20 g/mol and relative difference above 10%;
- medium mismatch: absolute difference above 5 g/mol and relative difference above 5%;
- high mismatch rows: 30;
- medium mismatch rows: 29;
- affected compound names: 14.

| Compound label | Affected rows | Severity | Main concern |
|---|---:|---|---|
| Bromoform | 24 | High | Stored structure is not bromoform |
| Glucose | 8 | Medium | SMILES includes a disconnected water component; hydrate/solvate convention differs |
| Phenylalanine | 6 | Medium | Stored connectivity/protonation requires reconciliation |
| Chlortoluron | 4 | Medium | Structure/name or molecular-weight disagreement |
| Diuron | 4 | Medium | Structure/name or molecular-weight disagreement |
| Heptafluorobutyric acid | 3 | Medium | SMILES begins with disconnected `FF`; likely malformed salt/component notation |
| Ampicillin | 2 | Medium | Hydrate/solvate component changes formula and molecular weight |
| Diatrizoate | 2 | High | Iodinated structure and supplied mass disagree materially |
| Benzyl alcohol | 1 | High | Row uses acetic-acid SMILES `CC(=O)O` |
| Dikegulac | 1 | High | Disconnected waters/solvate convention |
| Trichloroacetic acid | 1 | High | Stored multi-component SMILES does not represent simple trichloroacetic acid |
| Urea | 1 | High | Stored components represent acetone/ammonia-like fragments, not urea |

The Benzyl alcohol mismatch is particularly important because benzyl alcohol is already a repeated model-failure molecule. At least one row labelled benzyl alcohol is chemically acetic acid at the SMILES level, so molecule-level aggregation can combine different chemistry under one name.

### 7.1.2 Entity cardinality conflicts

Sixteen normalized names map to more than one canonical structure. The largest are:

- Hydrocortisone: four structures;
- 17alpha-Ethynilestradiol: three structures;
- Ampicillin, 17beta-Estradiol, Benzyl alcohol, Sucrose, Tetracycline, Albendazole, Trichloroacetic acid, Urea, Estriol, Glucose, Diuron, Estrone, Dexamethasone, and perfluorooctane sulfonate: two structures each.

Multiple structures may be legitimate when stereoisomers, salts, hydrates, or protonation states are intentional. They are unsafe for modeling unless an explicit entity layer distinguishes:

- parent compound;
- exact molecular species;
- salt/solvate/hydrate form;
- stereoisomer;
- protonation state;
- canonical neutral parent used for descriptors.

Recommended entity keys:

```text
compound_parent_id
exact_structure_id
canonical_smiles
original_smiles
form_type = neutral | ion | salt | hydrate | mixture
descriptor_structure_policy
```

Descriptors and concentration conversion must use the same declared structure policy.

### 7.2 Unit registry and conversion guard

Every input should declare source units and simulator units. Conversion must occur once at the boundary.

| Input | Common source unit | Equation unit | Required check |
|---|---|---|---|
| Pore radius | nm | m internally | Positive and plausible range |
| Pressure | kPa/bar | Pa internally | Detect unit from schema, never magnitude guessing |
| Diffusivity | cm²/s | m²/s | Multiply by (10^{-4}) exactly once |
| Concentration | mg/L | mol/m³ | Requires verified molecular weight |
| Surface charge | mC/m² | model-specific mol/m³ | Requires a documented physical conversion |
| Roughness | nm | m where used | No double conversion |
| Molecular/pore radius ratio | same unit/same unit | dimensionless | Reject mixed units |

### 7.3 Provenance guard

Each parameter should carry:

- value;
- lower and upper plausible bounds;
- units;
- provenance: measured, deterministically derived, database, ML estimate, or theory prior;
- confidence;
- source record or reference;
- missingness reason;
- whether it may activate a mechanism.

### 7.4 Charge/speciation guard

Charge handling should distinguish:

- nominal integer charge requiring pKa/pH speciation;
- measured or precomputed effective fractional charge;
- zwitterionic state;
- unknown charge.

If effective charge is supplied, it must not be multiplied by a second Henderson–Hasselbalch fraction. If nominal charge is supplied, pKa/pH must be used only when their confidence is adequate.

### 7.5 Condition-complete contradiction guard

Rows should be compared for contradiction only after grouping or matching on:

- canonical molecule identity;
- membrane name and membrane type;
- pore radius within tolerance;
- pressure within tolerance;
- pH and ionic strength within tolerance;
- concentration within tolerance;
- measurement time or exposure stage;
- temperature;
- study/reference.

Rows with important missing conditions should be labelled under-specified rather than deleted as contradictory.

### 7.5.1 Quantified scrubber failure

The current coarse rule finds 67 anomalous SMILES–pore groups and removes 383 rows. Repeating the comparison with membrane name/type, pore radius, pressure, pH, concentration, measurement time, and reference included leaves:

- condition-matched contradictory groups: 1;
- condition-matched contradictory rows: 2;
- rows no longer contradictory after condition matching: 381 of 383;
- reduction in rows labelled contradictory: 99.478%.

The only remaining condition-matched conflict is acetic acid on ES20 RO at pore radius 0.27 nm, pressure 294 kPa, pH 7, concentration 10 mg/L, time 10 min, and the same reference. Its two reported rejection values are 30.0% and 78.17%, a 48.17-point spread.

This means the current training scrubber is primarily deleting real cross-membrane, cross-condition, or cross-study variation rather than true duplicates. The downstream effects are severe:

1. **Selection bias:** difficult membrane-dependent rows are preferentially removed.
2. **Artificially simplified residual target:** ML sees less within-molecule condition variation.
3. **Incorrect anomaly attribution:** chemistry is blamed for disagreement created by omitted grouping dimensions.
4. **Reduced sample size:** 25.5% of the 1,501-row workbook is removed.
5. **Validation distortion:** molecule groups with legitimate response variability become underrepresented.

Required replacement behavior:

```text
if exact_condition_match and rejection_spread > tolerance:
    flag = duplicate_measurement_conflict
    retain rows with conflict_group_id unless provenance proves an error
elif important_conditions_missing:
    flag = under_specified_comparison
else:
    flag = legitimate_condition_variation
```

Training should use confidence/sample weights for unresolved conflicts rather than deleting all members of a coarse group.

### 7.6 Missingness and domain validity

The 1,501 eligible rows have no missing pore radius, pressure, charge, LogKow, contact angle, zeta potential, concentration, pH, time, or reference under the workbook schema. However:

- pKa1 is missing for 218 rows (14.524%);
- LogD at pH 7.4 is missing for 180 rows (11.992%);
- water solubility is missing for 9 rows (0.600%).

No rows violate the basic ranges checked for rejection (0–100%), positive pore radius, positive pressure, pH (0–14), or contact angle (0–180°). There are no exact duplicate full rows.

The apparent completeness of many fields should not be interpreted as measurement completeness. Repeated membrane and compound values may have been propagated from reference tables or defaults. Provenance must distinguish a genuinely row-measured value from a filled value.

Mechanism risk from missingness:

| Missing field | Affected mechanism | Required runtime behavior |
|---|---|---|
| pKa | Ionization/Donnan | Use supplied effective charge only, or return charge uncertainty |
| LogD | Hydrophobic partition at experimental pH | Do not substitute LogP without confidence penalty |
| Water solubility | Precipitation override | Disable precipitation override and disclose missing evidence |
| Ionic strength, not explicit in workbook audit | Donnan/Debye length | Use bounded background-electrolyte prior, not trace solute concentration |

### 7.7 Data-quality severity and automated tests

| Finding | Severity | Confidence | Downstream risk | Automated test |
|---|---|---|---|---|
| Name–SMILES identity mismatch | Critical | High | Wrong descriptors and wrong mechanism class | Name/CAS/SMILES registry reconciliation |
| MW mismatch | High | High | Wrong molar concentration and size-related features | Calculated-vs-supplied MW tolerance |
| Coarse contradiction deletion | Critical | High | Removes legitimate variation and biases training | Condition-complete duplicate key |
| Multiple structures per name | High | High | Mixed chemical entities inside one group | Parent/exact structure cardinality contract |
| Missing pKa/LogD | Medium | High | Incorrect mechanism activation | Provenance-aware not-null or fallback test |
| Disconnected SMILES components | Medium–high | High | Salt/hydrate mass and descriptor inconsistency | Fragment count plus declared form policy |
| Basic numeric range violations | Pass | High | None detected in checked fields | Maintain range assertions |

---

## 8. Required conditional mechanism gates

Each mechanism should have both an activation gate \(g_i\) and confidence \(c_i\):

\[
w_i=g_i(x)\,c_i(x), \qquad 0\leq w_i\leq1
\]

The activation gate answers “is this mechanism physically applicable?” Confidence answers “are the inputs adequate to quantify it?” They must remain separate. A mechanism may be physically applicable but uncertain, in which case uncertainty should widen rather than the mechanism being silently removed.

One bounded gate form is:

\[
g_i=\prod_k \operatorname{sigmoid}\left(s_{ik}\frac{x_k-t_{ik}}{r_{ik}}\right)
\]

where \(t_{ik}\) is a mechanism threshold, \(r_{ik}\) controls transition width, and \(s_{ik}\in\{-1,+1\}\) sets direction. Hard gates should be reserved for invalid inputs or mechanisms that are logically impossible.

Input confidence can combine provenance and uncertainty width:

\[
c_j=c_{source,j}\exp\left[-\alpha_j\frac{u_j-l_j}{\max(|v_j|,\epsilon)}\right]
\]

Mechanism confidence can use a conservative geometric mean so one essential low-confidence input matters:

\[
c_i=\left(\prod_{j\in inputs(i)}c_j^{\omega_{ij}}\right)^{1/\sum_j\omega_{ij}}
\]

The API should return \(g_i\), \(c_i\), \(w_i\), the active/inactive reason, and the parameters used.

### 8.1 Steric gate

Activate strongly only when:

- pore radius and molecular cross-section are credible;
- the membrane is plausibly pore-flow dominated;
- molecule flexibility/orientation is represented;
- the size ratio is within the calibrated domain.

Guard conditions:

- if steric partition is below a saturation threshold, emit a saturation flag;
- evaluate alternative polymer/defect pathways rather than forcing total rejection;
- reduce confidence when pore radius is inferred from MWCO using an uncalibrated relation.

### 8.2 Donnan gate

Require:

- non-negligible effective solute charge;
- reliable membrane charge sign and magnitude;
- ionic strength or bounded electrolyte prior;
- Debye length compatible with pore scale;
- clear co-ion/counter-ion treatment.

Do not use trace organic concentration as a substitute for background electrolyte without a warning and wide uncertainty.

### 8.3 Dielectric gate

Require:

- credible pore dielectric estimate;
- ionized or sufficiently polar solute;
- consistent solute radius and units;
- calibrated neutral-dipole treatment.

### 8.4 Dehydration gate

Require:

- reliable hydration descriptors;
- molecule–pore confinement sufficient to require dehydration;
- flexibility and orientation treatment for polyols;
- separate calibration for ions and neutral hydrogen-bonding solutes.

### 8.5 Solution–diffusion gate

Activate for dense-polymer transport when membrane type and polymer chemistry support it. This path must be evaluated independently from aqueous-pore `sigma`.

### 8.6 Hydrophobic-bypass gate

Possible gate inputs:

- neutral fraction;
- LogD at experimental pH rather than LogP alone;
- molecular size and aromatic rigidity;
- membrane contact angle/polymer class;
- exposure time and sorption state;
- out-of-domain confidence.

### 8.7 Sorption/breakthrough gate

Require measurement time or return an interval spanning early adsorption and steady breakthrough. Avoid treating missing time as a known steady state.

### 8.8 Defect gate

Require membrane evidence such as known defect propensity, aging, integrity testing, or fitted membrane-level latent state. Do not use molecule-specific rejection to infer production-time defect fraction.

### 8.9 Zwitterion gate

Represent separated charge centers, not only net charge. At minimum, use a categorical zwitterion flag with dedicated hydration/electrostatic calibration.

### 8.10 Gate decision matrix

| Mechanism | Activation evidence | Suppression evidence | Essential inputs | Failure response |
|---|---|---|---|---|
| Steric pore transport | Membrane has credible pore/free-volume representation | Dense nonporous membrane or size data invalid | Pore distribution, cross-section, flexibility | Return broad geometry interval |
| Donnan | Charged fraction, charged membrane, finite Debye overlap | Neutral solute, unknown charge sign, strong screening | pH, pKa/effective charge, ionic strength, membrane charge | Reduce gate and disclose |
| Dielectric | Polar/charged solute in low-permittivity confinement | No confinement or dielectric unknown | Effective charge/dipole, pore dielectric, radius | Uncertainty sampling |
| Dehydration | Hydrated solute near confinement threshold | Large pore or weak hydration | HBD/HBA, charge centers, pore size | Orientation-aware range |
| Solution–diffusion | Dense polymer pathway physically present | Unsupported membrane class | Polymer class, thickness, diffusivity, partition | Keep separate; never erased by pore sigma |
| Hydrophobic bypass | Neutral fraction and positive membrane affinity | Strong ionization, excessive size/rigidity | LogD, size, polymer chemistry, time | Default off with explicit low confidence |
| Sorption | Hydrophobic/affine solute and exposure | No affinity or saturated steady state known | time, concentration, surface area, affinity | Return early/late interval |
| Defect | Membrane integrity evidence or membrane latent prior | High-integrity verified membrane | membrane identity, age, test history | Hierarchical prior only |
| Precipitation | Feed exceeds credible effective solubility | Solubility missing or feed below threshold | concentration, MW, pH, pKa, solubility | Disable and warn |
| LSER affinity | Complete Abraham descriptors and compatible membrane calibration | Unit failure or out-of-domain descriptors | E, S, A, B, V, polymer coefficients | Gate to zero; do not fabricate |

### 8.11 Saturation and structural-failure guards

The runtime should identify when the equation graph loses sensitivity:

```text
steric_saturation = phi_steric < 1e-4
reflection_saturation = sigma > 0.9999
prediction_saturation = R_physics > 99.5
parameter_insensitivity = max_parameter_sweep_delta < 2 points
```

If two or more saturation conditions occur, set:

```text
equation_status = "structure_limited"
```

and require evaluation of independent bypass pathways. If bounded plausible parameter sweeps cannot move the result toward the target during offline calibration, classify the case as `equation_structure_failure`, not as a missing-parameter problem.

### 8.12 Gate pseudocode

```python
validated = validate_and_resolve(raw_inputs)

steric = evaluate_steric(validated)
donnan = evaluate_donnan(validated) if donnan_gate(validated) else inactive()
dielectric = evaluate_dielectric(validated) if dielectric_gate(validated) else inactive()
dehydration = evaluate_dehydration(validated) if dehydration_gate(validated) else inactive()

pore_flux = evaluate_pore_flux(
    steric=steric,
    donnan=donnan,
    dielectric=dielectric,
    dehydration=dehydration,
)

sd_flux = evaluate_solution_diffusion(validated) if sd_gate(validated) else zero_flux()
hydro_flux = evaluate_hydrophobic_flux(validated) if hydro_gate(validated) else zero_flux()
defect_flux = evaluate_defect_flux(validated) if defect_gate(validated) else zero_flux()

physics = combine_parallel_fluxes(pore_flux, sd_flux, hydro_flux, defect_flux)
physics = apply_supported_post_transport_effects(physics, validated)

status = diagnose_saturation_and_domain(physics, validated)
residual = residual_model.predict(physics.features)
residual_gate = domain_gate * confidence_gate * regime_gate
final = clip(physics.rejection + residual_gate * residual, 0, 100)
```

---

## 9. Refined parallel transport architecture

The selective aqueous-pore, dense-polymer, hydrophobic, and defect paths should remain parallel:

\[
J_{s,total}=J_{s,pore}+g_{SD}J_{s,SD}+g_{hydro}J_{s,hydro}+g_{defect}J_{s,defect}
\]

Each pathway produces solute flux under its own assumptions. The permeate concentration follows from total solute and water flux:

\[
C_p=\frac{J_{s,total}}{J_w}
\]

and rejection is:

\[
R=1-\frac{C_p}{C_f}
\]

This formulation prevents steric reflection in the aqueous pore from erasing solution–diffusion or defect passage.

Mechanism confidence should widen uncertainty rather than simply switching uncertain physics fully on:

\[
R_{physics}\sim f(x,\theta),\qquad \theta_i\sim p(\theta_i\mid provenance,confidence)
\]

---

## 10. Guarded residual hybrid

After physics refinement:

\[
R_{final}=\operatorname{clip}\left(
R_{physics}+g_{domain}g_{confidence}g_{regime}\Delta R_{ML},
0,100\right)
\]

Required residual guards:

- molecule-disjoint training and evaluation;
- external dataset untouched during fitting;
- correction cap depending on physics confidence and rejection regime;
- out-of-domain distance gate;
- stronger audit for low-rejection predictions;
- no measured rejection as a runtime input;
- correction provenance returned in API details;
- fallback to the established hybrid when the experimental architecture is uncertain.

Current failed-row results show why the residual remains necessary: it improves MAE by 32.68 points. However, it cannot reliably remove a mean physics bias of 72.63 points when its average applied correction is only about −32.7 points.

---

## 11. Recommended implementation order

### Phase 1 — correctness and guards

1. Fix the LSER radius unit error.
2. Add name–SMILES–MW validation and quarantine Bromoform mismatch rows.
3. Add an explicit unit registry and conversion boundary.
4. Separate nominal and effective charge handling.
5. Replace the contradiction scrubber with a condition-complete comparison.
6. Add saturation warnings for near-zero partition and near-unity reflection.
7. Create a central gate registry and classify every current flag as diagnostic-only or equation-controlling.
8. Add tests proving that each equation-controlling gate changes its declared downstream consumer.

### Phase 2 — equation graph refinement

1. Separate pore and dense-polymer solute fluxes.
2. Remove the `sigma >= 0.9999` shortcut for independent polymer passage.
3. Implement confidence-bearing mechanism gates.
4. Add flexible cross-section and zwitterion handling.
5. Return mechanism-level contributions and uncertainty.
6. Implement membrane-regime, steric-validity, saturation-escape, independent solution–diffusion, hydrophobic, charge-mode, sorption-stage, defect-evidence, and calibration-domain gates.
7. Enforce gate–flux reconciliation for every prediction.

### Phase 3 — bounded calibration

1. Fit hydrophobic gain and related parameters on training molecules only.
2. Fit membrane-level defect/transport latent parameters with hierarchical shrinkage.
3. Optimize low-rejection weighting without using external data.
4. Retrain the residual model against corrected physics.

### Phase 4 — validation and promotion

The refined model should be promoted only when all conditions pass:

- holdout MAE no worse than the existing hybrid;
- external MAE no worse than the existing hybrid;
- improved 0–20% and 20–40% rejection bands;
- no material degradation in 80–100% rejection;
- uncertainty intervals calibrated to their nominal coverage;
- no increase in chemically invalid predictions;
- stable results across molecule-disjoint seeds and membrane/reference slices.

---

## 12. Required verification matrix

### 12.1 Unit and identity tests

| Test | Expected invariant |
|---|---|
| Radius ratio | Same physical result for equivalent nm and m inputs after boundary conversion |
| Pressure conversion | 1 bar, 100 kPa, and 100,000 Pa map to the same internal state |
| Diffusivity conversion | 1 cm²/s maps to (10^{-4}) m²/s exactly once |
| MW consistency | Supplied and SMILES-derived MW remain within declared form-specific tolerance |
| Fragment handling | Salt/hydrate/mixture SMILES require declared descriptor policy |
| Charge mode | Effective charge bypasses respeciation; nominal charge uses pKa/pH once |

### 12.2 Equation isolation tests

| Test | Expected behavior |
|---|---|
| Increase pore radius | Steric rejection must not increase, all else equal |
| Increase defect fraction | Rejection must not increase |
| Increase independent polymer permeability | Passage must increase even when pore `sigma` is one |
| Set hydrophobic gain to zero | Hydrophobic flux must be exactly zero |
| Remove all barriers | Barrier-attributed rejection must reconcile to the full-barrier prediction |
| Set solute charge to zero | Donnan contribution must be zero |
| Increase ionic strength | Co-ion Donnan exclusion should weaken monotonically in its calibrated domain |
| Increase measurement time | Sorption transient should move consistently toward defined steady state |

### 12.3 Dependency and reconciliation tests

For every prediction, mechanism accounting should reconcile:

\[
J_{s,total}-\sum_iJ_{s,i}=0
\]

within numerical tolerance. Attribution should also reconcile:

\[
R_{full}-R_{no\ barriers}=\sum_i\phi_i^{Shapley}
\]

The runtime should fail tests when a mechanism is described as parallel but is controlled by another pathway’s reflection coefficient.

### 12.4 Data-grain tests

- No training row may be deleted as contradictory unless the complete comparison key matches.
- Molecule-disjoint splits must use canonical exact-structure or parent-compound IDs according to a documented policy.
- External molecules must remain excluded from parameter and residual fitting.
- Reference-database priors may use physical inputs but never measured rejection at runtime.
- Duplicate conflict groups must remain traceable through stable IDs.

### 12.5 Molecule-family validation slices

Report performance separately for:

- small neutral volatile compounds;
- small neutral polar compounds;
- weak acids near pKa;
- strongly ionized acids/bases;
- hydrophobic aromatic neutrals;
- polyols and flexible molecules;
- zwitterions;
- large hydrophobic ions;
- PFAS and other persistent anions;
- identity-verified versus identity-uncertain rows.

Each slice should report count, MAE, RMSE, bias, within-20 rate, physics saturation rate, mean residual gate, and uncertainty coverage.

### 12.6 Promotion gates

Promotion should be blocked if any of the following occurs:

- identity-critical rows remain in training;
- condition-aware duplicate conflicts are silently removed;
- full holdout MAE improves but the low-rejection band worsens materially;
- external MAE worsens beyond a predefined tolerance;
- uncertainty coverage is materially below nominal;
- more than a defined share of rows return `structure_limited` without a fallback;
- residual corrections grow because physics became less accurate;
- mechanism flux reconciliation fails.
- any required mechanism lacks applicability, input-confidence, and domain gates;
- any equation-controlling gate has no verified downstream consumer;
- a diagnostic flag is presented as an active mechanism gate;
- a parallel pathway can still be suppressed by another pathway’s gate.

---

## 13. Detailed molecule-level diagnostic signatures

| Molecule | Mean measured | Mean physics | Mean hybrid | Main Shapley driver | Four-barrier-free rejection | Best tested single change |
|---|---:|---:|---:|---|---:|---|
| Chloroform | 5.2 | 100.0 | 52.1 | Steric, 39.8 points | 60.2 | Hydrophobic gain 0.001 |
| Phenacetine | 34.8 | 100.0 | 74.9 | Steric, 77.8 | 22.2 | Hydrophobic gain 0.001 |
| Benzyl alcohol | 33.0 | 99.9 | 38.8 | Steric, 38.1 | 61.9 | Hydrophobic gain 0.001 |
| Benzoic acid | 4.5 | 100.0 | 58.9 | Steric, plus dielectric/dehydration | 0.0 | Defect 0.20 among tested set |
| Benzylparaben | 26.0 | 100.0 | 81.3 | Steric 74.5; dehydration 21.9 | 3.6 | Hydrophobic gain 0.001 |
| Bisphenol A | 29.8 | 100.0 | 65.2 | Steric 31.1; dehydration 21.4 | 47.5 | Hydrophobic gain 0.001 |
| Benzonitrile | 5.3 | 99.9 | 40.0 | Steric, 44.8 | 55.1 | Hydrophobic gain 0.001 |
| Dichloroacetic acid | 58.9 | 99.8 | 53.8 | Steric 87.4 with dielectric/dehydration | 0.0 | Defect 0.10 among tested set |
| Carbadox | 14.1 | 99.9 | 76.1 | Steric, 99.5 | 0.0 | Defect 0.20 |
| Sulfachloropyridazine | 13.3 | 99.9 | 65.6 | Steric, 99.8 | 0.0 | Defect 0.20 |
| Bromoform-labelled row | 34.0 | 100.0 | 83.0 | Invalid identity; attribution not trustworthy | 0.0 | Quarantine/correct identity |
| Ethylparaben | 50.0 | 100.0 | 87.4 | Steric, 99.9 | 0.0 | Hydrophobic gain 0.001 |
| Propylparaben | 50.0 | 100.0 | 87.3 | Steric, 99.9 | 0.1 | Hydrophobic gain 0.001 |
| Isopropanol | 6.7 | 99.0 | 41.7 | Steric, 98.9 | 0.0 | Defect 0.20 among tested set |
| Glutamine | 31.0 | 99.9 | 60.4 | Steric, 97.9 | 0.0 | Defect 0.20 |
| Xylitol | 15.0 | 100.0 | 44.3 | Steric/dehydration split | 0.0 | Defect 0.20 |
| Linuron | 53.1 | 100.0 | 80.4 | Steric, 100.0 | 0.0 | Hydrophobic gain 0.0001 |
| Indomethacin | 68.8 | 100.0 | 90.5 | Downstream floor; steric only 7.7 | 92.3 | Hydrophobic gain 0.001 |
| Diphenylaminosulfonic acid | 74.0 | 100.0 | 94.2 | Steric, 95.8 | 0.0 | Defect 0.20 |

Interpretation cautions:

- “Best tested change” means lowest error among a small diagnostic set, not scientific identification or fitted optimality.
- Four-barrier-free results reveal downstream transport floors but are not proposed predictions.
- Molecules with changing error direction across conditions require membrane/condition gates rather than molecule-global corrections.

---

## 14. Observability and API diagnostic contract

Every opt-in detailed prediction should expose:

```json
{
  "prediction": 0.0,
  "prediction_interval": {"lower": 0.0, "upper": 0.0, "level": 0.8},
  "physics_prediction": 0.0,
  "hybrid_correction": 0.0,
  "equation_status": "ok | structure_limited | invalid_input | out_of_domain",
  "resolved_parameters": {},
  "mechanisms": {
    "steric": {"active": true, "gate": 0.0, "confidence": 0.0, "contribution": 0.0},
    "donnan": {"active": false, "reason": "neutral_solute"},
    "solution_diffusion": {"active": true, "solute_flux": 0.0},
    "hydrophobic": {"active": false, "reason": "low_confidence_logD"},
    "defect": {"active": false, "reason": "no_membrane_evidence"}
  },
  "guards": [],
  "warnings": [],
  "model_versions": {}
}
```

Required guard codes include:

```text
IDENTITY_SMILES_MW_MISMATCH
MULTI_FRAGMENT_STRUCTURE_UNDECLARED
UNIT_CONVERSION_AMBIGUOUS
EFFECTIVE_AND_NOMINAL_CHARGE_CONFLICT
IONIC_STRENGTH_INFERRED_LOW_CONFIDENCE
STERIC_PARTITION_SATURATED
REFLECTION_SATURATED
PARALLEL_PATH_SUPPRESSED
MISSING_MEASUREMENT_TIME
OUTSIDE_MECHANISM_CALIBRATION_DOMAIN
EQUATION_STRUCTURE_FAILURE
```

This contract makes failures inspectable without exposing measured rejection to production inference.

---

## 15. Robustness checks and limitations

- The counterfactual hydrophobic-gain and defect values are sensitivity tests, not fitted production parameters.
- Mechanism Shapley attribution depends on the chosen neutralization definitions, but is superior to one-at-a-time ablation for this multiplicative graph.
- Removing all barriers matching mean measured rejection is an aggregate observation and does not validate barrier-free predictions row by row.
- Some rejection variation may reflect adsorption, degradation, volatilization, recovery, or experimental definitions rather than membrane permeation alone.
- The source workbook combines multiple studies and may not contain every condition required to make rows directly comparable.
- The existing external set has only 16 rows, so small MAE differences have high uncertainty.
- The identity mismatch verified for Bromoform suggests a complete name–SMILES–MW audit should be run across the entire dataset.

---

## 16. Reproducibility

Run the equation trace from the workspace root with `src` and `scripts` on `PYTHONPATH`:

```powershell
$env:PYTHONPATH='F:\heatdraft local\src;F:\heatdraft local\scripts'
C:\Python314\python.exe scripts\trace_equation_failures.py
```

Expected outputs:

- `results/equation_failure_trace.json`
- `results/equation_failure_trace_rows.csv`

Run the complete data-quality audit:

```powershell
$env:PYTHONPATH='F:\heatdraft local\src;F:\heatdraft local\scripts'
C:\Python314\python.exe scripts\deep_data_quality_audit.py
```

Additional outputs:

- `results/deep_data_quality_audit.json`
- `results/chemical_identity_anomalies.csv`
- `results/condition_aware_contradictions.csv`

The script reconstructs the same molecule-disjoint split used by hybrid training, selects rows with hybrid absolute error above 20 points, evaluates counterfactual parameters, and computes four-barrier Shapley contributions.

---

## 17. Source locations

- Main simulator: `src/simulate_removal.py`
- Hybrid runtime: `src/hybrid_rejection.py`
- Hybrid training: `scripts/train_hybrid_residual.py`
- Equation trace: `scripts/trace_equation_failures.py`
- Holdout predictions: `results/hybrid_holdout_predictions.csv`
- External predictions: `results/hybrid_external_predictions.csv`
- Trace summary: `results/equation_failure_trace.json`
- Row-level trace: `results/equation_failure_trace_rows.csv`
- Chemistry-focused companion analysis: `results/molecule_anomaly_report.md`
- Deep data-quality audit: `scripts/deep_data_quality_audit.py`
- Data-quality summary: `results/deep_data_quality_audit.json`
- Identity anomaly rows: `results/chemical_identity_anomalies.csv`
- Condition-aware conflicts: `results/condition_aware_contradictions.csv`
