# HeatDraft Study Guide

### Everything in the project, explained from zero: the science, the data, every model, the code, the results, and the known problems

> **Who this is for.** You, preparing to explain and defend HeatDraft. It assumes you know basic chemistry and Python. Everything else is built up from the ground: membrane physics, the machine-learning ideas, the statistics, and the code.
>
> **How to use it.** Read Parts 1–3 once to get the vocabulary. Then read Parts 4–12 with the code open beside you; every snippet gives its file and line range, so you can click through. Part 13 explains the audit findings, and Part 16 is a self-test with answers.
>
> **Companion documents.**
> - [HeatDraft_Master_Technical_Report.md](HeatDraft_Master_Technical_Report.md): the full narrative.
> - [HeatDraft_Gap_Audit_and_Improvement_Roadmap.md](HeatDraft_Gap_Audit_and_Improvement_Roadmap.md): what is missing and how to fix it.
> - `output/HeatDraft_Thesis_Story_Deck.pptx`: the plain-language slides.

---

## Contents

1. [The big picture in five minutes](#1-the-big-picture-in-five-minutes)
2. [Science primer: how a membrane rejects a molecule](#2-science-primer-how-a-membrane-rejects-a-molecule)
3. [Machine-learning and statistics primer](#3-machine-learning-and-statistics-primer)
4. [Repository map and data flow](#4-repository-map-and-data-flow)
5. [The data: loading, checking and cleaning](#5-the-data-loading-checking-and-cleaning)
6. [Missing-parameter resolution (provenance)](#6-missing-parameter-resolution-provenance)
7. [The legacy physics engine: `OmniMembraneSimulator`](#7-the-legacy-physics-engine-omnimembranesimulator)
8. [The legacy residual hybrid: `HybridRejectionPredictor`](#8-the-legacy-residual-hybrid-hybridrejectionpredictor)
9. [Bounded inverse calibration](#9-bounded-inverse-calibration)
10. [The gated simulator: `GatedTransportSimulator`, line by line](#10-the-gated-simulator-gatedtransportsimulator-line-by-line)
11. [Gated hybrids V1/V2 and the coupled V3](#11-gated-hybrids-v1v2-and-the-coupled-v3)
12. [Training, selection, evaluation and results](#12-training-selection-evaluation-and-results)
13. [The audit findings, explained with code](#13-the-audit-findings-explained-with-code)
14. [Delivery: server and dashboard](#14-delivery-server-and-dashboard)
15. [Running everything yourself](#15-running-everything-yourself)
16. [Self-test: questions a committee may ask, with answers](#16-self-test-questions-a-committee-may-ask-with-answers)
17. [Glossary](#17-glossary)

---

## 1. The big picture in five minutes

**The question.** Given a pollutant (as a SMILES string), a membrane (NF or RO), and operating conditions (pressure, pH, concentration, time), predict the **rejection**: the percentage of the pollutant the membrane holds back.

**Why it is hard.**
- Six physical effects act at once and interact: size, charge, hydration, dissolving through the polymer, sticking (sorption) and leaks.
- The data is literature-compiled: 1,501 rows from 58 papers. It is skewed toward high rejection and missing many operating conditions.

**What was built, in order.**

| # | Architecture | Idea | Why it was replaced |
|---|---|---|---|
| 1 | Pure ML (gradient boosting, then an attention network) | Learn rejection straight from table columns | Excellent on high-rejection rows; 28-point error on low-rejection rows; the random split leaked chemicals between train and test |
| 2 | Physics engine `OmniMembraneSimulator` | Equations for every mechanism | Multiplied factors: one near-zero factor forces ~100 % rejection ("saturation catastrophe"); four code defects |
| 3 | Residual hybrid `HybridRejectionPredictor` | Physics + ML predicts the leftover error and adds it | ML corrections up to −54 points: it replaced the physics rather than correcting it |
| 4 | Gated simulator + coupled hybrid (V1 → V2 → V3) | Rebuilt physics with independent parallel paths and gates; ML may only modify 13 named parameters, then the physics reruns | Accepted architecture; statistical promotion is still open (Part 13) |

**The key ideas you must be able to explain.**
1. **Molecule-disjoint testing.** A chemical appears in only one of train, validation or test.
2. **Flags are not gates.** A diagnostic that changes no output is metadata, not physics.
3. **Parallel paths add.** Solute can cross by several routes; closing one must not erase the others.
4. **ML acts through named parameters.** There is no free-form correction, so every prediction stays explainable.
5. **Honest evaluation.** Report results band by band, against constant baselines, with uncertainty, and on truly unseen data.

---

## 2. Science primer: how a membrane rejects a molecule

### 2.1 The setup

```
 feed (high pressure) ──►  | membrane |  ──► permeate (low pressure)
   concentration C_f       |  pores   |       concentration C_p
```

- **Rejection** $R = 1 - C_p/C_f$. It is reported as a percentage: R = 90 % means 10 % of the solute passes.
- **Passage** is $1-R$. Several equations in the code work in *passage*, because passages from parallel routes add.
- **NF (nanofiltration)** is a looser membrane (MWCO roughly 150–500 Da, "pores" roughly 0.3–0.6 nm). **RO (reverse osmosis)** is denser and behaves more like a solid polymer film.
- **MWCO** (molecular-weight cut-off) is the molecular weight that is about 90 % rejected. It is a crude size label for the membrane.

### 2.2 Water flux: what drives the process

$$J_w = A\,(\Delta P - \sigma\,\Delta\pi) = \frac{\Delta P - \sigma\Delta\pi}{\mu R_m}$$

| Symbol | Meaning | Units |
|---|---|---|
| $J_w$ | water flux | m/s (commonly quoted in L·m⁻²·h⁻¹, "LMH") |
| $A$ | pure-water permeability | LMH/bar |
| $\Delta P$ | applied pressure | bar or Pa |
| $\Delta\pi$ | osmotic pressure difference, $\pi = \phi\,cRT$ (van 't Hoff) | Pa |
| $\sigma$ | reflection coefficient (0 = passes freely, 1 = fully reflected) | – |
| $R_m$ | membrane hydraulic resistance | m⁻¹ |
| $\mu$ | water viscosity (0.00089 Pa·s at 25 °C) | Pa·s |

Intuition: more pressure gives more water flow. The water flow **dilutes** the solute that leaks through, so at higher flux rejection usually rises toward a plateau. That is why the Spiegler–Kedem equation below depends on flux.

### 2.3 Concentration polarization (CP)

The membrane holds solute back, so solute piles up in a thin film at the surface. The wall concentration $c_m$ ends up higher than the bulk $c_b$:

$$\frac{c_m}{c_b} = \exp\!\left(\frac{J_w}{k}\right), \qquad k = \frac{Sh\cdot D}{d_h}$$

$k$ is the mass-transfer coefficient, obtained from a Sherwood correlation:
- laminar (Lévêque): $Sh = 1.85\,(Re\,Sc\,d_h/L)^{1/3}$
- turbulent: $Sh = 0.023\,Re^{0.8}Sc^{0.33}$

where $Re = \rho u d_h/\mu$ and $Sc = \mu/(\rho D)$.

The membrane sees $c_m$, not $c_b$, so the **observed** rejection is lower than the membrane's **intrinsic** rejection:

$$R_{obs} = \frac{R_{int}}{R_{int} + (1-R_{int})\,e^{+J_w/k}}$$

> Note: the project handbook prints this with $e^{-J_w/k}$, which is a sign error (audit item ED-14). With $e^{-J/k} < 1$ you would get $R_{obs} > R_{int}$, which contradicts CP.

### 2.4 Spiegler–Kedem–Katchalsky (SKK): rejection from σ and P_s

$$R = \frac{\sigma(1-F)}{1-\sigma F},\qquad F = \exp\!\left(-\frac{(1-\sigma)J_w}{P_s}\right)$$

- $\sigma$ is the reflection coefficient: the maximum rejection reached at infinite flux.
- $P_s$ is the solute permeability (m/s): how easily the solute diffuses across.
- As $J_w\to\infty$, $F\to 0$ and $R\to\sigma$. That is the plateau.

**Worked example** (used in the audit). With $\sigma=0.95$ and $J_w/P_s = 1$:

$$F=e^{-0.05}=0.951,\quad R = \frac{0.95\times0.049}{1-0.95\times0.951}=\frac{0.0465}{0.0965}=0.48$$

The code instead uses $F = e^{-\sigma J/P_s} = e^{-0.95} = 0.387$, which gives $R = 0.92$ (Part 13.1).

### 2.5 The six rejection mechanisms

The mechanisms are expressed as **partition coefficients** $\Phi$ (0 to 1): the fraction of the solute concentration that can enter the pore compared with the bulk. A smaller $\Phi$ means stronger exclusion.

**(1) Steric (size) exclusion.** A sphere of radius $r_s$ entering a cylindrical pore of radius $r_p$ can only put its centre within $r_p - r_s$ of the axis:

$$\lambda = r_s/r_p,\qquad \Phi_{steric} = (1-\lambda)^2 \ (\lambda<1),\qquad 0\ (\lambda\ge1)$$

Hindrance factors correct transport inside the pore:
- $K_d$ (diffusion is slowed), Renkin: $K_d = 1 - 2.104\lambda + 2.09\lambda^3 - 0.95\lambda^5$
- $K_c$ (convection is modified), Bowen: $K_c = (2-\Phi)(1+0.054\lambda-0.988\lambda^2+0.441\lambda^3)$

Then $\sigma = 1 - K_c\Phi$.

**(2) Donnan (charge) exclusion.** Polyamide membranes are usually negatively charged, with fixed charge density $X_d$ in mol/m³. A **co-ion** (same sign as the membrane) is repelled. For a trace ion of valence $z$ in a 1:1 background salt of concentration $c_s$:

$$\rho = \frac{|X_d|}{2c_s},\qquad \Phi_{D} = \left(\sqrt{\rho^2+1}-\rho\right)^{|z|}$$

- More salt means a smaller $\rho$ and weaker exclusion (screening).
- The screening length is the **Debye length**: $\kappa^{-1} \approx 0.304/\sqrt{I\,[\text{M}]}$ nm, which is 3.04 nm at I = 10 mM.
- If $\kappa^{-1}$ is small compared with the pore, charge effects are screened out.

**(3) Dielectric (Born) exclusion.** Water in a tiny pore has a lower permittivity ($\varepsilon_p < 80$), so moving an ion from bulk into the pore costs energy:

$$\Delta W = \frac{z^2e^2}{8\pi\varepsilon_0 r_s}\left(\frac1{\varepsilon_p}-\frac1{\varepsilon_b}\right),\qquad \Phi_{diel} = e^{-\Delta W/kT}$$

**(4) Dehydration.** Polar molecules carry a hydration shell (hydrated radius $r_{hyd} > r_s$). If $r_s < r_p < r_{hyd}$, the molecule must shed some water, breaking hydrogen bonds. The code models the cost as proportional to (H-bond donors + acceptors) × the fraction of shell stripped.

**(5) Solution–diffusion (dissolving through the polymer).** Hydrophobic (high logP / logD) solutes dissolve into the membrane polymer and diffuse across, bypassing the aqueous pores:

$$P_{SD} = \frac{D_m K_m}{\delta_m},\qquad R = \frac{J_w}{J_w + P_{SD}}$$

This is why small hydrophobic molecules (for example chloroform) are poorly rejected even when size exclusion "should" block them.

**(6) Sorption and breakthrough.** Hydrophobic solutes first *adsorb* onto the membrane. Early samples show very high apparent rejection, which falls as the membrane saturates. A single measurement at 10 minutes can therefore overstate true steady-state rejection.

**Plus defects and leaks.** A small fraction of water passes through imperfections without any selectivity: $\text{passage} = (1-f)\,\text{passage} + f$.

### 2.6 Speciation: why pH matters

A weak acid with $pK_a$ is negatively charged when pH > pKa. Its effective charge follows Henderson–Hasselbalch:

$$z_{eff} = z\cdot\frac{1}{1+10^{pK_a - pH}}\ \ (\text{acid}),\qquad z_{eff} = z\cdot\frac{1}{1+10^{pH-pK_a}}\ \ (\text{base})$$

Example: ibuprofen (pKa ≈ 4.9) at pH 7 is about 99 % ionized, so it is strongly repelled by a negative membrane. At pH 4 it is mostly neutral.

**Zwitterions** (amino acids, some antibiotics) carry both a + and a − charge at once. Their *net* charge is ≈ 0, but they are still strongly hydrated and polar. A single net-charge number misses this, which is why tryptophan and glutamine fail in this project.

### 2.7 Diffusivity

Stokes–Einstein: $D = \dfrac{k_BT}{6\pi\mu r}$. For $r$ = 0.4 nm at 25 °C:

$$D = \frac{1.38\times10^{-23}\times298}{6\pi\times0.00089\times0.4\times10^{-9}} \approx 6.1\times10^{-10}\ \text{m}^2/\text{s}$$

---

## 3. Machine-learning and statistics primer

### 3.1 Metrics used everywhere

From `metrics()` in [scripts/train_independent_gated_hybrid.py:195-205](../scripts/train_independent_gated_hybrid.py):

```python
def metrics(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    error = predicted - actual
    denominator = np.sum((actual - actual.mean()) ** 2)
    return {
        "n": int(len(actual)), "mae": round(float(np.mean(np.abs(error))), 4),
        "rmse": round(float(np.sqrt(np.mean(error ** 2))), 4),
        "bias": round(float(np.mean(error)), 4),
        "r2": round(float(1.0 - np.sum(error ** 2) / denominator), 4) if denominator else None,
        "within_20_pct": round(float(np.mean(np.abs(error) <= 20.0) * 100.0), 2),
    }
```

| Metric | Meaning | Trap |
|---|---|---|
| **MAE** | average absolute miss, in percentage points (pp) | Dominated by whichever band holds the most rows |
| **RMSE** | penalises big misses more | — |
| **Bias** | average signed error: + means over-predicting | +40 in one band and −7 in another can average to ≈ 0 |
| **R²** | 1 − (model squared error ÷ squared error of predicting the mean) | Negative means worse than predicting the mean |
| **Within ±20** | share of rows missed by at most 20 pp | Easy to pass when most truths are 80–100 % |

**Band-stratified metrics.** The same metrics computed separately for true-rejection bands 0–20, 20–40, 40–60, 60–80 and 80–100. This is mandatory here, because 70 % of test rows sit in 80–100.

### 3.2 Train, validation and test splits, and leakage

- **Train:** fit the model.
- **Validation:** choose hyperparameters and gate strengths.
- **Test:** report once at the end.

**Leakage** is when information from the test set influences fitting. The most important form here is **chemical leakage**: the same molecule appears in train and test, so the model memorises molecule-specific behaviour. The fix is `GroupShuffleSplit` with the group set to the canonical SMILES:

```python
# scripts/train_coupled_gated_hybrid.py:151-164
groups = np.asarray([row["canonical_smiles"] for row in rows])
split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
trainval_idx, test_idx = next(split.split(np.zeros(len(rows)), actual, groups=groups))
second = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=43)
train_rel, val_rel = next(second.split(np.zeros(len(trainval_idx)),
                                       actual[trainval_idx], groups=groups[trainval_idx]))
train_idx = trainval_idx[train_rel]
val_idx = trainval_idx[val_rel]
```

This gives 780 train rows (108 molecules), 293 validation rows (36) and 369 test rows (36). The same splits are *not* membrane-disjoint or paper-disjoint. That is an open limitation.

### 3.3 Models used

| Model | What it is | Where |
|---|---|---|
| Histogram Gradient Boosting | Many small trees added sequentially; each fixes the previous trees' errors | Architecture 1a, residual candidates |
| Random Forest / Extra Trees | Many deep trees on random subsets, averaged. Extra Trees also randomises split thresholds, which smooths the output | Residual (V1/V2) and parameter-modifier (V3) models |
| TabularAttentionNet | A transformer that treats each feature as a token | Architecture 1b, [heatdraft_pipeline.py:703-763](../src/heatdraft_pipeline.py) |
| Optuna TPE | A Bayesian-style hyperparameter search | Physics calibration of the gated engine |
| L-BFGS-B + Sobol + differential evolution | Bounded numerical optimisation | Inverse calibration |

### 3.4 Residual learning vs parameter coupling

- **Residual hybrid:** $\hat y = y_{physics} + g\cdot f_{ML}(x)$. The ML learns $y - y_{physics}$. This is powerful but unexplainable: the correction is just a number.
- **Coupled (V3):** $\hat y = \text{physics}(x;\ \theta\cdot e^{g\,\Delta(x)})$. The ML learns small log-changes Δ to *named* parameters θ, and the physics recomputes the answer. Every change is to a physically meaningful dial.

### 3.5 Out-of-distribution (OOD) and gates

An **OOD distance** measures how far an input's feature vector lies outside the training range (between the 1st and 99th percentiles). A **gate** in [0, 1] multiplies a correction so it shrinks when conditions are unfamiliar or inputs are guessed. The formula `exp(-2·ood)` recurs throughout the code.

### 3.6 Uncertainty tools you should know (used by the audit)

- **Bootstrap CI.** Resample rows (or better, whole molecules) with replacement many times and recompute MAE; the 2.5th–97.5th percentiles give a 95 % interval.
- **Constant baseline.** Predict the training mean or median for every row. A model that cannot beat this adds no information.
- **Conformal prediction.** Choose an interval half-width equal to a quantile of validation errors. It then covers the truth at a guaranteed rate. This is proposed as the fix for "gates are not probabilities".

---

## 4. Repository map and data flow

```
data/Nature paper.xlsx ──► scripts/train_*.py ──► models/*.joblib, results/*.json|csv
                              │
      src/simulate_removal.py (legacy engine)      src/gated_hybrid_simulator.py (new engine)
      src/hybrid_rejection.py  (legacy hybrid)      ├─ GatedTransportSimulator
      src/parameter_resolution.py (provenance)      ├─ IndependentGatedHybrid (V1/V2)
      src/inverse_calibration.py                    └─ CoupledPhysicsHybrid (V3)
                              │
                     src/server.py (Flask) ──► app/ (dashboard)
```

| Folder | Holds |
|---|---|
| `src/` | Runtime library (the models) |
| `scripts/` | Training, calibration, benchmarks, tests, audits, deck builders |
| `models/` | Saved models (`*.joblib`), calibrated parameters (`*.json`), priors |
| `results/` | Metrics JSON, per-row prediction CSVs, failure traces |
| `datasets/` | External data (Radjenović 16 rows; Tomsovic PFAS corpus) |
| `docs/` | Reports, including this guide |

Set this before running anything:

```powershell
$env:PYTHONPATH='F:\heatdraft local\src;F:\heatdraft local\scripts'
```

---

## 5. The data: loading, checking and cleaning

### 5.1 What one row is

One row is one measurement: *compound × membrane × conditions × paper → removal %*. There are 47 columns in four groups:
- **Compound:** name, CAS, SMILES, MW, size, Stokes radius, charge, logKow, logD at pH 5.5 and 7.4, pKa1, pKa2, water solubility, Abraham E/S/A/B/V, min/max projection.
- **Membrane:** name, NF/RO, MWCO, pore radius, contact angle, zeta, charge densities, roughness, surface energy.
- **Conditions:** pressure (kPa), time (min), initial concentration (mg/L), pH.
- **Output:** removal %, plus the reference.

Important facts:
- Several "measured-looking" columns are actually **derived**. Pore radius is a formula of MWCO; Stokes radius is a formula of MW; charge densities are computed from zeta.
- Temperature, ionic strength, flux and crossflow velocity are **absent** entirely.
- Details are in the gap audit, Part C.

### 5.2 How the gated models read a row

From [scripts/train_independent_gated_hybrid.py:97-123](../scripts/train_independent_gated_hybrid.py) (abridged):

```python
def _conditions(row, external=False):
    mw = _num(row.get(COL["mw"]), 200.0) if not external else 200.0
    concentration = _num(row.get(COL["concentration"]), 10.0) if not external else 10.0
    return {
        "supplied_mw": None if external else _num(row.get(COL["mw"])),
        "C_feed": max(concentration / max(mw, 1e-9), 1e-4),      # mg/L ÷ g/mol = mol/m³
        "pore_radius_nm": _num(row.get(COL["pore"] ...)),
        "pressure_bar": _num(row.get(COL["pressure"]), 1000.0) / 100.0,   # kPa → bar
        "membrane_zeta_mv": None if external else _num(row.get(COL["zeta"])),
        "contact_angle_deg": _num(row.get(COL["angle"] ...)),
        "solute_charge": _num(row.get(COL["charge"] ...), 0.0),
        "pka": _num(row.get(COL["pka"] ...)),
        "pH": _num(row.get(COL["ph"] ...), 7.0),
        "membrane_type": ..., "membrane_name": ...,
        "solute_charge_is_effective": not external,
        "measurement_time_min": None if external else _num(row.get(COL["time"])),
        "log_d_55": ..., "log_d_74": ...,
        "min_projection_nm": ... * 0.1,                           # Å → nm
    }
```

What to notice:
- **Unit conversions:** kPa → bar (÷100), Å → nm (×0.1), mg/L ÷ MW → mol/m³.
- `solute_charge_is_effective=True` for the workbook, because its charge column is already the pH-speciated charge. Applying Henderson–Hasselbalch again would double-count.
- **Not passed:** ionic strength (so the engine warns and assumes 10 mM on every row), Abraham descriptors, δm, Stokes radius, diffusion coefficient, pKa2, MWCO. The final model uses about 15 of the 47 columns.

### 5.3 The identity guard

A row whose SMILES does not match its stated molecular weight describes the wrong molecule. From [train_independent_gated_hybrid.py:68-76](../scripts/train_independent_gated_hybrid.py):

```python
def _identity_valid(row):
    molecule = Chem.MolFromSmiles(str(row[COL["smiles"]]))
    supplied = _num(row[COL["mw"]])
    if molecule is None or supplied is None:
        return False
    calculated = Descriptors.MolWt(molecule)
    difference = abs(supplied - calculated)
    relative = difference / max((supplied + calculated) / 2.0, 1e-9)
    return not ((difference > 5.0 and relative > 0.05))
```

- A row fails if the weights differ by more than 5 g/mol **and** by more than 5 %.
- 59 rows are quarantined, leaving **1,442 eligible rows**.
- **Blind spot:** a structure missing one fluorine (PFOS, 14 rows) passes because the MW gap stays within tolerance. An InChIKey/CAS check would catch it.

### 5.4 The contradiction scrubber: before and after

**Old rule** (still inside the legacy hybrid training, [train_hybrid_residual.py](../scripts/train_hybrid_residual.py) `_main_rows`):

```python
frame["_pore_rounded"] = pd.to_numeric(frame[COL["pore"]], errors='coerce').round(2)
grouped = frame.groupby([COL["smiles"], "_pore_rounded"])[COL["target"]].agg(["max", "min", "count"]).reset_index()
anomalies = grouped[(grouped["count"] > 1) & ((grouped["max"] - grouped["min"]) > 30.0)]
```

Same SMILES + same rounded pore + spread above 30 pp → delete. It removed **383 rows (25.5 %)**.

**New, condition-aware rule** ([deep_data_quality_audit.py](../scripts/deep_data_quality_audit.py), also `_condition_conflicts` in the gated training script):

```python
grouping = {
    "membrane": ..., "membrane_type": ..., "pore": ....round(2),
    "pressure": ....round(0), "pH": ....round(1),
    "concentration": ....round(3), "time": ....round(0), "reference": ...,
}
condition_keys = [SMILES] + [f"key_{name}" for name in grouping]
aware = model_frame.groupby(condition_keys, dropna=False)[TARGET].agg(["min", "max", "count"])
aware_bad = aware[(aware["count"] > 1) & (aware["spread"] > 30)]
```

Only **1 group (2 rows)** is truly contradictory, and even that is a mislabelled molecule. The old rule had a 99.48 % false-positive rate.

**Lesson.** Two results only contradict each other if *every relevant condition matches*.

---

## 6. Missing-parameter resolution (provenance)

File: [src/parameter_resolution.py](../src/parameter_resolution.py). Every input becomes a `ResolvedParameter` that carries where it came from:

```python
@dataclass(frozen=True)
class ResolvedParameter:
    value: float | None
    low: float | None
    high: float | None
    source: str          # "explicit", "reference_database", "ml_estimate", "theory_prior", ...
    confidence: float    # 0..1
    inferred: bool
    units: str = ""
```

**Registry of safety bounds** (lines 45-63). Each parameter has a default, bounds and a sampling distribution. For example, `"ionic_strength_mM": ParameterSpec(10.0, 1e-4, 5000.0, "mM", "log")`.

**Resolution order** in `resolve()`:
1. **Explicit.** The value was supplied. It must be inside the bounds, otherwise the resolver raises an error. Confidence 1.0.
2. **Deterministic derivation.** For example, membrane thickness comes from simulator geometry (confidence 0.65).
3. **Reference database.** Hierarchical priors in `models/parameter_priors.json`: compound|membrane → membrane → compound → membrane type → global.
4. **ML estimator**, if one is supplied.
5. **Fallback**, depending on policy: `strict` raises; `legacy` uses the default with confidence 0.25; `infer` uses the default with a broad [0.5×, 2×] interval and confidence 0.20.

**Uncertainty propagation.** `sample()` draws triangular samples (in log space for log-distributed parameters) so the engine can produce a distribution of predictions (`simulate_mode_RO_distribution`).

> ⚠ **Audit finding DG-3.** Step 2 contains this derivation (lines 199-206):
> ```python
> if name == "ionic_strength_mM":
>     c_feed = self._finite(context.get("C_feed"))
>     if c_feed is not None:
>         derived = ResolvedParameter(self._clip(c_feed, spec), ..., "derived_from_feed_concentration", 0.55, True, spec.units)
> ```
> It sets the *background* ionic strength equal to the *trace pollutant* concentration: about 0.002 mM instead of a realistic 1–20 mM. That is roughly 1,000× too little salt, so charge screening is badly underestimated whenever this path is used.

---

## 7. The legacy physics engine: `OmniMembraneSimulator`

File: [src/simulate_removal.py](../src/simulate_removal.py) (1,898 lines). The main method is `simulate_mode_RO` (lines 841-1308). The MD, PRO and ED modes are demonstrations and never produce a rejection prediction.

### 7.1 Construction and the three kinds of numbers

The constructor (lines 185-300) separates:
1. **Fundamental constants:** R, F, k_B, N_A, e, ε₀.
2. **Operating conditions:** geometry, pressure, temperature, pore radius, membrane resistance. These are validated against `OPERATING_BOUNDS`.
3. **Empirical conditions:** Sherwood coefficients, Picard settings and similar (`EMPIRICAL_DEFAULTS`/`EMPIRICAL_BOUNDS`).
4. **Learnable parameters** `self.p`: 24 fitted values such as `pore_scale`, `steric_exp`, `donnan_scale` and `reject_gain`.

```python
self.p = dict(self.DEFAULT_PARAMS)
if learnable_params is None:
    learnable_params = self._load_calibration()      # auto-load if present
if learnable_params:
    self.p.update(learnable_params)
```

> ⚠ `_load_calibration()` looks for `src/calibrated_params.json`, but the file is in `models/`. It silently falls back to defaults (audit SW-1). This is why the saved legacy hybrid embeds *uncalibrated* physics.

### 7.2 Molecular descriptors (`estimate_molecule`, lines 415-456)

```python
mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
mw = Descriptors.MolWt(mol); logp = Crippen.MolLogP(mol)
hbd = Descriptors.NumHDonors(mol); hba = Descriptors.NumHAcceptors(mol)
tpsa = Descriptors.TPSA(mol)
AllChem.EmbedMolecule(mol, randomSeed=42)                 # 3-D conformer
molar_volume_cm3 = AllChem.ComputeMolVolume(mol)
asphericity = rdMolDescriptors.CalcAsphericity(mol)
r_s_m = (((3 * molar_volume_cm3) / (4 * math.pi * 6.022e23))**(1/3)) / 100   # sphere of equal volume
z = len(mol.GetSubstructMatches(Chem.MolFromSmarts('[N;!H0]'))) - \
    len(mol.GetSubstructMatches(Chem.MolFromSmarts('C(=O)[O-,OH]')))        # crude charge guess
```

**Radius from volume.** $V = \frac43\pi r^3 N_A$, so $r = (3V/4\pi N_A)^{1/3}$. Dividing by 100 converts cm to m.

> ⚠ The SMARTS charge guess counts every N–H as +1 and misses sulfonates (PFOS). It is only used when the row has no charge value (audit ED-11).

### 7.3 Shape and orientation (lines 458-632)

The molecule is modelled as a **prolate ellipsoid** with the same volume as the sphere ($a b^2 = r_s^3$) and aspect ratio $p$ that grows with asphericity. `orientational_partition` averages the steric partition over tilt angle θ:

```python
for i in range(n_quad):                                  # 32-point quadrature over 0..π/2
    theta = (i + 0.5) * (math.pi / 2.0) / n_quad
    s, c = math.sin(theta), math.cos(theta)
    r_eff = math.sqrt((b * c)**2 + (a * s)**2)           # blocking radius at tilt θ
    lam = r_eff / r_p_eff
    phi_st = (1.0 - lam)**steric_exp if lam < 1.0 else 0.0
    w = math.exp(-alpha * s * s) * s                     # Boltzmann weight × solid angle
    num_phi += phi_st * w; denom += w
phi_orient = num_phi / denom
```

- The idea: an elongated molecule entering end-first presents only its thin cross-section.
- `alpha` is meant to model flow alignment (Jeffery orbits), from the rotational Péclet number.
- ⚠ **Audit ED-7:** $D_{rot}\approx 7\times10^9\ \text{s}^{-1}$ while the shear rate is about 1,600 s⁻¹, so $Pe_{rot}\approx 2\times10^{-7}$, alpha ≈ 0, and the average is simply isotropic. The alignment physics has no effect.

### 7.4 Charge, dielectric and dehydration helpers

**Donnan** (lines 661-687):

```python
if ionic_strength_mM is not None and ionic_strength_mM > 0:
    C_background = ionic_strength_mM                    # mM == mol/m³
else:
    C_background = self.p.get("default_ionic_strength_mM", 10.0)
rho = self.p["donnan_scale"] * abs(X_d) / (2.0 * max(C_background, 1e-6))
co_ion = (z * X_d) > 0                                  # same sign → excluded
if co_ion:
    return (math.sqrt(rho**2 + 1.0) - rho) ** abs(z)
return 1.0                                              # counter-ions not enriched
```

**Born dielectric** (lines 635-659). An effective valence $z_{eff}=\sqrt{z^2+z_{dip}^2}$ gives neutral-but-polar molecules a small penalty, with $z_{dip}$ derived from TPSA/MW:

```python
z_dipole = self.p["dipole_amp"] * math.tanh(self.p["dipole_slope"] * polar_density)
z_eff = math.sqrt(z**2 + z_dipole**2)
dW = (z_eff**2 * self.e_charge**2) / (8.0 * math.pi * self.epsilon_0 * r_s) * (1.0 / e_pore - 1.0 / e_bulk)
phi_diel = math.exp(-min(dW / (self.k_B * self.T), 50.0))
```

Here `e_pore` comes from `confined_viscosity_dielectric`: the pore permittivity decays from 80 toward the polymer's ~4 as the pore shrinks.

**Dehydration** (lines 529-552):

```python
if r_hyd <= r_p: return 1.0          # fits with its water shell
if r_s > r_p:   return 1.0           # blocked by core; sterics handle it
strip_fraction = (r_hyd - r_p) / max(r_hyd - r_s, 1e-12)
dW_hbond_kT = self.p.get("dehyd_scale", 1.0) * (hbd + hba) * strip_fraction
phi_dehyd = math.exp(-min(dW_hbond_kT, 50.0))
```

### 7.5 The main RO calculation, step by step (`simulate_mode_RO`)

**Step A: resolve inputs and set flags** (lines 887-1008). Missing values are resolved (Part 6), then the diagnostic flags are computed:

```python
I_mol_m3 = max(C_feed, 1e-6)                          # ⚠ uses the trace solute as ionic strength
debye_length_m = math.sqrt((self.epsilon*eps_0*self.k_B*self.T) / (2.0*N_A*(e_charge**2)*I_mol_m3))
flag_donnan_active = 1.0 if (debye_length_m > 0.1 * r_p) else 0.0
...
flag_compaction_active = min(max(P_0 / E_membrane_Pa, 0.0), 0.2)   # Hooke strain, E=20 MPa
r_p = r_p * (1.0 - flag_compaction_active)
...
flag_steric_breakdown = 1.0 if (mw < 250.0 and effective_logp > 1.0) else 0.0
```

Two things to notice:
- `flag_steric_breakdown` is the famous **flag-that-is-not-a-gate**. It is computed, exported as an ML feature, and changes no physics.
- The Debye flag uses trace `C_feed`, so it is always 1 (audit ED-6).

**Step B: plasticisation, hydration and diffusivity** (lines 1029-1071):

```python
if abs(z) < 0.1 and mw < 250.0 and effective_logp > 1.0:          # small, oily, neutral
    plastic_strain = min(0.35 * (effective_logp - 1.0) * math.exp(-mw / 100.0), 0.80)
    r_p = r_p * (1.0 + plastic_strain)                             # swell the pore
r_hyd = r_s * (1.0 + self.p["hydration_k"] * (hbd + hba) + self.p["ion_hydration"] * abs(z))
D_i = (self.k_B * self.T) / (6 * math.pi * self.mu * r_hyd)        # Stokes–Einstein, bulk
D_i_pore = (self.k_B * self.T) / (6 * math.pi * mu_pore * r_hyd)   # confined viscosity
```

**Step C: march along the module** (lines 1102-1212). The module is split into 10 slices. At each slice:

```python
Re, Sc, Sh, f, k_mt, shear_rate = self.mass_transfer_correlations(u_z, D_i)
phi_orient, lam_eff, Pe_rot = self.orientational_partition(a_ax, b_ax, r_p, shear_rate, P_creep)
K_d, K_c = self.hindrance_factors(lam_eff)
phi_donnan = self.donnan_exclusion(z, C_z, X_d, ionic_strength_mM) if flag_donnan_active else 1.0
Phi_total = phi_orient * phi_diel * phi_donnan * phi_dehyd          # ← MULTIPLIED
sigma = 1.0 - K_c * Phi_total if lam_eff < 1.0 else 1.0
```

> **The saturation catastrophe lives here.** `Phi_total` is a product. If `phi_orient` ≈ 0.0006, then `Phi_total` ≈ 0, σ ≈ 1 and R ≈ 100 %, whatever Donnan, dielectric or dehydration say. That is why weakening Donnan by 90 % changed failed-row error by only 0.003 pp.

**Step D: water-flux fixed point (Picard iteration).** Flux depends on osmotic pressure at the wall, which depends on CP, which depends on flux. The loop iterates with under-relaxation:

```python
J_w = P_z / (self.mu * R_m_swollen)
for _ in range(self.empirical["picard_iterations"]):
    exp_factor = math.exp(min(cp_multiplier * J_w / k_mt, cap))          # CP modulus e^{J/k}
    CP = exp_factor                                                     # (Freundlich hack if C<0.001)
    pi_m = phi_osm * (C_z * CP) * self.R * self.T
    pi_b = self.osmotic_coefficient(C_z) * C_z * self.R * self.T
    NDP = P_z - sigma * (pi_m - pi_b)                                   # ⚠ π_m − π_b, not π_m − π_p
    J_w_new = max(0.0, NDP / (self.mu * R_m_swollen))
    J_w = relaxation * J_w_new + (1.0 - relaxation) * J_w
```

Under-relaxation (`J = 0.1·J_new + 0.9·J_old`) prevents oscillation. Because only the trace solute contributes to π, NDP ≈ P in practice (audit ED-3).

**Step E: solute permeability and SKK rejection:**

```python
P_s_pore = (Phi_total * K_d * D_i_pore) / (delta_m_local * self.p["tortuosity"])   # hindered pore diffusion
K_m = self.p["km_base"] * math.exp(self.p["km_logp"] * max(0, effective_logp))
D_m = D_i * self.p["dm_factor"] * entanglement_factor * h_bond_friction
P_SD = (D_m * K_m) / delta_m_local                                                  # solution-diffusion
P_s_dynamic = P_s_pore + P_SD
if P_s_dynamic <= 1e-15 or sigma >= 0.9999:
    R_pore = 1.0                                   # ⚠ Defect 1: erases the parallel P_SD path
else:
    exponent = -J_w * sigma / P_s_dynamic          # ⚠ ED-1: should be -(1 - sigma) * J_w / P_s
    F = math.exp(exponent)
    R_pore = sigma * (1.0 - F) / (1.0 - sigma * F)
R_obs = R_pore                                     # ⚠ ED-2: no R_obs CP correction
```

Then the **hydrophobic bypass** (lines 1192-1202) relaxes rejection for oily molecules:

```python
P_hydro = hydro_gain * D_i * K_hydro * G_size * G_flex * G_wet / delta_m_local
passage_hydro = P_hydro / (J_w + P_hydro)
R_obs = R_obs * (1.0 - passage_hydro)
```

In the original code `hydro_gain = 0`, so this path never acted (Defect 2).

**Step F: mass balance.** The permeate is accumulated slice by slice; the feed concentration rises as water leaves; pressure drops through Darcy–Weisbach friction.

**Step G: post-processing chain** (lines 1214-1277). Applied in order, each as a single pass:
1. `passage ** reject_gain`: a lumped fudge that lifts small passages.
2. The XDLVO fouling factor and the time-fouling factor. Both are ≈ inert (audit ED-8).
3. The defect path: `passage = (1-d)·passage + d`.
4. Sorption breakthrough: `R = 1 − (1 − R_ss)(1 − e^{−t/τ})` with τ = 60·e^{0.5(logP−1)} min.
5. The precipitation override, if the feed exceeds solubility.
6. The LSER affinity blend (`combine_removal_mechanisms`).
7. A linear temperature term, `b = 0.002 per °C`. It never fires, because T is always 298.15 K.

### 7.6 The four verified defects (Master report §13.5)

| # | Defect | Proof |
|---|---|---|
| 1 | `sigma ≥ 0.9999 → R = 1` ignores the parallel solution–diffusion path | Multiplying polymer permeability by 10 → **zero** change in aggregate error |
| 2 | Hydrophobic bypass defined, but `hydro_gain = 0` | Counterfactual gain 0.001 improves failure-cohort MAE by 23.5 pp |
| 3 | LSER size ratio mixes metres and nanometres | Dimensional analysis; the ratio is off by ~10⁹ |
| 4 | Defect bounds too small to explain very low rejection | The maximum defect cannot reach observed passage |

**Shapley attribution.** To assign blame fairly in a multiplicative model, the audit evaluated all $2^4 = 16$ on/off combinations of the four barriers on each failed row and averaged marginal contributions. One-at-a-time switching is misleading when factors multiply.

---

## 8. The legacy residual hybrid: `HybridRejectionPredictor`

File: [src/hybrid_rejection.py](../src/hybrid_rejection.py). It is trained by `scripts/train_hybrid_residual.py` and deployed by the server.

**Features** (`build_hybrid_features`, around 60 features):
- the physics prediction itself
- descriptors (MW, radius, logP, TPSA, H-bond counts, shape)
- conditions
- engineered ratios (radius/pore, charge × zeta, logP × wetting)
- missing-value indicators
- Abraham LSER values
- the engine's internal Φ values and its diagnostic flags

The model learns `actual − physics`.

**Situation gate** (lines 349-387):

```python
coverage = float(np.mean(finite[reliable]))                   # how many reliable features are present
below = np.maximum(self.lower - features, 0.0) / safe_span
above = np.maximum(features - self.upper, 0.0) / safe_span
ood_distance = float(np.mean(exceedance[finite]))
domain_gate = math.exp(-2.0 * ood_distance) * math.sqrt(coverage)
band_index = ...searchsorted(self.band_edges, physics_prediction)   # which physics band
gate = clip(self.band_gates[band_index] * domain_gate, 0, 1)
```

The final prediction is `clip(physics + gate × clip(residual, ±cap), 0, 100)`.

**Why it was abandoned.** The embedded physics outputs ≈ 100 % for almost every row, because it ran with uncalibrated defaults. The ML therefore supplied corrections as large as −54 pp. The model was an ML predictor with a constant offset, not a hybrid.

**Contamination.** Its training split came from the old scrubber (1,118 rows) with the same seeds. As a result it trained on 251 of the 369 rows later used as V3's test set (Part 13.5).

---

## 9. Bounded inverse calibration

File: [src/inverse_calibration.py](../src/inverse_calibration.py). This is the **only** component allowed to see the target. It is used for diagnosis, never at inference.

**Question it answers.** Could *any* physically allowed parameter values reproduce these measurements? If not, the equations themselves are wrong.

**Objective** (lines ~99-109). It combines three terms:
- a robust error (linear up to 25 pp, then gentler)
- a prior pulling toward default values
- a penalty for sitting on a bound

```python
absolute = np.abs(prediction - actual)
robust = np.mean(np.where(absolute <= 25, absolute, 25 + 0.25 * (absolute - 25)) / noise)
prior = 0.25 * np.mean(((vector - self.priors) / self.spans) ** 2)
boundary = 0.02 * np.mean(np.exp(-np.maximum(edge_distance, 0.0) / 0.03))
return float(robust + prior + boundary)
```

**Search.**
1. Score 256 Sobol quasi-random candidates.
2. Refine the best 8 with bounded L-BFGS-B.
3. If the starts disagree strongly, fall back to differential evolution.

**Outputs.**
- **Identifiability** per parameter: *identifiable* if near-optimal solutions span ≤ 20 % of the range, *weakly* ≤ 60 %, otherwise *non-identifiable*.
- **Classification:**
  - MAE ≤ 5: `equation_supported`
  - MAE ≤ 10: `boundary_limited` (a parameter sits on a bound) or `directionally_supported`
  - otherwise: `equation_structure_failure`

---

## 10. The gated simulator: `GatedTransportSimulator`, line by line

File: [src/gated_hybrid_simulator.py](../src/gated_hybrid_simulator.py). It was rebuilt from scratch and never imports the legacy engine. Design rules:
1. Every mechanism returns its gate, raw passage and applied passage.
2. Parallel passages **add**.
3. Nothing silently overwrites anything else.

### 10.1 The gate primitive

```python
def _gate(applicability, input_confidence, domain_confidence, reason):
    applicability = _clip01(applicability)
    input_confidence = _clip01(input_confidence)
    domain_confidence = _clip01(domain_confidence)
    weight = applicability * input_confidence * domain_confidence
    return GateResult(weight > 1e-8, applicability, input_confidence, domain_confidence, weight, reason)
```

The three questions behind a gate:
- *Does this mechanism apply?* (applicability)
- *Do I trust the inputs?* (input confidence)
- *Is this within the domain?* (domain confidence)

**Example: the steric gate** for an NF row without a projection value.
- `steric_app = 0.7 + 0.3·0.92 = 0.976`
- `geometry_confidence = 0.58`
- domain = 1 (λ < 2.5)
- **weight = 0.566**

### 10.2 Parameters and their bounds

There are 23 named parameters. The defaults are at lines 62-86 and the bounds at 89-113; for example, `"pore_scale": 1.20` with bounds `(0.75, 2.50)`. Any override outside its bounds raises `ValueError`. This is how the coupled model is kept physically bounded.

### 10.3 Descriptors (lines 171-196)

RDKit computes MW, logP, TPSA, HBD, HBA, rings, aromatic rings and rotatable bonds. The radius comes from a density of 1.20 g/cm³:

```python
molar_volume_cm3 = max(result["mw"] / 1.20, 5.0)
result["radius_nm"] = (((3.0 * molar_volume_cm3) / (4.0 * math.pi * 6.02214076e23)) ** (1.0 / 3.0)) * 1e7
```

Example: MW 300 → V = 250 cm³/mol → r ≈ 0.46 nm.

### 10.4 `simulate()` walkthrough

**(a) Overrides and identity** (lines 218-240). Parameter overrides from the coupled model are validated against bounds. If the supplied MW disagrees with the SMILES (by more than 20 g/mol and more than 10 %), the guard `IDENTITY_SMILES_MW_MISMATCH` fires.

**(b) Inputs with confidence** (lines 242-292). Each missing input gets a default **and** a lowered confidence **and** a warning:

```python
if ionic_strength is None:
    ionic_strength = 10.0
    warnings.append("IONIC_STRENGTH_INFERRED_LOW_CONFIDENCE"); ionic_confidence = 0.30
if contact_angle is None:
    contact_angle = 55.0; contact_confidence = 0.25
    warnings.append("CONTACT_ANGLE_INFERRED_LOW_CONFIDENCE")
membrane_hydrophobicity = _sigmoid((contact_angle - 55.0) / 10.0)
# logD: measured → interpolated between pH 5.5 and 7.4 (conf 0.85) → fall back to logP (conf 0.45)
```

**(c) Pore geometry lineage** (lines 294-310): raw → scaled → compacted → swollen.

```python
pore_scaled = pore_nm * p["pore_scale"]
compaction = min(max(pressure_bar * 1e5 / 20e6, 0.0), 0.20)       # Hooke, E = 20 MPa
pore_compacted = pore_scaled * (1.0 - compaction)
plastic_gate = _gate(_sigmoid((logd - 1.2) / 0.35) * neutral_fraction, ...)   # oily & neutral swell the polymer
swelling = plastic_gate.weight * polymer_affinity * min(0.35 * max(logd - 1.0, 0.0) * math.exp(-mw/180), 0.45)
pore_effective = max(pore_compacted * (1.0 + swelling), 0.03)
```

**(d) Steric exclusion with a smooth entry** (lines 312-330):

```python
size_ratio = cross_section / pore_effective
smooth_entry = _sigmoid((1.0 - size_ratio) / p["steric_softness"])   # soft step at λ = 1
phi_steric = smooth_entry ** p["steric_exponent"]
pore_passage_steric = phi_steric + (1.0 - steric_gate.weight) * (1.0 - phi_steric)
```

- The sigmoid avoids the hard cliff at λ = 1, which is where the legacy engine saturated.
- The last line is the **gated form**: $1 - w(1-\phi)$. At w = 1 you get φ; at w = 0 you get 1 (no exclusion).

> ⚠ **Audit GP-1.** When confidence is low, the mechanism fades toward *no exclusion*. Missing data therefore biases predictions toward lower rejection, instead of widening an uncertainty interval.

**(e) Donnan** (lines 332-350):

```python
donnan_app = _sigmoid((abs(charge) - 0.05) / 0.08)                  # only charged solutes
debye_nm = 9.62 / math.sqrt(max(ionic_strength, 1e-6))              # I in mM → nm
overlap = _sigmoid((debye_nm / pore_effective - 0.10) / 0.12)        # double layer vs pore size
rho = p["donnan_scale"] * 0.37 * abs(zeta) / (2.0 * ionic_strength)  # ζ → charge density heuristic
phi_donnan = (math.sqrt(rho*rho + 1.0) - rho) ** abs(charge) if same_sign else 1.0
donnan_passage = 1.0 - donnan_gate.weight * (1.0 - phi_donnan)
```

Worked example: ζ = −30 mV, I = 10 mM, donnan_scale 0.75, z = −1.
- ρ = 0.75·0.37·30/20 = 0.416
- Φ = √(1.173) − 0.416 = **0.667**, so about a third of the anion is excluded at the pore entrance.

**(f) Dielectric and dehydration** (lines 352-369). Both are heuristic exponentials: `exp(−s·(z²+0.35·TPSA/MW)/r)`, and a hydration index `HBD+HBA+2|z|` times the degree of confinement.

**(g) Pore passage** (lines 371-387):

```python
selective_partition = pore_passage_steric * donnan_passage * dielectric_passage * dehydration_passage
pressure_drive = pressure_bar / (pressure_bar + 3.0)                # ⚠ stand-in for water flux
cp_penalty = 1.0 - p["cp_scale"] * _sigmoid((C_feed - 1.0) / 1.0)   # ⚠ not film theory
pore_raw_base = clip01(selective_partition * p["pore_diffusion_scale"] / max(pressure_drive, 0.05)
                       * cp_penalty * wetting_factor)
```

The barriers are still multiplied *within* the pore path. That is physically right: a molecule entering a pore faces all of them.

**(h) The other independent paths** (lines 388-421):

```python
sd_raw = clip01(p["sd_scale"] * exp(p["sd_logd_slope"] * clip(logd,-3,5))
                * exp(-(radius/p["sd_size_nm"])**2) / pressure_drive)       # dissolving through polymer
hydro_raw = clip01(p["hydro_scale"] * exp(p["hydro_logd_slope"] * clip(logd,-2,5))
                   * exp(-(radius/p["hydro_size_nm"])**2)
                   * exp(-p["hydro_aromatic_penalty"] * aromatic_rings)
                   / pressure_drive * contact_partition)                     # oily shortcut
defect_raw = p["defect_ro"] if regime == "RO" else p["defect_nf"]           # leaks
```

**(i) The high-rejection consensus gate and the clash gate** (lines 423-472). The four exclusion strengths are combined with importance weights [0.38, 0.27, 0.14, 0.21].
- **Consensus:** pore passage is further attenuated (`high_rejection_attenuation`) only if at least two mechanisms agree, they are consistent, **and** there is no clash.
- **Clash:** when exclusion is strong but the alternative paths (SD + hydrophobic + defect) are also large, the physics is self-contradictory. The clash gate lowers trust and marks the row `mechanism_conflict`.

**(j) Adding the paths:**

```python
# Independent solute passages are additive flux contributions and are
# bounded only after summation. No path's gate can erase another path.
total_passage = _clip01(pore_applied + sd_applied + hydro_applied + defect_applied)
```

**This line is the architectural fix for the saturation catastrophe.**

**(k) Sorption and the membrane registry** (lines 520-573).
- **Sorption:** early adsorption reduces passage when a measurement time is known.
- **Membrane registry:** an offset learned on training rows only, shrunk by support ($n/(n+18)$ with at least 4 rows), applied on the **logit** scale:

```python
passage_logit = math.log(bounded_passage / (1.0 - bounded_passage))
total_passage = _sigmoid(passage_logit + membrane_gate.weight * membrane_offset)
```

The logit scale keeps passage inside (0, 1) and makes the offset act multiplicatively on the odds.

**(l) Output and status** (lines 575-590). The output is `physics = 100·(1 − total_passage)`. The status is one of `invalid_input`, `structure_limited` (saturated), `mechanism_conflict` or `ok`.

### 10.5 The 38-feature vector

`hybrid_feature_vector` (lines 641-663) packs the resolved state and each mechanism's gate weight or applied passage. Both V1/V2 (residual) and V3 (modifiers) use it, so the ML sees **why** the physics said what it said, not just the answer.

---

## 11. Gated hybrids V1/V2 and the coupled V3

### 11.1 Input-completeness gate

```python
def input_completeness_gate(result):
    warning_cost = {"IONIC_STRENGTH_INFERRED_LOW_CONFIDENCE": 0.50, "LOGD_MISSING_USING_LOGP": 1.00,
                    "CROSS_SECTION_ESTIMATED": 1.00, "MEMBRANE_CHARGE_INFERRED_LOW_CONFIDENCE": 0.75,
                    "MISSING_MEASUREMENT_TIME": 0.50, "CONTACT_ANGLE_INFERRED_LOW_CONFIDENCE": 0.75,
                    "MEMBRANE_REGISTRY_UNAVAILABLE": 0.75}
    cost = sum(warning_cost.get(warning, 0.0) for warning in result.warnings)
    return float(math.exp(-0.30 * cost))
```

Example: missing ionic strength and contact angle gives cost 1.25, so the gate is e^{−0.375} = **0.69**. On the 16 external rows many inputs are missing, so this gate is small. That is why the external coupling gate averages only 0.285.

### 11.2 V1/V2: `IndependentGatedHybrid.predict`

```python
ood = mean(exceedance)                  ; domain_gate = exp(-2 * ood)
confidence_gate = floor + (1 - floor) * mean(input confidences of active transport paths)
structure_gate = 0.75 if structure_limited else 0.60 if mechanism_conflict else 1.0
residual_gate = clip(domain_gate * confidence_gate * structure_gate * completeness_gate, 0, 1)
raw = clip(model.predict(vector), -cap, cap)
if raw < 0:                              # protect strong physics high rejection from ML reversal
    residual_gate *= 1 - upper_tail_protection * upper_tail_physics_support(result)
prediction = clip(physics + residual_gate * raw, 0, 100)
```

It is still an **additive residual**. V2 improved the physics (the high-rejection band got 5.6 pp better) but kept the unexplainable correction.

### 11.3 V3: `CoupledPhysicsHybrid.predict_from_modifiers` (lines 823-897)

```python
coupling_gate = clip(domain_gate * completeness_gate * clash_gate * structure_gate, 0, 1)
raw_log_deltas = clip(raw_log_deltas, -limits, +limits)             # per-parameter bound on the change
applied_log_deltas = strength * coupling_gate * raw_log_deltas
for name in COUPLED_PARAMETERS:                                      # 13 parameters
    if name == "defect_nf" and regime == "RO": applied = 0           # only the relevant leak knob
    value = base_value[name] * exp(applied_log_delta)               # multiplicative (log-scale) change
    overrides[name] = clip(value, PARAMETER_BOUNDS[name])            # stays physically bounded
final = self.simulator.simulate(smiles, **{**inputs, "equation_parameter_overrides": overrides})
return final.physics_prediction                                     # ← the answer IS physics
```

**Why log-scale?** A log-change of +0.3 means ×1.35 whatever the parameter's magnitude, and it can never make a positive parameter negative.

**The 13 knobs:** pore_scale, pore_diffusion_scale, donnan_scale, dielectric_scale, dehydration_scale, sd_scale, hydro_scale, defect_nf, defect_ro, cp_scale, contact_wetting_scale, contact_partition_scale, high_rejection_scale.

### 11.4 How V3's training targets are made

You never observe the "right" knob settings, only the rejection. So `derive_modifier_targets` ([train_coupled_gated_hybrid.py:47-87](../scripts/train_coupled_gated_hybrid.py)) computes, for each training row:

1. **Local sensitivity.** Nudge each knob by ±8 % in log space and measure the change in predicted rejection:
   $s_j = \dfrac{R(\theta_j e^{+0.08}) - R(\theta_j e^{-0.08})}{\ln(\text{upper}/\text{lower})}$ (pp per unit log-change).
2. **Error:** $e = y_{true} - R_{base}$.
3. **One regularised least-squares step** (Tikhonov / ridge):
   $$\Delta = \frac{e\; A^2 s}{s^\top A^2 s + 36}$$
   Here $A$ is a per-knob "allowance" (how freely each knob may move), and 36 = (6 pp)² acts as a prior. It says: do not chase errors smaller than about 6 pp.

```python
error = row["actual"] - base_result.physics_prediction
weighted_sensitivity = (PARAMETER_ALLOWANCE ** 2) * sensitivities
denominator = float(np.dot(sensitivities, weighted_sensitivity) + 36.0)
delta = error * weighted_sensitivity / denominator
targets[row_index] = np.clip(delta, -1.0, 1.0)
```

Then an Extra-Trees model learns *features → Δ vector*.

> ⚠ **Limitation (audit H.4).** This is a single linearised step. Where the steric sigmoid is saturated, the sensitivities are ≈ 0, so Δ ≈ 0 and the model cannot learn to fix saturated rows. The proposed fix is iterated Levenberg–Marquardt, or making the simulator differentiable (JAX/PyTorch).

**What the targets asked for** (mean |Δ|): pore_diffusion_scale 0.341, pore_scale 0.195, then everything else at 0.024 or below. The pore description is where the physics is weakest. These are training *targets*, not measured test-time modifiers.

---

## 12. Training, selection, evaluation and results

### 12.1 V2 physics calibration with Optuna

From [train_independent_gated_hybrid.py:322-340](../scripts/train_independent_gated_hybrid.py):

```python
def objective(trial):
    for name in CALIBRATED:                                  # 20 parameters
        low, high = PARAMETER_BOUNDS[name]
        log = low > 0 and high / low >= 100                  # wide ranges searched in log space
        parameters[name] = trial.suggest_float(name, low, high, log=log)
    calibration_simulator.parameters.update(parameters)
    _, prediction, _ = evaluate_physics(calibration_simulator, train_rows)   # TRAIN rows only
    losses = [mean abs error within each band 0-20,...,80-100]
    return 0.65 * mean(losses) + 0.35 * overall MAE           # band-balanced objective
study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=20260825))
study.optimize(objective, n_trials=120)
```

The objective is weighted 65 % toward the *average of band MAEs*, so the dominant 80–100 band cannot swamp the rare low-rejection rows.

### 12.2 Membrane registry (train-only)

```python
offset = clip(logit(observed_passage) - logit(physics_passage), -2.5, 2.5)
registry[membrane] = {"passage_logit_offset": median(offsets),
                      "confidence": support / (support + 18.0)}   # shrinkage: 18 pseudo-rows
```

A membrane needs at least 4 rows. With 4 rows the confidence is 0.18; with 36 rows it is 0.67.

### 12.3 V3 selection grid

The search covers:
- **2 algorithms:** Extra Trees and Random Forest
- **2 weightings:** uniform, and band-balanced (inverse band frequency, clipped to [0.25, 4])
- **4 coupling strengths** × **4 log-limits**

That is 64 candidates, each scored by **validation** MAE. The winner was Extra Trees, band-balanced, strength 1.0, limit 1.0, with validation MAE 15.34. The model is then refit on train + validation and evaluated once on test.

### 12.4 The promotion rule as coded

```python
"promote": (metrics(test_actual, coupled_test)["mae"] <= metrics(test_actual, existing_test)["mae"]
            and metrics(external_actual, coupled_external)["mae"] <= metrics(external_actual, existing_external)["mae"])
```

It checks aggregate MAE only, and uses the 16-row external set as a hard criterion. Both are problems (Part 13).

### 12.5 Results you should know by heart

**369-row molecule-disjoint test:**

| Model | MAE | Bias | R² | Within ±20 |
|---|---:|---:|---:|---:|
| Gated physics V2 | 13.20 | +2.86 | 0.355 | 78.05 % |
| Gated residual V2 | 12.68 | −5.19 | 0.499 | 76.42 % |
| **Coupled V3** | **12.29** | −0.15 | 0.491 | 78.05 % |
| Legacy hybrid* | 10.55 | +7.03 | 0.423 | 84.55 % |

\* Contaminated: it trained on 251 of these rows. On the 42 rows unseen by both, **V3 18.97 vs legacy 22.21**.

**V3 by band:**

| Band | n | V3 MAE |
|---|---:|---:|
| 0–20 | 16 | 39.5 |
| 20–40 | 24 | 29.7 |
| 40–60 | 22 | 15.7 |
| 60–80 | 47 | 12.6 |
| 80–100 | 260 | 8.7 |

**PFAS external** (legacy hybrid, 2,170 rows): MAE 10.58, RO 2.96, NF 11.20. A constant median predictor scores **8.86** (R² −0.54).

**Radjenović, 16 rows:** every model scores 13–14 MAE, with 95 % CIs about ±8 pp.

### 12.6 How to recompute a metric yourself

```python
import pandas as pd, numpy as np
d = pd.read_csv("results/coupled_gated_holdout_predictions.csv")
for col in ["BasePhysics", "CoupledPhysicsHybrid", "SeparateResidualV2", "ExistingHybrid"]:
    e = d[col] - d["Actual"]
    print(col, round(e.abs().mean(), 2), round(e.mean(), 2))
# band-stratified
d["band"] = pd.cut(d.Actual, [0, 20, 40, 60, 80, 101], right=False)
print(d.groupby("band").apply(lambda g: (g.CoupledPhysicsHybrid - g.Actual).abs().mean()))
```

---

## 13. The audit findings, explained with code

### 13.1 The SKK exponent (ED-1)

```python
exponent = -J_w * sigma / P_s_dynamic         # current, simulate_removal.py:1177
exponent = -(1.0 - sigma) * J_w / P_s_dynamic # correct Spiegler–Kedem
```

**Why it matters.** At high σ the current code makes F much smaller, so rejection is over-predicted for tight membranes (0.92 vs the correct 0.48 in the §2.4 example).

### 13.2 The missing observed-rejection correction (ED-2)

The code computes the CP modulus e^{J/k} inside the flux loop but then sets `R_obs = R_pore`. The fix:

```python
cp = math.exp(min(J_w / k_mt, cap))
R_obs = R_pore / (R_pore + (1.0 - R_pore) * cp)
```

### 13.3 Ionic strength from the trace pollutant (DG-3 and ED-6)

Worked example: 0.5 mg/L of a 250 g/mol compound is 0.002 mol/m³ = 2×10⁻⁶ M.

$$\kappa^{-1} = 0.304/\sqrt{2\times10^{-6}} \approx 215\ \text{nm}$$

That is far above 0.1·r_p ≈ 0.04 nm, so the Donnan flag is always 1. Real waters have I ≈ 1–20 mM, giving κ⁻¹ ≈ 2–10 nm.

### 13.4 Calibration never loaded (SW-1)

```python
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibrated_params.json")   # src/…
# file actually lives at models/calibrated_params.json → except: return None → defaults
```

### 13.5 Reproducing the contamination check (EV-1)

This rebuilds the old model's split and checks which test rows it had already seen:

```python
import pandas as pd, numpy as np
from rdkit import Chem
from sklearn.model_selection import GroupShuffleSplit
f = pd.read_excel("data/Nature paper.xlsx", header=1).dropna(subset=["SMILES", "Removal rate (%)"])
f["_p"] = pd.to_numeric(f["MB pore radius rp (nm)"], errors="coerce").round(2)
g = f.groupby(["SMILES", "_p"])["Removal rate (%)"].agg(["max", "min", "count"]).reset_index()
bad = set(zip(*g[(g["count"] > 1) & (g["max"] - g["min"] > 30)][["SMILES", "_p"]].values.T))
f = f[~f.apply(lambda r: (r.SMILES, r._p) in bad, axis=1)]                    # 1,118 rows
can = np.array([Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in f.SMILES])
tv, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(np.zeros(len(f)), groups=can))
seen = set(can[tv])                                                            # legacy training molecules
h = pd.read_csv("results/coupled_gated_holdout_predictions.csv")
hc = np.array([Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in h.SMILES])
u = h[[c not in seen for c in hc]]                                             # 42 rows unseen by both
print((u.ExistingHybrid - u.Actual).abs().mean(), (u.CoupledPhysicsHybrid - u.Actual).abs().mean())
# → 22.21  18.97
```

### 13.6 Constant baseline on PFAS (EV-2)

```python
d = pd.read_csv("results/pfas_external_predictions.csv"); u = d[~d.right_censored.astype(bool)]
y = u.actual_rejection
print((u.hybrid_prediction - y).abs().mean(), (y.median() - y).abs().mean())   # 10.58 vs 8.86
```

### 13.7 Data-basis inconsistency (DG-2)

In the workbook:
- $r_p = 0.01674\cdot MWCO^{0.557}$
- $r_s = 0.0319\cdot MW^{0.4654}$

A molecule whose MW equals the MWCO therefore gets λ ≈ 1.2, and 77.5 % of rows have λ > 1. This is the data-side root cause of saturation. The proposed fix (N33) re-fits each membrane's pore radius from its neutral-solute rows.

### 13.8 What the audit proposes

See the gap audit: 34 equations (N1–N34), 8 condition routes (R0–R7), a gating redesign (provenance confidence, Monte Carlo uncertainty, conformal intervals, abstention), a validation redesign (GroupKFold by molecule, membrane and paper), and a phased roadmap.

---

## 14. Delivery: server and dashboard

[src/server.py](../src/server.py) is a Flask app.
- **`/`** serves `app/index.html`.
- **`/api/predict`** looks up the contaminant and membrane in a reference CSV, merges user overrides (pressure, pH, concentration, time), then calls `HybridRejectionPredictor.predict(..., return_details=True)`. It returns the prediction, a confidence label (gate > 0.8 → "high"), and the resolved properties.
- With `infer` requested, it runs the missing-parameter distribution mode and returns a range.

**Known problems (SW-4):**
- The relative paths resolve against `src/`, not the repo root.
- The model path defaults to the root instead of `models/`.
- The neural fallback needs gitignored artefacts that are not present.
- It serves the **legacy** model, not V3.
- It maps an uncalibrated gate to "confidence".

The dashboard (`app/`) is static HTML/JS with an embedded copy of the dataset (`app_data.js`). That copy still contains some of the wrong structures.

---

## 15. Running everything yourself

| Task | Command | Status |
|---|---|---|
| Data audit | `python scripts\deep_data_quality_audit.py` | works |
| Equation failure trace | `python scripts\trace_equation_failures.py` | works |
| Gated V1/V2 | `python scripts\train_independent_gated_hybrid.py` | works (overwrites V2 artefacts) |
| Coupled V3 | `python scripts\train_coupled_gated_hybrid.py` | works (needs V2 outputs first) |
| Tests | `python scripts\test_gated_hybrid_simulator.py` (and the other `test_*.py`) | 39/39 pass |
| Legacy calibration | `python scripts\calibrate.py` | **broken path** (expects the workbook at the repo root) |
| PFAS benchmark | `python scripts\benchmark_pfas_external.py` | **broken path** (`ROOT` = `scripts/`) |
| Story deck | `python scripts\build_thesis_deck_v2.py` | works |

**Try one prediction interactively:**

```python
from gated_hybrid_simulator import CoupledPhysicsHybrid
m = CoupledPhysicsHybrid.load("models/coupled_gated_hybrid.joblib")
d = m.predict("CC(=O)Nc1ccc(O)cc1",                  # acetaminophen
              return_details=True, pore_radius_nm=0.34, pressure_bar=10, pH=7,
              membrane_type="NF", membrane_name="NF90", solute_charge=0.0, C_feed=0.01)
print(d["prediction"], d["base_physics_prediction"], d["coupling_gate"])
print({k: round(v, 3) for k, v in d["applied_log_parameter_modifiers"].items()})
print({k: round(v["gate"]["weight"], 2) for k, v in d["mechanisms"].items()})   # details are plain dicts
print(d["warnings"])
```

Example output (verified): prediction 87.9 %, base physics 88.5 %, coupling gate 0.24. The gate is low because six warnings fired (no ionic strength, contact angle, logD, projection, zeta or time were supplied). As a result the ML moved `pore_diffusion_scale` by only +0.098 in log space and `pore_scale` by +0.065.

Reading the output: compare `base_physics_prediction` with `prediction` to see how far the ML moved things. Look at which modifiers are non-zero, which mechanism gates are open, and which warnings lowered the coupling gate.

---

## 16. Self-test: questions a committee may ask, with answers

<details><summary><b>1. Why not just use a random train/test split?</b></summary>

With 1,501 rows but only ~190 structures, the same molecule appears many times. A random split tests the model on molecules it has already seen, so you measure memory. The project groups splits by canonical SMILES. Membrane- and paper-grouped splits are still needed.
</details>

<details><summary><b>2. What is the "saturation catastrophe"?</b></summary>

The legacy engine multiplied four partition factors. When the steric factor was ≈ 0 (because the molecule looked bigger than the pore), the product was ≈ 0, so σ ≈ 1 and R ≈ 100 %, and every other mechanism became irrelevant. The 34 worst rows were all over-predicted by 72.6 pp on average.
</details>

<details><summary><b>3. What is the difference between a flag and a gate?</b></summary>

A flag records a condition. A gate changes how much a mechanism contributes. The test: if switching it changes no downstream value, it is metadata, not physics. `flag_steric_breakdown` was only an ML feature.
</details>

<details><summary><b>4. Why do parallel passages add, while barriers multiply?</b></summary>

A molecule entering a pore must overcome *all* barriers in series (size **and** charge **and** hydration), so the probabilities multiply. But a molecule can cross by *any* of several independent routes (pore **or** polymer **or** defect), and fluxes through parallel routes add. The legacy engine let a closed pore erase the polymer route.
</details>

<details><summary><b>5. Why is coupling (V3) better than a residual, if its MAE is not the lowest?</b></summary>

A residual adds an unexplained number. Coupling changes named physical parameters within bounds and reruns the physics, so each prediction can be traced to a mechanism, and extreme corrections are impossible. It also generalises better on truly unseen chemicals (18.97 vs 22.21 on the 42 clean rows).
</details>

<details><summary><b>6. The bias is −0.15. Is the model unbiased?</b></summary>

No. It over-predicts the 0–20 % band by about +40 pp and under-predicts the 95–100 % band by about −7 pp. The overall number is cancellation, which is why band-stratified reporting is required.
</details>

<details><summary><b>7. Does a gate value of 0.9 mean 90 % confidence?</b></summary>

No. A gate is applicability × input confidence × domain proximity; it is not calibrated. Real coverage needs something like conformal prediction intervals.
</details>

<details><summary><b>8. Why was the old model "better" (10.55)?</b></summary>

It had trained on 251 of the 369 test rows. On rows neither model saw, it is worse.
</details>

<details><summary><b>9. Does the model work on PFAS?</b></summary>

Not yet in a useful sense. The legacy hybrid scores MAE 10.58, but predicting the median scores 8.86. It is excellent on RO (2.96) and weak on loose NF. V3 has not been run on PFAS.
</details>

<details><summary><b>10. What single data problem explains most physics failures?</b></summary>

Pore radius (from MWCO) and molecular size (from MW) use inconsistent formulas, so 77.5 % of molecules appear bigger than the pores. Pure sieving then predicts 100 % rejection. That is also why the ML mostly adjusts `pore_scale` and `pore_diffusion_scale`.
</details>

<details><summary><b>11. Why does ionic strength matter, and how is it handled?</b></summary>

It sets the Debye screening length, and therefore how strongly charged molecules are repelled. It is not recorded in the data, so the gated engine assumes 10 mM with low confidence. The resolver wrongly derives it from the pollutant concentration, about 1,000× too low.
</details>

<details><summary><b>12. How are V3's training targets obtained without knowing the true parameters?</b></summary>

From one regularised linearised step: sensitivities from ±8 % nudges, error = truth − base, then Δ = e·A²s / (sᵀA²s + 36). This fails where sensitivities are zero (saturated rows).
</details>

<details><summary><b>13. What is the Spiegler–Kedem equation and what is wrong with the code's version?</b></summary>

R = σ(1−F)/(1−σF) with F = exp(−(1−σ)J/P_s). The code uses exp(−σJ/P_s), which over-predicts tight membranes.
</details>

<details><summary><b>14. What would you do next, in order?</b></summary>

1. Fix the bugs and paths.
2. Run a fair re-test with baselines and cluster CIs.
3. Wire in the unused columns and standard equations (film theory, Ferry/Dechadilok–Deen, measured charge density, multiprotic speciation).
4. Add condition-based routing.
5. Add provenance-based gates and conformal intervals.
6. Extract missing conditions from the papers, build membrane passports, train on the PFAS corpus, and run a final promotion test with band-aware criteria.
</details>

---

## 17. Glossary

| Term | Meaning |
|---|---|
| **Rejection (R)** | 1 − C_permeate/C_feed, in % |
| **Passage** | 1 − R |
| **NF / RO** | Nanofiltration (looser) / reverse osmosis (denser) |
| **MWCO** | Molecular-weight cut-off: the MW that is about 90 % rejected |
| **SMILES / canonical SMILES** | Text encoding of a structure; canonical = one unique form per molecule |
| **InChIKey** | Hashed unique structure identifier; better for identity checks |
| **λ** | Solute radius ÷ pore radius |
| **Φ (partition)** | Fraction of the concentration that can enter the pore |
| **σ (reflection coefficient)** | Maximum rejection at infinite flux |
| **P_s** | Solute permeability |
| **SKK** | Spiegler–Kedem–Katchalsky rejection equation |
| **CP** | Concentration polarization: solute build-up at the membrane surface |
| **Sherwood / Reynolds / Schmidt** | Dimensionless groups for mass transfer, flow and diffusion |
| **Donnan exclusion** | Repulsion of co-ions by fixed membrane charge |
| **Debye length** | Distance over which charge is screened by salt |
| **Born / dielectric exclusion** | Energy penalty for an ion entering low-permittivity pore water |
| **Zeta potential** | Measured surface electrical potential of the membrane |
| **logP / logD** | Oil–water partition (logD = pH-dependent, includes ionization) |
| **pKa** | pH at which a group is 50 % ionized |
| **Zwitterion** | Molecule carrying both + and − charges |
| **LSER / Abraham descriptors** | E, S, A, B, V: solute properties for predicting partitioning |
| **Gate** | 0–1 multiplier controlling how much a mechanism or correction counts |
| **OOD** | Out-of-distribution: outside the training feature ranges |
| **Residual model** | ML predicting truth − physics |
| **Coupled model** | ML predicting changes to named physics parameters |
| **Molecule-disjoint split** | Each molecule in only one of train/validation/test |
| **Leakage** | Test information influencing training |
| **MAE / RMSE / bias / R²** | See §3.1 |
| **Bootstrap CI** | Uncertainty interval from resampling |
| **Conformal prediction** | Intervals with guaranteed coverage from validation residuals |
| **Shapley attribution** | Fair blame assignment averaging over all on/off combinations |
| **Optuna / TPE** | Hyperparameter search library / algorithm |
| **Tikhonov / ridge step** | Least-squares update with a penalty that keeps changes small |
| **pp** | Percentage points |
