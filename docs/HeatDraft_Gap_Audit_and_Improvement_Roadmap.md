# HeatDraft: Gap Audit and Improvement Roadmap

### Where the project falls short: equations, data, evidence and gating, and how to fix each gap

| | |
|---|---|
| **Audit date** | 2026-09-24 |
| **Repository state** | `main` @ `61c5264` plus uncommitted working tree (README, master report, deck, archive) |
| **Scope** | All of `src/`, the training/benchmark scripts in `scripts/`, `data/`, `datasets/`, `models/`, `results/`, and `docs/` |
| **Method** | Direct code review of the three engines and the training scripts, plus three independent read-only audits: (1) equation handbook vs code coverage matrix, (2) evidence and claims re-verification by recomputing every metric from the saved per-row prediction CSVs, (3) data availability and coverage audit of every dataset on disk. The key numbers were spot-checked a second time by hand (§D.0). No repository file other than this report and one README line was modified. |
| **Companion documents** | [HeatDraft_Master_Technical_Report.md](HeatDraft_Master_Technical_Report.md) (the narrative), [Equation_Error_Flow_and_Gated_Refinement.md](Equation_Error_Flow_and_Gated_Refinement.md) (the failure autopsy), [Engine_Equations_Calibrated.md](Engine_Equations_Calibrated.md), [Membrane_Equations_Comprehensive_Flows.md](Membrane_Equations_Comprehensive_Flows.md), [references/Membrane_Equations_Comprehensive.txt](references/Membrane_Equations_Comprehensive.txt) (the 119-entry equation handbook) |

> **How this document differs from the master report.** The master report explains what was built and why. This document answers a different question: *measured against the physics, the data and the evidence standard, where exactly does the project fall short, by how much, and what is the concrete fix?* Every gap has an ID, a file:line location, a quantified impact, and a fix that is itself numbered (N-equations, R-routes, G-gates) so it can be tracked as a work item.

**ID scheme used throughout**

| Prefix | Meaning | Where |
|---|---|---|
| `ED-n` | Defect in an equation that *is* implemented | Part B.6 |
| `DG-n` | Data gap or data defect | Part C |
| `EV-n` | Evidence or claim problem | Part D |
| `SW-n` | Software, reproducibility or deployment problem | Part E |
| `N-n` | New or replacement equation to add | Part F |
| `R-n` | Condition-based route | Part G |
| `GP-n` / `G-name` | Gating problem / new gate | Part H |


**Contents**

- [0. Executive verdict](#0-executive-verdict): scorecard, top-20 findings, the equation count
- [Part A: What the project is](#part-a--what-the-project-is-inventory)
- [Part B: Equation audit](#part-b--equation-audit): coverage, defects ED-1…14, missing physics, loops, all 63 missing entries
- [Part C: Data availability audit](#part-c--data-availability-audit): coverage, derived columns, identity and unit errors, unused columns
- [Part D: Evidence and claims audit](#part-d--evidence-and-claims-audit): EV-1…19, power, leakage, error anatomy, gate behaviour
- [Part E: Software, reproducibility and deployment](#part-e--software-reproducibility-and-deployment)
- [Part F: Equations to add (N1–N34)](#part-f--how-to-improve-1-equations-to-add-with-gate-route-and-data)
- [Part G: Condition-based routing (R0–R7)](#part-g--how-to-improve-2-condition-based-routing)
- [Part H: Gating redesign](#part-h--how-to-improve-3-gating-redesign)
- [Part I: Validation and promotion redesign](#part-i--how-to-improve-4-validation-and-promotion-redesign)
- [Part J: Data acquisition plan](#part-j--how-to-improve-5-data-acquisition-plan)
- [Part K: Prioritised roadmap](#part-k--prioritised-roadmap)
- [Part L: Claims correction register](#part-l--claims-correction-register)
- [Appendix](#appendix)

---

## 0. Executive verdict

### 0.1 Scorecard

| Dimension | Grade | One-line reason |
|---|:--:|---|
| Architecture concept (ML may only move named, bounded physical parameters) | **A−** | Sound, auditable, fails closed; the right idea |
| Physics coverage of the equation handbook | **D** | 25/119 exact, 25 simplified, 6 heuristic, **63 missing**. The newest engine (V3) implements ~4/119 and **zero transport equations** |
| Correctness of the implemented physics | **D+** | Spiegler–Kedem exponent is wrong; the real→observed CP correction is missing; Debye gate uses the trace-solute concentration; the calibration file is never loaded |
| Data sufficiency for the stated physics | **D** | 0 of 1,501 rows have what DSPM-DE needs. Flux, A, temperature, ionic strength, crossflow, IEP and thickness are all 0 %. Pore radius, Stokes radius and charge density are *derived* columns |
| Data correctness | **C** | ~67 rows have the wrong structure, 20 of them missed by the existing audit; the diffusion coefficient has two unit populations 10³–10⁴× apart |
| Evidence behind the headline claims | **C−** | The numbers reproduce to four decimals, but the framing does not hold: the "10.55" baseline was trained on 251/369 of the test rows, and the PFAS headline is *worse than predicting a constant* |
| Validation design | **C−** | Molecule-disjoint only; one split; one test set reused V1→V2→V3; 16-row external set used as a hard promotion criterion |
| Gating | **C** | 14 soft gates, all active on 100 % of rows; confidences are hard-coded constants; uncertainty shrinks toward *no exclusion*, which is a bias |
| Condition-based routing | **F (absent)** | One equation graph for every membrane × solute regime |
| Reproducibility and deployment | **D** | README commands for calibration and the PFAS benchmark are broken; the server loads the wrong paths and serves the legacy model |
| Honesty of the write-up | **B+** | Limitations are stated unusually candidly, but several are understated (§D, Part L) |

### 0.2 The twenty findings that matter most (ranked by severity)

| Rank | ID | Finding | Evidence | Consequence |
|---:|---|---|---|---|
| 1 | EV-1 | The legacy "production" hybrid, which the promotion rule compares against, **was trained on 251 of the 369 V3 holdout rows** (327/369 share a molecule with its training set). On the **42 rows unseen by both models, V3 wins: 18.97 vs 22.21 MAE** | legacy split reconstructed exactly; `results/coupled_gated_holdout_predictions.csv` | The documented promotion verdict (V3 loses 12.29 vs 10.55) is an artefact of contamination and is likely reversed |
| 2 | EV-2 | The PFAS headline (MAE 10.58, 85.76 % within ±20) is **worse than predicting the corpus mean (9.54 / 91.57 %) or median (8.86)**; hybrid R² = **−0.54** | `results/pfas_external_predictions.csv`, recomputed | "External validation passed" is not supported; the model adds no information over a constant on this corpus |
| 3 | EV-3 | The PFAS number belongs to the **legacy** hybrid; **V3 was never run on PFAS** | `scripts/benchmark_pfas_external.py` loads `hybrid_residual_model.joblib` | The README juxtaposes metrics from two different systems |
| 4 | EV-4 | The legacy hybrid's embedded physics is **uncalibrated defaults**; its physics output is ≈ constant (mean 99.96, SD 0.16) on its holdout and exactly 100.0 on all 16 external rows | `results/hybrid_holdout_predictions.csv` `Physics` column | The "production hybrid" is an ML model with a constant offset, not a physics hybrid |
| 5 | ED-1 | **Spiegler–Kedem exponent is wrong**: code has `exp(−J_w·σ/P_s)`, theory has `exp(−(1−σ)J_v/P_s)` | [simulate_removal.py:1177](../src/simulate_removal.py) | At σ = 0.95, J/P_s = 1: correct R = 0.48, code gives 0.92. Tight membranes are over-rejected |
| 6 | ED-2 | The **real→observed CP correction** $R_{obs}=R/(R+(1-R)e^{+J/k})$ is claimed in the equation sheet but absent in code (the handbook prints the exponent with the wrong sign, see ED-14) | [simulate_removal.py:1183](../src/simulate_removal.py) `R_obs = R_pore` | A CP modulus of ≈ 49 is computed and used only for osmotic pressure, not for solute passage |
| 7 | ED-13 | The **V3 engine contains no transport equations**: no water flux, no CP, no SKK, no Stokes–Einstein; flux is replaced by `P/(P+3)` and "CP" is a sigmoid on feed concentration that *lowers* passage as concentration rises | [gated_hybrid_simulator.py:375-378](../src/gated_hybrid_simulator.py) | The newest architecture is a heuristic graph; the "physics" label is largely nominal |
| 8 | DG-1 | **0 / 1,501 rows** have the inputs DSPM-DE needs. Flux, A, B, T, ionic strength, crossflow, IEP, thickness, DOC and recovery are all 0 % | data audit §C.7 | The stated physics cannot be identified from this data; many parameters absorb missing conditions |
| 9 | DG-2 | `r_p` is an exact power law of MWCO and `r_s` an exact power law of MW, on **inconsistent bases**: 77.5 % of rows have r_s/r_p > 1 | data audit §C.3 | Pure sieving predicts 100 % rejection for three quarters of the data; explains the saturation catastrophe |
| 10 | DG-3 | **Ionic strength is set equal to the trace solute's feed concentration** in the resolver (≈ 10⁻³ mM instead of 1–20 mM) | [parameter_resolution.py:199-206](../src/parameter_resolution.py) | Donnan screening is off by 3–4 orders of magnitude wherever the resolver is used |
| 11 | ED-6 | The legacy Debye/Donnan gate computes λ_D from trace `C_feed`; it switches off only above I ≈ 37 M, so it is **always on** | [simulate_removal.py:978-980](../src/simulate_removal.py) | A gate that never gates is metadata (the Master report's own "flags are not gates" lesson, repeated) |
| 12 | DG-4 | **~67 rows carry the wrong structure** (all 24 Bromoform, 14 PFOS missing one F, 7 Hydrocortisone …); the repo audit catches only the MW-detectable ones | InChIKey audit | Chemistry features are wrong for ~4.5 % of rows; about 20 of them (14 PFOS + 6 Hydrocortisone) pass the quarantine and remain in training |
| 13 | DG-5 | **Diffusion coefficient has two unit populations** (817 rows ≈ 10⁻⁹, 538 rows ≈ 10⁻⁵, all labelled cm²/s) | data audit §C.5 | Explains why the legacy ablation found "dataset D adds +6.27 MAE" (the column was disabled rather than fixed) |
| 14 | DG-6 | V3 wires **~15 of 47 workbook columns**; Abraham E/S/A/B/V, δm, Stokes radius, D, pKa2, WS, MWCO and max projection (all 30–100 % filled) are ignored | [train_independent_gated_hybrid.py:97-123](../scripts/train_independent_gated_hybrid.py) | V3 is data-starved by design, not by data availability; plausibly why the legacy hybrid (which uses LSER/WS) scores better on seen chemistry |
| 15 | GP-1 | When a gate's confidence falls, the mechanism fades toward **zero exclusion** (`1 − w(1−φ)`) | [gated_hybrid_simulator.py:330,350,359,369](../src/gated_hybrid_simulator.py) | Missing data becomes a systematic push toward lower rejection |
| 16 | EV-5 | The 16-row external check has bootstrap 95 % CIs about 15 pp wide ([7.4, 22.6] vs [6.4, 21.9]) yet is a **hard promotion criterion** | recomputed | Promotion is decided by noise |
| 17 | EV-6 | V3 shows **regression to the mean**: +39.5 pp bias in the 0–20 % band, −7.0 in the 95–100 % band; the overall −0.15 bias is cancellation | holdout by band | "Bias −0.15" is misleading as a headline |
| 18 | EV-7 | **V3 is effectively off externally**: mean coupling gate 0.285, and predictions move a mean 0.67 pp (max 1.07) from base physics | coupled external CSV | V3's external performance is the base physics' performance |
| 19 | SW-1 | `_load_calibration` looks for `src/calibrated_params.json` (absent), swallows the error and **silently runs defaults**; calibrated engine val R² is −0.05 even when loaded | [simulate_removal.py:399-410](../src/simulate_removal.py), `models/calibrated_params.json` | Any retrain of the legacy hybrid silently uses uncalibrated physics |
| 20 | SW-2 | README commands for **calibration and the PFAS benchmark are broken** (root-relative paths after the restructure); the Flask server resolves `app/` and the model path incorrectly and maps an uncalibrated gate to "high/medium/low confidence" | `scripts/calibrate.py:74`, `scripts/benchmark_pfas_external.py:30`, [server.py](../src/server.py) | The headline results cannot be regenerated as documented |

### 0.3 How many equations does the project lack? (the direct answer)

| Measure | Count | Basis |
|---|---:|---|
| Equation entries in the project's own handbook | **119** | `docs/references/Membrane_Equations_Comprehensive.txt` |
| Implemented exactly (anywhere in code) | 25 | 8 of these live only in print-only MD/PRO/ED demo modes; 1 (TCF) is dead code |
| **Exact equations actually live in the RO/NF rejection path** | **16** | Part B.4 |
| Implemented in simplified form | 25 | one of them (SKK) is mis-coded (ED-1) |
| Replaced by a heuristic substitute | 6 | #27 XDLVO, #31 Cassie–Baxter, #58 Hermia, #77 Freundlich, #85 Flory–Huggins, #117 compaction |
| **Missing entirely** | **63** | Part B.11 lists all 63 by number |
| — of which in rejection-relevant families (flux, CP, steric, charge, SK/KK, partition, temperature, speciation) | **29** | Part B.3 |
| — of which fouling / time (need time-series data) | 10 | |
| — of which module / system scale | 13 | |
| — of which other processes (gas, MD, PRO, ED, batch) | 11 | out of scope for rejection |
| Standard NF/RO physics missing from **both** handbook and code | **19** | Part B.8 (full DSPM-DE/ENP, image forces, PSD, TMS, pH-dependent membrane charge, activity, NOM, micelles, …) |
| Handbook relations implemented by the **V3 gated engine** | **~4 of 119** | HH, Debye length, analytic Donnan, Hooke compaction; 0 transport equations |
| Defects in implemented equations (plus one in the handbook itself) | **13 + 1** | ED-1 … ED-14 |
| Hand-set numeric literals inside V3 `simulate()` | **~171** | vs 23 named parameters, of which 20 are calibrated |
| **New / replacement equations this report specifies** | **34** | N1–N34 (Part F); **19 can be built today** from data already on disk |

---

# PART A — WHAT THE PROJECT IS (inventory)

## A.1 Purpose

HeatDraft predicts the percentage removal (rejection) of organic micropollutants, including PFAS, by nanofiltration (NF) and reverse-osmosis (RO) membranes. It combines a first-principles transport engine with machine learning, under the rule that ML may act only through bounded, named physical parameters.

## A.2 Runtime components

| File | Lines | Class / role | Status |
|---|---:|---|---|
| [src/simulate_removal.py](../src/simulate_removal.py) | 1,898 | `OmniMembraneSimulator`: legacy first-principles engine. RO/NF with a 10-node plug-flow module, Picard flux loop, SKK rejection, orientation-resolved steric partition, Donnan, Born, dehydration, bypass, sorption, LSER, precipitation. MD/PRO/ED demo modes | Used by the legacy hybrid (with **uncalibrated** defaults, EV-4) |
| [src/gated_hybrid_simulator.py](../src/gated_hybrid_simulator.py) | 897 | `GatedTransportSimulator` (new standalone graph), `IndependentGatedHybrid` (V1/V2, residual), `CoupledPhysicsHybrid` (V3, parameter modifiers + rerun) | Latest architecture; not deployed |
| [src/hybrid_rejection.py](../src/hybrid_rejection.py) | 419 | `HybridRejectionPredictor`: legacy situation-aware residual hybrid | **Deployed** by the server; source of the PFAS headline |
| [src/heatdraft_pipeline.py](../src/heatdraft_pipeline.py) | 1,247 | Tabular ML pipeline, RDKit/PubChem/XGBoost imputation, `TabularAttentionNet` | Retired (leaky preprocessing, §D.5) |
| [src/parameter_resolution.py](../src/parameter_resolution.py) | 299 | Provenance-aware missing-parameter resolver | Used by the legacy engine; **not used by V3** |
| [src/inverse_calibration.py](../src/inverse_calibration.py) | 194 | `BoundedInverseCalibrator` (target-aware) | Not in any headline model |
| [src/server.py](../src/server.py) | 232 | Flask API + dashboard | Path and artifact problems (SW-4) |

## A.3 Architecture lineage and current status

| Arch. | Name | Test MAE (369-row holdout unless stated) | Status | Verdict of this audit |
|---|---|---:|---|---|
| 1a | Tabular ML | "76 %" (leaky) | Retired | Correctly retired |
| 1b | TabularAttentionNet | — | Retired | Correctly retired |
| 2 | Legacy physics engine | 13.92 (n = 1,501, **partly in-sample**) | Baseline | Four equation defects + ED-1/ED-2 |
| 3 | Legacy residual hybrid | 10.55 (**contaminated**, EV-1) | Deployed | Physics ≈ constant (EV-4) |
| 4-V1 | Gated hybrid V1 | 11.71 (**unverifiable**, artefacts overwritten) | Superseded | If true, beats V2 and V3 |
| 4-V2 | Gated hybrid V2 (residual) | 12.68 | Superseded | Verified |
| 4-V3 | Coupled physics–ML | 12.29 | "Accepted, not promoted" | Verified; better than legacy on unseen chemistry |

## A.4 Data assets

| Asset | Rows | Role | Key limitation |
|---|---:|---|---|
| `data/Nature paper.xlsx` | 1,501 × 47 | Training/holdout | No operating-condition physics columns (DG-1) |
| `datasets/radjenovic_2008_watres.csv` | 16 | External check | 7/12 compounds and both membranes are in training; own SMILES/charge errors |
| Tomsovic 2026 PFAS workbook (`es6c02287_si_002.xlsx`) | 2,517 (2,210 uncensored) | External PFAS validation (legacy hybrid only) | **Richest condition data in the repo** (IS 96.5 %, DOC 98.6 %, permeance 99.9 %, T 80 %), unused for training; shares 7 references with the primary set |
| `datasets/external/nf10k_source` | 0 | — | Empty submodule pointer |
| Zenodo PFAS_XGB_transformer | 0 | — | Notebooks only; the data file (which has IEP and IS) is missing |

## A.5 Current pipeline (as built)

```mermaid
flowchart LR
  X[Nature workbook<br/>47 cols] -->|_conditions: ~15 cols| S[GatedTransportSimulator<br/>14 soft gates, 18 sigmoids<br/>no flux / CP / SKK]
  S --> F[38-feature vector]
  F --> M[ExtraTrees<br/>13 log-modifiers]
  M -->|× coupling gate<br/>domain·completeness·clash·structure| O[parameter overrides]
  O --> S2[GatedTransportSimulator rerun]
  S2 --> Y[rejection %]
  X -.->|legacy path| L[OmniMembraneSimulator<br/>uncalibrated defaults] --> H[HybridRejectionPredictor<br/>additive residual] --> API[Flask server]
```

---

# PART B — EQUATION AUDIT

## B.1 Method

Every one of the 119 entries in the equation handbook was classified against all five runtime modules as **I** (implemented exactly), **S** (simplified: implemented with an approximation, with what was dropped recorded), **H** (heuristic substitute) or **M** (missing). File:line evidence was recorded for every I/S/H entry. Each entry counts once even when it bundles several formulas.

## B.2 Totals

| Status | Count | % of 119 |
|---|---:|---:|
| Implemented exactly | 25 | 21.0 % |
| Simplified | 25 | 21.0 % |
| Heuristic substitute | 6 | 5.0 % |
| **Missing** | **63** | **52.9 %** |

## B.3 By mechanism family

| Family | Handbook eqs | I | S | H | M | What is missing and why it matters |
|---|---:|---:|---:|---:|---:|---|
| (a) Solvent flux & osmotic pressure | 11 | 1 | 7 | 0 | 3 | Flux loop exists (legacy only), but R_m is one constant for every membrane (ED-9) and Δπ uses the wrong reference (ED-3). **Missing because A (permeability) is not in the data** |
| (b) Concentration polarization / Sherwood | 14 | 4 | 3 | 0 | 7 | Open-channel Lévêque/Dittus–Boelter only; no spacer, stirred-cell or β correlation. **Missing because cell type and crossflow are not recorded** |
| (c) Steric / hindrance | 2 | 1 | 0 | 0 | 1 | The handbook itself lacks Renkin, Ferry, Bungay–Brenner and Dechadilok–Deen; the code adds Ferry, Renkin K_d and Bowen K_c (legacy only) |
| (d) Donnan / DSPM / Nernst–Planck | 9 | 1 | 2 | 0 | 6 | Analytic ideal Donnan only; **no electromigration anywhere**. Missing because ionic composition and pH-resolved membrane charge are absent |
| (e) Dielectric exclusion | **0** | – | – | – | – | **Absent from the handbook.** Code has Born (legacy); image forces absent from both |
| (f) Solution–diffusion & SK/KK | 4 | 0 | 3 | 0 | 1 | SKK mis-coded (ED-1); R_obs missing (ED-2) |
| (g) Adsorption / partition / surfaces | 12 | 0 | 2 | 4 | 6 | Mostly fudges (Freundlich misused in CP, LogP-scaled Langmuir) |
| (h) Temperature / viscosity | 9 | 5 | 1 | 0 | 3 | TCF computed and never used; **T fixed at 298.15 K for every row** (not a data column) |
| (i) Speciation / activity | 3 | 1 | 0 | 0 | 2 | Handbook has no Debye–Hückel or Davies; single-pKa HH only |
| (j) Fouling / time | 12 | 0 | 0 | 2 | 10 | Time model effectively absent; needs time-series data |
| (k) Module scale | 22 | 5 | 4 | 0 | 13 | Recovery, concentration factor, SEC, log-mean and multi-element equations absent |
| (l) MD / PRO / ED / FO / gas / batch | 21 | 7 | 3 | 0 | 11 | Demo sweeps only; batch equations (#98–101) matter because most bench data are stirred cells |
| **Total** | **119** | **25** | **25** | **6** | **63** | Rejection-relevant families (a,b,c,d,f,g,h,i): **29 missing** |

## B.4 What is live in the rejection path

- Of the 25 "implemented" entries, 8 live only in the print-only MD/PRO/ED modes (#40, 42, 61, 62, 70, 86, 87, 102) and 1 (#53 TCF) is dead code. **16 exact equations are live in the RO/NF rejection path.**
- About 21 simplified equations are live (#45 Wilke–Chang is a feature only; #41, 43 and 68 are MD/ED only).
- The whole codebase has exactly **two fixed-point loops**: the RO flux–CP–osmotic Picard loop ([simulate_removal.py:1133-1155](../src/simulate_removal.py); relaxation 0.1, 30 iterations, no convergence flag) and the PRO dual-polarization loop. There is one spatial march (10-node Euler). Everything else — Donnan, dielectric, steric, fouling, sorption, LSER, precipitation, temperature — is a single forward pass of multiplicative factors.

## B.5 The V3 gated engine on its own

`GatedTransportSimulator.simulate` ([gated_hybrid_simulator.py:218-623](../src/gated_hybrid_simulator.py)) implements about **4 of 119** handbook relations: Henderson–Hasselbalch (lines 208-216), Debye length at 25 °C (340), analytic Donnan Γ^|z| (345-349), and Hooke compaction (296). Everything else is a heuristic substitute:

| Mechanism | V3 form | Standard form it replaces |
|---|---|---|
| Steric | `sigmoid((1−λ)/0.16)^2` (328-329) | Ferry $(1-\lambda)^2$ with Dechadilok–Deen K_c, K_d |
| Dielectric | `exp(−s(z²+0.35·TPSA/MW)/r)` (356-358) | Born $\Delta W = \frac{z^2e^2}{8\pi\varepsilon_0 r}(\varepsilon_p^{-1}-\varepsilon_b^{-1})$ |
| Donnan charge | `0.37·\|ζ\|` (345) | measured δm, or Grahame |
| Flux dependence | `P/(P+3)` (375) | $J_w = A(\Delta P - \sigma\Delta\pi)$ |
| CP | `1 − 0.25·σ(C_feed − 1)` (376-378), *decreasing* passage with concentration | film theory $e^{J_w/k}$, *increasing* wall concentration with flux |
| Solution–diffusion | `sd_scale·exp(slope·logD)·exp(−(r/size)²)/pressure_drive` (392-396) | $R = J_w/(J_w + B)$, $B = D_mK_m/\delta$ |
| Solute size | sphere from MW / 1.20 g·cm⁻³ (190-194) | workbook Stokes radius, or min projection |
| Temperature | **none** | Stokes–Einstein, μ(T), TCF |
| Parallel paths | additive passages then clip to [0, 1] (518) | normalised path fractions in permeability units |

It contains **0 transport equations**: no water flux, no CP, no SKK/KK, no film theory and no Stokes–Einstein.

## B.6 Defects in the equations that are implemented (`ED-n`)

| ID | Defect | Location | Quantified impact | Fix |
|---|---|---|---|---|
| ED-1 | **SKK exponent uses σ instead of (1−σ)** | [simulate_removal.py:1177](../src/simulate_removal.py) | σ = 0.95, J/P_s = 1 → correct 0.48, code 0.92. σ = 0.3, J/P_s = 5 → correct 0.29, code 0.25. Tight membranes are over-rejected, loose ones under-rejected; they agree only at σ = 0.5 | `exponent = -(1.0 - sigma) * J_w / P_s_dynamic` |
| ED-2 | **Real→observed CP correction missing** | :1183 | CP modulus ≈ e^3.9 ≈ 49 at defaults; used for π only | $R_{obs} = R/(R + (1-R)e^{+J_w/k})$ (note the **+** sign; see ED-14) |
| ED-3 | Osmotic driving force uses π_m − π_b (the polarisation increment only), counts only the trace solute, i = 1 | :1148-1151 | NDP ≡ P without polarisation; background salt ignored | N2: background electrolyte π, permeate-side π_p |
| ED-4 | Learnable `eps_pore` never reaches the RO path (Born uses the confinement heuristic `e_pore`) | :1042, :1084 vs :1493 | A fitted parameter with no effect on the prediction | Route one ε_pore through both paths (N15) |
| ED-5 | Calibration auto-load path broken; doc values do not match `models/calibrated_params.json`; two documented values exceed their own bounds | :398-410 | Bare `OmniMembraneSimulator()` silently uses hand-tuned defaults | Point to `models/`, fail loudly |
| ED-6 | Debye/Donnan gate uses trace `C_feed` as ionic strength; `donnan_exclusion` ignores its local-concentration argument | :978-980, :678-683 | Gate needs I > ~37 M to switch off, so it is always on; Donnan partition constant along the module | N17: λ_D from background I |
| ED-7 | Shear-alignment orientation model is numerically inert: D_rot ≈ 6.8·10⁹ s⁻¹ vs γ̇ = 1,600 s⁻¹, so Pe_rot ≈ 2·10⁻⁷ | :600-615 | `align_gain` (fitted 1.96) and `creep_k` are unidentifiable | Remove, or replace with a static orientation average (N8) |
| ED-8 | Time-fouling (Hermia cake) factor is inert (K_c ≈ 10⁻¹⁰ s⁻¹) and multiplies solute *passage* rather than flux | :1612-1624, :1234 | Misattributed physics; the documented fouling→flux↓→rejection↓ loop is inverted | Remove until time-series data exist |
| ED-9 | Every membrane has the same hydraulic resistance R_m = 5·10¹³ m⁻¹ (A ≈ 8.1 LMH/bar), modified only by a LogP clamp | :195, :1090 | Flux, SKK and CP cannot distinguish BW30 from NF270 except via pore radius and charge | N1/N14 with registry A |
| ED-10 | `effective_solubility` receives `z_eff = √(z² + z_dip²) ≥ 0`, so acids always take the base branch | :1252 → :784-789 | Wrong pH dependence of the precipitation override for all anions, including every PFAS acid | Pass signed z |
| ED-11 | SMARTS charge fallback counts every N–H as +1 and misses sulfonates | :440-441 | Wrong charge for PFSAs (PFOS, PFBS) and N–H PFAS (FOSA) whenever charge is missing | N18 with a proper microspecies tool |
| ED-12 | Mass not conserved at the velocity floor (concentration update skipped while permeate is withdrawn); recovery never computed | :1209-1212 | Matters only at high recovery; recovery is not reported | Conserve mass; report recovery |
| ED-13 | V3 contains no transport equations; its "CP" term has the wrong sign (B.5) | [gated_hybrid_simulator.py:375-378](../src/gated_hybrid_simulator.py) | Newest engine is heuristic | N1, N3, N13, N22 |
| ED-14 | **The handbook itself prints the observed-rejection relation with the wrong sign**: $R_{obs}=R_{real}/(R_{real}+(1-R_{real})e^{-J_w/k})$. With $e^{-J/k}<1$ this gives $R_{obs}>R_{real}$, contradicting the handbook's own text ("observed rejection is always lower") | [references/Membrane_Equations_Comprehensive.txt](references/Membrane_Equations_Comprehensive.txt) "Real vs. Observed Rejection" (~line 613) | Anyone implementing #48 from the handbook will get CP backwards | Use $e^{+J_w/k}$; correct the handbook |

Also documented earlier in the Master report §13.5 and still relevant: the `sigma ≥ 0.9999` shortcut erases the parallel solution–diffusion path; the hydrophobic bypass calibrates to ≈ 0; the LSER size ratio has a unit error; the defect bounds cannot explain very low rejection alone.

## B.7 Heuristic and magic-constant inventory

| Engine | Measure | Count |
|---|---|---:|
| V3 `simulate()` | numeric literals | ~171 |
| V3 `simulate()` | `_sigmoid(...)` calls with hand-set centre/width | 18 |
| V3 `simulate()` | `_gate(...)` calls | 14 |
| V3 | named parameters in `PARAMETER_BOUNDS` / calibrated | 23 / 20 |
| V3 | hard-coded input confidences (0.20, 0.25, 0.30, 0.45, 0.58, 0.62, 0.65, 0.85, 0.90, 0.95) | 10 distinct |
| Legacy RO path | ad-hoc multiplicative factors (plasticisation blow-up, Freundlich CP hack, `reject_gain` power law, dynamic LSER blend, XDLVO factor, time factor, sorption τ, dehydration methanol exemption, Flory–Huggins clamp, entanglement exp(−(r/0.28)⁸) …) | ~40 |
| Legacy | hidden `.get()` defaults that cannot be set or fitted (`diel_decay_nm`, `visc_decay_nm`, `visc_pore_max`, `dielectric_polymer`, `dehyd_scale`, `default_ionic_strength_mM`) | 6+ |
| Legacy | dead code: `estimate_from_mwco`, `lser_rejection`, `self.TCF` | 3 |

## B.8 Standard NF/RO physics missing from both the handbook and the code

| # | Missing physics | What it would fix | Data required | Available? |
|---:|---|---|---|---|
| 1 | Full DSPM-DE (extended Nernst–Planck across the pore, electroneutrality, Donnan + Born at both interfaces, K_c/K_d) | Charged-solute rejection vs flux and ionic strength | full ionic composition, X_d, r_p, Δx/A_k, ε_pore, pH | ✗ (IS, composition, Δx absent) |
| 2 | Image-force dielectric exclusion (Yaroshchuk; Bandini–Vezzani) | Divalent and polar neutral exclusion | ε_polymer, r_p, I | partial |
| 3 | Pore-size distribution integration (log-normal, r⁴ weighting) | Systematic over-rejection of small solutes, currently patched by `reject_gain` | r*, σ_p per membrane | ✗ → registry |
| 4 | Teorell–Meyer–Sievers transport (diffusion potential) | Salt rejection vs concentration | X, composition, D | ✗ |
| 5 | Membrane charge vs pH (site dissociation, IEP, Grahame ζ→σ_s→X_d) | pH-driven inversion of charged-PFAS rejection | ζ(pH), IEP, site densities, measurement I | ✗ (ζ is one value per membrane, all negative, even at pH ≤ 4) |
| 6 | Multi-ion competition, divalent effects (Ca²⁺ screening and bridging) | PFAS–Ca²⁺ complexation | full water matrix | ✗ (Tomsovic has cations 96–97 %) |
| 7 | Solute–solute coupling, ion pairing | Mixture effects | multi-component data | ✗ |
| 8 | Hagen–Poiseuille pore flux linking R_m to r_p, ε, τ, δ | Membrane-specific flux | pure-water permeability | ✗ → registry; Tomsovic 99.9 % |
| 9 | Film theory with variable properties + developing boundary layer | CP at high wall concentration | μ(C), D(C), ρ(C) | n/a (trace) |
| 10 | Stirred-cell and spacer-filled mass-transfer correlations | Most bench data are stirred cells or spacer cells | rpm, cell radius, spacer geometry | ✗ → `cell_type` column |
| 11 | Kimura–Sourirajan preferential sorption–capillary flow | Organic passage from NaCl reference data | NaCl rejection, Taft parameters | ✗ |
| 12 | Debye–Hückel / Davies activity | Activity-corrected Donnan, pKa shifts | ionic strength | ✗ |
| 13 | NOM / DOC complexation | Apparent size and charge increase in real waters | DOC, SUVA, K_DOC | ✗ (Tomsovic 98.6 %) |
| 14 | Micelle / hemimicelle above CMC | Long-chain PFAS at high dosing | CMC, feed conc., counter-ions | partial |
| 15 | Adsorption breakthrough mass balance | Early-time over-rejection of hydrophobic TrOCs/PFAS | membrane area, feed volume, isotherm | partial (time only) |
| 16 | Arrhenius A(T), B(T) | Temperature behaviour | T | ✗ (Tomsovic 80 %) |
| 17 | Membrane swelling and ageing (Flory–Rehner, Hansen) | Solvent loosening, aged membranes | Hansen δ, exposure history | ✗ |
| 18 | Permeate-side and background-salt osmotic pressure | Brackish/seawater feeds | TDS | ✗ |
| 19 | Hindrance factors over the full λ range (Dechadilok–Deen) | Accuracy for λ > 0.4, the key NF regime for PFAS | r_s, r_p only | **✓ buildable now** |

## B.9 Claimed hubs and feedback loops vs the code

| Hub / loop | Claimed | Actually in code | Verdict |
|---|---|---|---|
| Hub 1 Temperature | T → μ, ρ, D, Debye, p_sat, scaling | T is a constructor constant, always 298.15 K in production; ρ constant; TCF dead; V3 has no T | **Inactive** |
| Hub 2 Flux feedback | J → CP → π → J; J → u → k | J↔CP↔π iterated (Picard); J→u→k marched; CP→solute passage **absent** (ED-2); V3 has no flux | **Partially coupled** |
| Hub 3 pH & chemistry | pH → membrane charge → rejection inversion | pH → solute charge only (when nominal); **pH → membrane charge absent** | **One-pass, solute side only** |
| Hub 4 Concentration | C → μ, ρ, D, π, swelling | only C → π coupled; Donnan ignores C | **Mostly absent** |
| Loops 1–3, 6 (biofouling, cake spiral, reverse solute flux, spacer) | feedback dynamics | not implemented | **Absent** |
| Loop 4 SKK flux→rejection | two-way | one-way, wrong exponent; time-fouling factor inverts the documented direction | **Defective** |
| Loop 5 MD wetting | coupled | MD demo sweep only | **Not coupled** |
| Loop 7 osmotic non-ideality | coupled at high recovery | φ(C) implemented but evaluated at trace C; recovery never computed | **Not exercised** |

## B.10 Documentation drift: equation sheet vs code

`Engine_Equations_Calibrated.md` claims to list every equation "in the exact order the code evaluates them". It does not:

1. SKK exponent (1−σ) in the doc, σ in the code (ED-1).
2. R_obs correction applied in the doc, absent in the code (ED-2).
3. Born permittivity: `[LP]eps_pore` in the doc, confinement heuristic in the code (ED-4).
4. Donnan ρ uses C in the doc, ionic strength or a hidden 10 mM in the code.
5. Φ_total in the doc omits Φ_dehyd.
6. About 12 stages are undocumented: confined μ/ε, dehydration, plasticisation, compaction, Freundlich trace hack, PSD σ, XDLVO factor, time factor, defect path, sorption breakthrough, precipitation override, LSER blend, R(T).
7. Fitted values in the doc do not match `models/calibrated_params.json` (e.g. donnan_scale 2.80 vs 1.70); "val MAE 16.7 %" in the doc vs 15.12 in the file.

## B.11 All 63 missing handbook equations (by handbook entry number)

| Family | Missing entries |
|---|---|
| Fluid dynamics / transport | #1 Navier–Stokes, #3 Kozeny–Carman, #4 **Nernst–Planck**, #13 Knudsen |
| Gas separation / pervaporation | #15 ideal selectivity, #16 Henry, #17 time-lag, #18 pervaporation flux |
| CP & fouling | #22 gel-limited flux, #23 Hermia general, #24 critical flux, #25 SDI/MFI |
| Surfaces | #28 U_LW/U_EL DLVO terms, #29 Young, #32 van Oss–Chaudhury–Good, #33 ΔG_sws |
| Electrostatics | #37 Helmholtz–Smoluchowski ζ |
| Bridging | #46 overall mass-transfer resistance, #48 **R_obs = R/(R+(1−R)e^{+J/k})** (handbook prints −, ED-14), #49 cake growth, #50 Robeson, #51 **Arrhenius A, B**, #52 Clausius–Clapeyron |
| Empirical correlations | #54 LSI, #55 S&DSI, #56 seawater π, #57 compressible cake, #59 asymptotic J(t), #60 normalised permeate flow |
| FO / system | #63 reverse solute flux, #64 **recovery**, #66 concentration factor, #67 specific energy, #69 flux recovery ratio, #71 log-mean Δπ |
| Module / adsorption | #73 Dean number, #74 packing density, #75 **spacer Sherwood**, #78 Monod |
| Electrochemistry / polymer | #79 Nernst, #80 permselectivity, #81 Smoluchowski mobility, #82 Hückel mobility, #83 Fick's 2nd law, #84 Flory–Rehner |
| Process simulation | #94 RK4, #95 multi-element recovery, #96 stage-to-stage update, #97 MD energy balance |
| Batch / properties / numerics | #98 **batch dV/dt**, #99 **batch C = C₀(V₀/V)^{1−R}**, #100 diafiltration, #101 VCF, #104 ρ(T,S), #105 Newton–Raphson, #106 CFL |
| Element design | #109 arithmetic-mean feed–concentrate conc., #110 log-mean conc., #111 element NDP, #112 β = exp(0.7r), #113 element ΔP, #115 **MWCO sigmoid rejection**, #119 spacer-mesh Sh |

**Bold** marks the missing entries that matter most for rejection prediction. Why they are missing falls into three groups:

- **Data-blocked:** #4, #51, #64, #75, #98, #99. They need composition, T, recovery, cell type or batch volume, none of which is recorded.
- **Code omission with data available:** #48 and #115. They need only J_w, k and MWCO.
- **Out of scope for the rejection target:** the gas, MD, ED, pervaporation, scaling-index and energy entries.

---

# PART C — DATA AVAILABILITY AUDIT

## C.1 Primary workbook at a glance

- 1,501 rows × 47 columns, one sheet. 58 references (the top 5 give 35 % of rows). 176 compound names, 191 SMILES, 190 InChIKeys, 180 structure skeletons. 44 membranes (the top 6 give 59 % of rows). NF 910 rows, RO 591.
- Rows complete on all 47 columns: 165. On all but pKa2: 718.

## C.2 Physically required parameters: truly measured, derived, or absent

| Parameter | Coverage | What it really is | Physics blocked |
|---|---:|---|---|
| Pore radius r_p | 100 % | **Derived**: r_p = 0.01674·MWCO^0.557 exactly; 22 values, one per membrane | steric, PSD, HP flux |
| MWCO | 100 % | datasheet, one per membrane | — |
| Stokes radius r_s | 100 % | **Derived**: r_s = 0.0319·MW^0.4654 exactly | steric (basis inconsistent with r_p) |
| Zeta potential | 100 % | one value per membrane; **all negative, even at pH ≤ 4** (205 rows near the IEP); 16/19 membranes with pH sweeps keep one ζ | pH-dependent Donnan |
| σm, δm charge densities | 100 % | **Derived** from ζ (r = 0.996) | Donnan (derived, not measured) |
| Contact angle | 100 % | 73 values, varies by reference | wetting, hydrophobic partition |
| Pressure | 100 % | 2.4–35 bar; artificial jitter in one reference (517.107…525.107 kPa) | flux (without A, incomplete) |
| pH | 100 % | 56 % of rows at exactly 7.0 | speciation |
| Feed concentration | 100 % | 3·10⁻⁴–2,000 mg/L | CP, sorption, micelles |
| Measurement time | 100 % | 50.5 % of rows = 10 min across 38 references (likely a placeholder) | sorption breakthrough |
| pKa1 / pKa2 | 85.5 % / 30.1 % | pKa2 unused by V3 | zwitterions, multiprotic speciation |
| logD 5.5 / 7.4 | 88.7 / 88.0 % | — | partition |
| Abraham E, S, A, B, V | 100 % | unused by V3 | LSER partition |
| Diffusion coefficient | 90.3 % | **two unit populations** (DG-5) | hindered diffusion, Péclet |
| ΔGs-m | 91.1 % | range −7.6 to +2.3; the XDLVO gate (< −20) can never fire | XDLVO |
| Surface energy γm | 100 % | labelled J/m², values are mJ/m² | XDLVO |
| RMS roughness | 81.0 % | — | Wenzel |
| **Flux J_v, pure-water permeability A, B** | **0 %** | — | flux, SKK Péclet, CP |
| **Temperature** | **0 %** | a temperature-effect study is in the data without its temperatures | μ(T), D(T), Arrhenius |
| **Ionic strength / background electrolyte / Ca²⁺** | **0 %** | a "role of calcium ions" study (20 rows) and an "ionic strength" study (14 rows) are included without the values | Donnan, Debye, activity |
| **Crossflow velocity / cell type** | **0 %** | — | CP, Sherwood |
| **IEP, membrane thickness Δx/ε, material** | **0 %** (material recoverable from names for ~95 %) | — | DSPM-DE, pH-dependent charge |
| **NOM/DOC, recovery, filtration volume** | **0 %** | — | complexation, module, batch |
| Dipole moment | 0 % | TPSA stand-in | dielectric (neutral) |

**Complete-case counts.** pH + pressure + (derived) pore size + MWCO: 1,501 (100 %). Adding temperature: 0. Full DSPM-DE set (measured r_p, Δx/ε, pH-resolved X_d, J_v or A, T, I, k): **0 (0 %)**. Relaxed set (derived r_p and X_d, defaulted T and k, but requiring I and J_v or A): still **0**.

## C.3 The derived-column trap (DG-2)

Because r_p comes from MWCO and r_s from MW through *different* formulas, a solute whose MW equals the MWCO gets r_s/r_p ≈ 1.2. As a result **1,163 rows (77.5 %) have r_s/r_p > 1**, so a pure sieving model predicts 100 % rejection for them. Of these, 92 actually have R < 50 % and 38 have R < 20 %. This is the data-side root cause of the saturation catastrophe documented in Master report §13 (median φ_steric = 5.6·10⁻⁴ in the failure cohort). The model cannot be fixed by tuning `pore_scale` inside [0.75, 2.5] alone; the size bases must be made consistent (N33).

## C.4 Chemical identity errors (DG-4)

Checked with RDKit InChIKeys against compound names and CAS:

| Name | Rows wrong | Problem | Caught by repo audit? |
|---|---|---|---|
| Bromoform | 24/24 | ester C₁₁H₂₂O₂ | yes |
| PFOS | 14/58 | one F missing (482 vs 500 Da) | **no** |
| Hydrocortisone | 6/61 epoxide steroid + 1/61 Dexamethasone SMILES | wrong structure | 1 row only |
| Phenylalanine | 6/6 | β-homophenylalanine | yes |
| Chlortoluron, Diuron | 4/4, 4/5 | cyclic benzimidazolone instead of urea | yes |
| Heptafluorobutyric acid | 3/3 | `FF.` fragment | yes |
| Diatrizoate | 2/2 | wrong (502 vs 614 Da) | yes |
| Benzyl alcohol | 1/7 | acetic acid's SMILES | yes |
| Trichloroacetic acid, Urea | 1 each | wrong | yes |
| Antipyrine = Phenazone; Propyphenazone = Isopropylantipyrine | — | same compound under two names | — |

About **67 rows** are wrong; the MW-based quarantine removes 59, of which 8 are harmless hydrate/salt differences. The **only "contradiction"** in `results/condition_aware_contradictions.csv` (acetic acid on ES20, 30.0 vs 78.17) is the Benzyl alcohol row with acetic acid's SMILES — a labelling error, not a replicate conflict. `app/app_data.js` ships several of the wrong structures to the dashboard (Hydrocortisone is given Dexamethasone's SMILES).

## C.5 Unit and range defects (DG-5)

| Column | Problem |
|---|---|
| Diffusion coefficient | 817 rows at 10⁻⁹–10⁻⁸ and 538 rows at 10⁻⁶–10⁻⁴, all labelled cm²/s (e.g. Sulfamethoxazole 7.8·10⁻⁶ vs Carbamazepine 1.8·10⁻⁹) |
| Surface energy γm | labelled J/m², values 31–64 are mJ/m² |
| MinPartialCharge | positive (up to +2.80) for PFOS rows — not physical |
| Surface tension γs | up to 540 dyne/cm — not physical |
| Total charge | −70 to +100 — not interpretable |
| Ethyl acetate charge | −0.992 — wrong |
| Pressure | artificial jitter within one reference |

## C.6 Coverage of chemistry, membranes and outcomes

- **Charge classes:** neutral 714 rows (47.6 %), anionic 592 (39.4 %), cationic 195 (13.0 %). Structural zwitterions: 7 compounds, 48 rows. Amphoteric sulfonamides: 7 compounds, 148 rows. There is **no zwitterion representation** (one net-charge column).
- **PFAS:** 8 compounds, 133 rows (PFHxA 59, PFOS 58). PFOA has 4 rows. **PFBS, PFBA and GenX are absent.**
- **Long tail:** median 3 rows per compound; 40 compounds appear once; the top 20 hold 47.6 % of rows.
- **Membranes:** 44; 17 have fewer than 10 rows; every membrane property is one constant per membrane, so there are really only **~44 membrane data points** for learning membrane physics.
- **Outcome skew:** median rejection 90 %, 64.8 % of rows ≥ 80 %, only 7.3 % in 0–20 %. The low-rejection region is mostly small neutrals on NF, which is exactly where every model fails (0–20 % band legacy-physics MAE 38.4 vs 6.3 in 80–100 %).

## C.7 Condition coverage

- 44 of 58 references use a single pH; 43 use a single pressure.
- 612 compound + membrane pairs: 110 have a pH sweep (603 rows), 82 a pressure sweep, 75 a concentration sweep, 156 a time sweep.
- Only 659 distinct membrane × pH × pressure × time × concentration combinations exist.

## C.8 Replicates and the noise floor

| Grouping key | Groups (n > 1) | Rows | Spread > 20 pp | Median spread |
|---|---:|---:|---:|---:|
| compound + membrane | 259 | 1,149 | 70 | 5.4 |
| + pH + pressure | 186 | 631 | 20 | 1.45 |
| + concentration + time | 43 | 86 | 1 | 0.83 |

- Replicate noise floor at the finest key: pooled SD ≈ **5.4 pp RMSE, 1.2 pp MAE**. A model MAE of ~12 is therefore far above measurement noise; most of the error is model and missing-condition error.
- 93 compound + membrane pairs appear in more than one paper (484 rows); median cross-lab spread 9.0 pp, 28 pairs > 20 pp. That is variation from conditions the data does not record (DG-1).
- **Double counting:** some papers by the same group repeat virgin-membrane data. The silica-fouling paper's rows carry no fouling flag.

## C.9 External data

| Dataset | Overlap with training | Condition columns | Used for |
|---|---|---|---|
| Radjenović 2008 (16 rows) | 7/12 compounds, both membranes | pH, pKa1, charge, rp, contact angle; **zeta and concentration hard-coded**; Gemfibrozil and Mefenamic acid SMILES are wrong isomers; Acetaminophen and HCTZ wrongly charged −1 at pH 5.9 | Hard promotion criterion (inappropriate, EV-5) |
| Tomsovic 2026 PFAS (2,210 uncensored) | 6 PFAS (1,266 rows), 11 membranes, **7 shared references** (256 rows) | **IS 96.5 %, DOC 98.6 %, permeance 99.9 %, ζ 88.6 %, T 80 %, flux 36 %, dipole 100 %**, cations 96–97 %; **no pore radius/MWCO** | Legacy-hybrid validation only; 307 censored rows dropped |
| Jeong et al. AFFF data (Zenodo) | — | IEP and IS columns per the notebooks | **file missing** — request from authors |

## C.10 Columns in the workbook that V3 ignores (DG-6)

V3's `_conditions()` ([train_independent_gated_hybrid.py:97-123](../scripts/train_independent_gated_hybrid.py)) passes: MW, feed concentration, pore radius, pressure, zeta, contact angle, charge, pKa1, pH, membrane type/name, time, logD 5.5/7.4, min projection (**15 inputs**). It does **not** pass ionic strength (so the 10 mM prior fires on 100 % of rows), and it ignores:

| Unused column | Coverage | Physics it would feed |
|---|---:|---|
| Abraham E, S, A, B, V | 100 % | LSER partition (N23) |
| MB volume charge density δm | 100 % | Donnan (N9) |
| Compound Stokes radius / size | 100 % | steric (N5, after N33) |
| Max projection | 100 % | orientation, molecular width (N8) |
| MB MWCO | 100 % | membrane class routing (G.2) |
| log Kow | 100 % | partition fallback |
| Water solubility | 99.4 % | precipitation guard |
| Diffusion coefficient | 90.3 % | hindered diffusion (N25, after N34) |
| Density | 90.3 % | molar volume |
| pKa2 | 30.1 % | zwitterion route (N18/N19) |
| ΔGs-m, γm, γs, RMS roughness | 81–100 % | XDLVO/Wenzel (low priority; units broken) |

---

# PART D — EVIDENCE AND CLAIMS AUDIT

## D.0 Verification method and what reproduces

Every aggregate metric was recomputed from the per-row prediction CSVs with pandas (MAE, RMSE, bias = predicted − actual, R², within ±20 = |error| ≤ 20; bootstrap CIs with B = 5,000). Two results were independently re-checked by hand for this report: PFAS hybrid MAE 10.5766 vs constant-mean 9.5387, constant-median 8.8572, R² −0.538; legacy holdout `Physics` column mean 99.957.

**Reproduces exactly (to four decimals):** V3 12.2877 / 17.4027 / −0.1529 / 0.4907 / 78.05 %; V2 physics 13.2025; V2 hybrid 12.6829; legacy 10.5515 / 18.5273 / +7.0331; PFAS physics 10.7031 and hybrid 10.5766; PFAS unseen 933 rows 11.8339; complete-condition 1,423 rows 9.9178; scrubber 67 groups / 383 rows / 99.478 %; 59 quarantined rows; V3 selection (extra_trees, band_balanced, strength 1.0, log limit 1.0, val MAE 15.3448); per-membrane and per-compound gains; external 4/16 improved. All 39 unit tests pass.

## D.1 Claims that are unsupported, overstated or contradicted (`EV-n`)

| ID | Claim | Location | Finding | Verdict |
|---|---|---|---|---|
| EV-1 | "36 molecules absent from all fitting" applied to a table that includes the legacy hybrid | Master :340 | Legacy trained on 28/36 of those molecules and 251/369 exact rows; "may include some molecules" (:3896) understates it | **Contradicted** |
| EV-2 | PFAS 10.58 MAE / 85.76 % within ±20 as successful external validation | README:12 | Constant mean 9.54 / 91.57 %; R² −0.54; hybrid − physics = −0.13 with reference-cluster CI [−0.90, +0.63] | **Overstated** (no baseline shown) |
| EV-3 | README headline table | README:9-13 | Internal row is V3; PFAS row is the legacy hybrid | **Misleading juxtaposition** |
| EV-4 | "Production hybrid" implies calibrated physics | Master §11 | Payload embeds default parameters (24/26 differ from calibration); physics ≈ 100 constant | **Unstated** |
| EV-5 | "Two hard promotion criteria fail" as a meaningful verdict | README:125 | External criterion n = 16, CIs ±8 pp; internal criterion contaminated | **Criterion invalid** |
| EV-6 | "Bias −0.15" | README:11 | Band biases +39.5 (0–20) … −7.0 (95–100) | **Cancellation** |
| EV-7 | V3 "coupling" on external data | Master §12.9.12 | mean gate 0.285; mean movement 0.67 pp | V3 is effectively off externally |
| EV-8 | "The promotion gate is band-aware" | Master :3913 | Code compares aggregate MAE only ([train_coupled_gated_hybrid.py:349-354](../scripts/train_coupled_gated_hybrid.py)) | **Contradicted** |
| EV-9 | Coupling "costs roughly 0.4 MAE points vs an unconstrained residual on the low bands" | Master :386 | Low-band cost is 2.9–12.5 pp; 0.4 is V3's *overall advantage* | **Contradicted** |
| EV-10 | "The runtime asserts `no_additive_residual = true`" | README:120 | A dict literal `True` ([gated_hybrid_simulator.py:895](../src/gated_hybrid_simulator.py)), not an assertion. The structural property holds, but the "physics" includes a target-fitted per-membrane logit offset of up to ±2.5 | **Overstated** |
| EV-11 | "What the model actually learned to move" (0.3410 / 0.1952) | Master :2593 | These are sensitivity-derived *training targets* on train+val, not modifiers applied at test | **Mislabelled** |
| EV-12 | "8.55 % MAE on unseen PFAS" | commit b9978ab | No artefact; unfiltered script; 57 % of rows are seen molecules; the careful benchmark gives 10.58 | **Unsupported** |
| EV-13 | Nature full-input 14.1, R² 0.172 | Master :1701 | Artefact gives 16.99 / −0.037 | **Mismatch** |
| EV-14 | "205-row variant" 17.95 → 16.01 | Master :1917; `Hybrid_Rejection_Model.md:66-72` | Current artefact: 158 rows, 29.29 → 12.76 | **Stale** |
| EV-15 | Engine "val MAE 16.7 %" | `Engine_Equations_Calibrated.md:10` | File says 15.12 | **Stale** |
| EV-16 | V1 metrics 11.71 etc. | Master :347 | Artefacts overwritten; if true, V1 beats V2 and V3 | **Unverifiable** |
| EV-17 | "80 % rejection interval" for missing parameters | `Missing_Parameter_Inference.md:22` | Empirical coverage 44 % (n = 100) | **Unsupported** |
| EV-18 | Legacy pure physics 13.92 under a "369-row holdout" header | Master :344 | n = 1,501, of which 1,081 were calibration training rows | **Partly in-sample** |
| EV-19 | "Gate strength separates useful from harmful coupling — exactly as designed" | Master :2682 | Post-hoc on test; low-gate group has the lowest base MAE (confounded) | **Suggestive only** |

## D.2 Statistical power

| Cohort | Model | MAE | Row-bootstrap 95 % CI | Constant-mean MAE | Constant-median MAE |
|---|---|---:|---|---:|---:|
| Holdout 369 | Base physics V2 | 13.20 | [11.75, 14.74] | 18.45 | 15.88 |
| | Coupled V3 | 12.29 | [11.08, 13.59] | | |
| | Residual V2 | 12.68 | [11.52, 13.92] | | |
| | Legacy hybrid | 10.55 | [9.10, 12.11] | | |
| Radjenović 16 | V3 | 14.12 | [7.42, 22.61] | 15.87 | 13.09 |
| | Legacy | 13.37 | [6.43, 21.86] | | |
| PFAS 2,170 | Physics | 10.70 | [10.13, 11.31] | **9.54** | **8.86** |
| | Hybrid | 10.58 | [10.02, 11.15] | | |

- **Molecule-cluster bootstrap** (the correct unit; 36 test molecules): V3 [10.30, 14.95]; legacy [7.68, 14.19]; V3 − legacy = +1.74, CI [0.05, 3.43] — barely excluding zero *even with contamination in the legacy model's favour*.
- **Validation–test gap:** V3 validation MAE 15.34 vs test 12.29. The 3-pp gap between two molecule-disjoint cohorts is larger than the 1.74-pp V3-vs-legacy difference being argued over. One split (seeds 42/43) was used for all of V1, V2 and V3.
- **Within ±20 is a weak metric here.** On the 369-row holdout a constant mean scores 83.2 % within ±20, above V3's 78.05 %.

## D.3 Split design and leakage

| Property | V1/V2/V3 | Legacy hybrid |
|---|---|---|
| Molecule-disjoint | ✓ (GroupShuffleSplit on canonical SMILES) | ✓ (on its own split) |
| Scaffold/analog-disjoint | ✗ — median nearest-train Tanimoto 0.45; V3 MAE rises from 8.31 (similarity > 0.8) to 14.74 (≤ 0.4) | ✗ |
| Membrane-disjoint | ✗ — 364/369 holdout rows use a membrane with a target-fitted registry offset | ✗ |
| Publication-disjoint | ✗ — 328/369 holdout rows come from papers that also supply training rows | ✗ |
| Target-aware preprocessing | none (MW identity check only) | **coarse scrubber deletes 383 rows using the target before the split** |
| Stereo/salt variants split across train and test | possible (grouping by canonical SMILES, not skeleton) | possible |
| Priors built on all rows before split | `models/parameter_priors.json` (conditions, not targets) | same |
| Registry labelled "training_rows_only" | final registry actually fit on train+val | — |

**Test-set reuse across architectures.** The same 369-row test set informed V1 → V2 → V3; V2 was explicitly designed to fix V1's *test* high-band weakness (Master :2285-2297). The test set is no longer a clean estimate for the final choice.

**Retired pipeline (Arch. 1).** PowerTransformer, collinearity drop and KNN/XGBoost imputation were fit on the full data before a *random row* split, and Optuna tuned on rows that later form the test set; the "76 %" figure in `HeatDraft_Comprehensive_Report.md:217` inherits this leakage.

## D.4 Where the model fails (error anatomy, V3 holdout)

| Band | n | Base V2 | **V3** | Residual V2 | Legacy | V3 bias |
|---|---:|---:|---:|---:|---:|---:|
| 0–20 | 16 | 46.57 | **39.53** | 27.07 | 52.77 | +39.53 |
| 20–50 | 33 | 36.32 | **28.02** | 21.79 | 38.66 | +27.30 |
| 50–80 | 60 | 15.69 | **12.08** | 9.63 | 14.58 | +6.60 |
| 80–95 | 119 | 8.35 | **10.57** | 13.59 | 4.08 | −8.37 |
| 95–100 | 141 | 7.04 | **7.06** | 9.45 | 2.93 | −7.02 |

| Stratum | n | V3 MAE | Comment |
|---|---:|---:|---|
| NF | 233 | 15.12 | 2× the RO error |
| RO | 136 | 7.43 | |
| Neutral solutes | 51 | 17.46 | worst charge class |
| NF270 alone | 96 | 16.99 | **36 % of total absolute error** |
| Loose NF (NTR7450, UTC60, TS80) | 38 | 20–33 | |

Worst compounds are chemically coherent: small neutrals or weak acids passing loose NF (Benzoic acid +39.6, Ethanol +24.9, Benzylparaben +41.3 — all over-predicted) and zwitterions or high-rejection solutes (Tryptophan −25.2, Creatine −36.4, Lindane −28.2 — under-predicted). These map one-to-one onto routes R1/R2 (small neutral), R4 (hydrophobic) and R5 (zwitterion) in Part G.

**PFAS (legacy hybrid):** NF 11.20 vs RO 2.96; worst classes PFECA 14.46 and PFCA 11.98; worst molecules are all *unseen* (PFTrDA 16.9, PFMOPrA 15.7, PFBS 15.3, HFPO-DA 14.2). In the 80–95 % and 95–100 % bands a constant median beats the model (4.6 vs 6.2; 4.9 vs 9.0).

## D.5 Gate behaviour evidence

From `results/independent_gated_failure_trace.json` and the coupled CSVs:

- **Every one of the 12 mechanisms has `gate.active = true` on 100 % of traced rows.** Gates are soft weights, never switches.
- `IONIC_STRENGTH_INFERRED_LOW_CONFIDENCE` appears on **100 %** of rows; `LOGD_MISSING_USING_LOGP` on 20 %.
- **No guard fired on any traced row.**
- Mean weights in the worst 50 rows: pore 0.90, steric 0.88, membrane_selectivity 0.67, dielectric 0.55, dehydration 0.38, SD 0.38, defect 0.32, clash 0.21, Donnan 0.20, hydrophobic 0.19, sorption 0.13, high_rejection 0.005.
- Residual gate mean 0.734 (never ≥ 0.99). Coupling gate: holdout mean 0.746; external mean 0.285 in a tight band [0.237, 0.301].
- `mechanism_conflict` rows (81) worsen under coupling (9.06 → 9.25).

---

# PART E — SOFTWARE, REPRODUCIBILITY AND DEPLOYMENT

| ID | Problem | Location | Fix |
|---|---|---|---|
| SW-1 | Calibration loader looks in `src/`, swallows the error, runs defaults | [simulate_removal.py:399-410](../src/simulate_removal.py) | Load `models/calibrated_params.json`; raise if missing |
| SW-2 | `calibrate.py` and `failure_analysis.py` read `'Nature paper.xlsx'` from the repo root | `scripts/calibrate.py:74` | Use `data/` |
| SW-3 | `benchmark_pfas_external.py` sets `ROOT = Path(__file__).parent` (= `scripts/`), so every input and output path is wrong; also depends on live PubChem REST | `scripts/benchmark_pfas_external.py:30, :231, :307` | `ROOT = Path(__file__).resolve().parents[1]`; use the cached SMILES JSON |
| SW-4 | Server: `static_folder='app'` and `send_from_directory('app', …)` resolve against `src/`; `HybridRejectionPredictor.load()` defaults to a root-relative path; the neural fallback needs gitignored artefacts (`*.pkl`, `*.pth`, Optuna DB, reference CSV) that are absent; serves the **legacy** model, not V3; maps gate > 0.8 to "high confidence" | [src/server.py](../src/server.py) | Absolute paths from `Path(__file__)`; serve V3 with conformal intervals (Part H.3); remove the dead neural fallback |
| SW-5 | Training order dependency: V3 reads V2 physics parameters from a *results* JSON and loads the V2 joblib; retraining the legacy hybrid silently overwrites the promotion baseline with an uncalibrated one | `scripts/train_coupled_gated_hybrid.py:166, :255` | Promote parameters into `models/`; pin baseline artefacts by hash |
| SW-6 | V1 artefacts overwritten by V2 (single commit) | `results/independent_gated_*` | Version artefacts per run (`results/<arch>/<run-id>/`) |
| SW-7 | `impute_diffusion_xgboost` adds random Gaussian noise — not reproducible | `src/heatdraft_pipeline.py` | Seed it, or remove it |
| SW-8 | Tests (39, all passing) check invariants but **none regenerates a headline metric**, detects the missing calibration file, or checks paths; `test_excel_removal.py` has 0 assertions; the `no_additive_residual` test is tautological | `scripts/test_*.py` | Add metric-regression tests, path smoke tests, and the gate-circulation test (G-circ) |
| SW-9 | `categorize_simulation_errors.py` writes mojibake band labels ("0â€"20%") | results JSON | Write with `encoding="utf-8"` |
| SW-10 | A Chrome browser profile (including `Login Data`, `Cookies`, `History`, `Web Data`) is **tracked in git** under `tmp/pdfs/chrome-pdf-profile-revised-http/`; `tmp/` is now gitignored but the files remain in the index and history | `git ls-files tmp/` | `git rm -r --cached tmp/` and consider purging history (the profile may hold session data) |
| SW-11 | Stale docs quote superseded numbers (EV-13 … EV-15) | docs | Part L register |

---

# PART F — HOW TO IMPROVE (1): EQUATIONS TO ADD, WITH GATE, ROUTE AND DATA

Every proposed equation below is written as (i) the relation, (ii) what it replaces in the current code, (iii) the inputs it needs and whether those inputs are in the workbook today, (iv) the gate condition under which it is allowed to act, and (v) the route(s) in Part G that call it. Equations are numbered **N1–N34** so they can be tracked as work items.

## F.1 Solvent flux and driving force (replaces `pressure_drive = P/(P+3)`, `gated_hybrid_simulator.py:375`)

| # | Equation | Replaces | Inputs (workbook status) | Gate / route |
|---|---|---|---|---|
| N1 | Water flux: $J_w = A\,(\Delta P - \sigma_{salt}\,\Delta\pi)$ | the hyperbolic `pressure_drive` heuristic used as a dilution divisor in pore, SD and hydrophobic passages | $A$ (pure-water permeability) — **absent**; derive from membrane datasheet registry (NF270 ≈ 11–15, NF90 ≈ 6–8, ESPA ≈ 5, BW30 ≈ 3 LMH/bar) | Always on when $A$ resolved from registry; otherwise fall back to $J_w$ prior per membrane class with confidence 0.4 |
| N2 | Van 't Hoff osmotic pressure of *background* electrolyte: $\pi = \phi\,\sum_i c_i\,RT$ | legacy uses trace solute conc. only (`simulate_removal.py:1149`) so $\Delta\pi \approx 0$ | background salt composition — **absent**; ionic strength prior | Active only if $I > 5$ mM measured |
| N3 | Film theory CP: $c_m/c_b = \exp(J_w/k)$, $\;R_{obs}=\dfrac{R_{int}\,e^{-J_w/k}}{1-R_{int}(1-e^{-J_w/k})}$ | V3 `cp_penalty = 1 − cp_scale·σ(C_feed−1)` (`:376`) which is *concentration*-driven, not flux-driven | $k$ from N4; $J_w$ from N1 | Always on; route R2–R5 |
| N4 | Sherwood (Schock–Miquel spacer): $Sh = 0.065\,Re^{0.875}Sc^{0.25}$; laminar Lévêque $Sh = 1.85\,(Re\,Sc\,d_h/L)^{1/3}$ | constants in legacy; absent in V3 | crossflow velocity / cell type — **absent**; add `cell_type ∈ {dead-end stirred, crossflow flat, spiral}` column from the 58 references | Route by cell type (G.4) |

## F.2 Steric / hindered transport (replaces the sigmoid "smooth entry", `:328-330`)

| # | Equation | Replaces | Inputs | Gate / route |
|---|---|---|---|---|
| N5 | Ferry steric partition: $\Phi_s = (1-\lambda)^2$, $\lambda = r_s/r_p$ | `σ((1−λ)/softness)^exponent` | $r_s$: workbook `Compound stokes radius rs (nm)` is 100 % filled but is itself an exact power law of MW ($r_s = 0.0319\,MW^{0.4654}$), and $r_p$ is an exact power law of MWCO. The two bases are inconsistent: 77.5 % of rows have $r_s/r_p>1$. **Use N33 to re-fit $r_p$ on the same size basis before applying N5** | $\lambda<1$; route R2, R3 |
| N6 | Dechadilok–Deen (2006) hindrance: $H=\Phi K_d = 1+\frac{9}{8}\lambda\ln\lambda-1.56034\lambda+0.528155\lambda^2+1.91521\lambda^3-2.81903\lambda^4+0.270788\lambda^5+1.10115\lambda^6-0.435933\lambda^7$ (so $K_d = H/\Phi_s$; $H\to0$ as $\lambda\to1$), $K_c = \frac{1+3.867\lambda-1.907\lambda^2-0.834\lambda^3}{1+1.867\lambda-0.741\lambda^2}$, reflection $\sigma = 1-\Phi_s K_c$ | V3 has **no** $K_c$/$K_d$; legacy uses Renkin + Bowen SHP (`simulate_removal.py:474-484`) | $\lambda$ | $\lambda<0.95$ |
| N7 | Log-normal pore-size distribution: $R = 1-\dfrac{\int_0^\infty (1-\sigma(r))\,J_v(r)\,f(r)\,dr}{\int_0^\infty J_v(r) f(r)\,dr}$, $f(r)=\frac{1}{r\sqrt{2\pi}\ln\sigma^*}\exp\!\left[-\frac{(\ln(r/\bar r))^2}{2\ln^2\sigma^*}\right]$, $J_v(r)\propto r^2$ (Hagen–Poiseuille weighting) | legacy `psd_weighted_sigma` exists but only fires if `pore_distribution_sigma` supplied (never in training); V3 none | $\sigma^*$ — **absent**; literature values for NF270/NF90 (σ* ≈ 1.2–1.4) via registry | Route R2/R3 when $0.6<\lambda<1.3$ (where a single radius is least valid) |
| N8 | Molecular width instead of sphere: $r_{eff} = \tfrac12\,\text{MWd}$ (or $\min$ projection) with orientation average $\langle\Phi\rangle = \int \Phi(\theta)\,p(\theta)d\theta$ | V3 uses `min_projection_nm/2` only as a cross-section, else sphere | `Min/Max projection (Å)` **100 %** in workbook | Route R2 when asphericity > 1.5 |

## F.3 Electrostatics (replaces V3 `rho = donnan_scale·0.37·|ζ|/(2I)`, `:345`)

| # | Equation | Replaces | Inputs | Gate / route |
|---|---|---|---|---|
| N9 | Use measured volume charge density directly: $X_d = \delta_m$ | the zeta-to-charge heuristic with a free 0.37 factor | `MB volume charge density, δm (mol·m⁻³)` is 100 % filled and unused by V3. It is derived from ζ (one value per membrane, no pH dependence), but it at least removes the free 0.37 factor. Replace it with N11 once the registry exists | Always when $\|z\|>0.05$ |
| N10 | Grahame surface charge (fallback when only ζ known): $\sigma_s = \sqrt{8\varepsilon\varepsilon_0 RT\,I}\;\sinh\!\left(\frac{F\zeta}{2RT}\right)$, $X_d = \frac{2\sigma_s}{F\,r_p}$ | same | ζ (100 %), $I$ (absent) | When δm missing |
| N11 | pH-dependent membrane charge (amphoteric site model): $X_d(\text{pH}) = X_{COOH}\,\frac{1}{1+10^{pK_{COOH}-\text{pH}}} - X_{NH_2}\,\frac{1}{1+10^{\text{pH}-pK_{NH_2}}}$; IEP where $X_d=0$ | single ζ value regardless of the row pH | IEP per membrane (NF270 ≈ 3.0–3.5, NF90 ≈ 4.0–4.5) — registry | Route R3 when $\|\text{pH}-\text{IEP}\|<1.5$ (charge sign uncertain) |
| N12 | Ideal Donnan for trace ion in 1:1 background: $\Phi_D = \left(\frac{\sqrt{X_d^2+4c_s^2}-\|X_d\|}{2c_s}\right)^{\|z\|}$ (co-ion); counter-ion $\Phi_D^{-1}$ (enrichment) | co-ion only, counter-ion forced to 1 (`:346-349`, `simulate_removal.py:684-687`) | $X_d$, $c_s = I$ | Counter-ion enrichment enabled for cationic solutes on negative membranes (currently never modelled → cationic over-prediction risk) |
| N13 | Extended Nernst–Planck (DSPM-DE) with electro-migration, Péclet form for trace species: $j_i = -K_{d}D_{\infty}\frac{dc_i}{dx} - \frac{z_i c_i K_d D_\infty F}{RT}\frac{d\psi}{dx} + K_c c_i J_v$; trace-limit closed form $R = 1-\frac{K_c\Phi}{1-(1-K_c\Phi)e^{-Pe'}}$, $Pe' = \frac{K_c J_v \Delta x}{K_d D_\infty \varepsilon}$ | legacy uses SKK with $P_s$; V3 uses no transport equation at all | $\Delta x/\varepsilon$ — derive from pure-water permeability via Hagen–Poiseuille (N14) | Route R3 |
| N14 | Hagen–Poiseuille effective thickness: $\frac{\Delta x}{\varepsilon} = \frac{r_p^2}{8\mu L_p}$ | constant `delta_m` | $L_p$ from registry | Always when $A$ known |
| N15 | Born dielectric exclusion: $\Delta W_B = \frac{z^2e^2}{8\pi\varepsilon_0 r_s}\left(\frac{1}{\varepsilon_p}-\frac{1}{\varepsilon_b}\right)$; $\varepsilon_p = 80 - 2(80-\varepsilon^*)\frac{d}{r_p} + (80-\varepsilon^*)\left(\frac{d}{r_p}\right)^2$ (Bowen) | V3 heuristic `exp(−s(z²+0.35·TPSA/MW)/r)` (`:356`) | $z$, $r_s$, $r_p$ | $\|z\|\ge 0.3$ |
| N16 | Image-force exclusion (Yaroshchuk): $\Delta W_{im} = \frac{z^2e^2}{8\pi\varepsilon_0\varepsilon_b r_p}\,\alpha\,\ln\!\left(1 - e^{-\kappa r_p}\right)$-type correction | absent everywhere | $I$ | Route R3 when $I<10$ mM |
| N17 | Debye length computed from **background** $I$: $\kappa^{-1} = 0.304/\sqrt{I[\text{M}]}$ nm | legacy computes it from **trace C_feed** (`simulate_removal.py:978`) → flag is ~always active; V3 uses correct formula but on a *constant* 10 mM prior | $I$ | Route selector (G.2) |

## F.4 Speciation and activity (replaces single-pKa Henderson–Hasselbalch, `:208-216`)

| # | Equation | Replaces | Inputs | Gate / route |
|---|---|---|---|---|
| N18 | Multiprotic speciation: $\alpha_j = \frac{\prod_{k\le j}K_{a,k}/[H^+]^j}{\sum_m \prod_{k\le m}K_{a,k}/[H^+]^m}$; $\bar z = \sum_j z_j\alpha_j$ **and** $z^2_{rms} = \sum_j z_j^2\alpha_j$ | single pKa; net charge only | `pKa1` 85.5 %, **`pKa2` 30.1 % present, unused** | Route R5 (zwitterion) whenever two pKa bracket pH |
| N19 | Zwitterion fraction: $f_{zw} = \alpha_{(+,-)}$; dielectric/Born uses $z^2_{rms}$ not $\bar z^2$ | zwitterion collapses to $\bar z\approx0$ → no electrostatics | pKa1+pKa2 | R5 |
| N20 | Davies activity-corrected pKa: $pK_a' = pK_a + (2z_{acid}-1)\,0.509\left(\frac{\sqrt I}{1+\sqrt I}-0.3I\right)$ | ignores ionic strength | $I$ | When $I>20$ mM |
| N21 | Temperature-corrected pKa (van 't Hoff): $pK_a(T)=pK_a(298)+\frac{\Delta H^\circ}{2.303R}\left(\frac1T-\frac1{298}\right)$ | none | $T$ — **absent** | only if $T$ recorded |

## F.5 Solution–diffusion and hydrophobic partition (replaces `sd_raw`, `hydro_raw` heuristics, `:392-416`)

| # | Equation | Replaces | Inputs | Gate / route |
|---|---|---|---|---|
| N22 | Solute permeability form: $R_{int} = \frac{J_w}{J_w + B}$, $B = \frac{D_m K_m}{\delta_m}$ | `sd_scale·exp(slope·logD)·exp(−(r/size)²)/pressure_drive` | $J_w$ (N1), $K_m$ (N23), $D_m$ (N24) | Route R1 (dense RO), R4 |
| N23 | LSER membrane partition (Abraham): $\log K_m = c + eE + sS + aA + bB + vV$ | V3 uses logD only; legacy LSER has fixed coefficients and a verified unit error (Master report §13.5 Defect 3) | **Abraham E,S,A,B,V: 100 % in workbook, unused by V3** | Route R1, R4 |
| N24 | Free-volume diffusivity in polymer: $D_m = D_0\exp\!\left(-\frac{\gamma V^*}{V_f}\right)$ or $D_m = D_\infty\exp(-\beta\,V_{mol}^{2/3})$ | Gaussian size decay with free `sd_size_nm` | McGowan volume $V$ (100 %) | R1 |
| N25 | Wilke–Chang / Hayduk–Laudie diffusivity: $D_\infty = \frac{13.26\times10^{-5}}{\mu^{1.14}V_b^{0.589}}$ | V3 has no diffusivity at all; legacy uses Stokes–Einstein on a hydrated radius | **workbook `Diffusion coefficient` 90.3 %** (legacy ablation found many zeros — clean, then use with guard) | Always; guard `D > 1e-7 cm²/s` |

## F.6 Adsorption / time dependence (replaces `early_adsorption = w·(1−sat)·0.35`, `:528-531`)

| # | Equation | Replaces | Inputs | Gate / route |
|---|---|---|---|---|
| N26 | Membrane mass balance: $V\,\frac{dc_f}{dt} = -J_w A_m c_p - m_{mem}\frac{dq}{dt}$, $\;q = \frac{q_{max}K_L c_m}{1+K_Lc_m}$ with $K_L$ from $\log K_{mw} = a\,\log D + b$ | fixed 0.35 factor + exponential with a single global `breakthrough_minutes` | `Measurement time` 100 %, logD 88 %; $A_m$, feed volume — absent (use cell-type priors) | Route R4 when $\log D>2$ and $t$ < 5·$t_{bt}$ |
| N27 | Breakthrough time scaling: $t_{bt} \approx \frac{q_{max}\,m_{mem}}{J_w A_m c_f}$ | global constant | as above | R4 |
| N28 | Apparent vs steady-state rejection: $R_{app}(t) = 1 - \frac{c_p(t)}{c_f(t)}$ with explicit flag `measurement_regime ∈ {pre-saturation, steady}` | none | time | R4 output labelling |

## F.7 PFAS / surfactant-specific (currently no dedicated physics)

| # | Equation | Replaces | Inputs | Gate / route |
|---|---|---|---|---|
| N29 | Chain-length descriptor $n_{CF_2}$ and head-group class (carboxylate / sulfonate / sulfonamide / ether) | none — PFAS treated as generic molecules | SMILES (100 %) | Route R6 |
| N30 | Micellisation: fraction monomer $f_{mono} = \min(1, CMC/c_f)$; micelle radius $r_{mic}\approx 1.5\,l_{tail}$ with $l_{tail} = 0.154+0.1265\,n_C$ nm (Tanford) | none | $c_f$ (100 %), CMC from $\log CMC = a - b\,n_{CF_2}$ | Route R6 when $c_f > 0.1\,CMC$ (rare in drinking-water tests; mostly a guard) |
| N31 | Divalent-cation bridging: $X_{d,eff} = X_d\,(1-\theta_{Ca})$, $\theta_{Ca}=\frac{K_{Ca}[Ca^{2+}]}{1+K_{Ca}[Ca^{2+}]}$ | none | Ca²⁺ — **absent** | only if background composition added |

## F.8 Temperature (currently: legacy `TCF` computed at `simulate_removal.py:375` and **never used**; V3 has no T at all)

| # | Equation | Replaces | Inputs | Gate |
|---|---|---|---|---|
| N32 | Viscosity/diffusivity/permeability temperature correction: $\mu(T)=\mu_{25}\exp\!\left[E_\mu\left(\frac1T-\frac1{298}\right)\right]$, $D(T)=D_{25}\frac{T\,\mu_{25}}{298\,\mu(T)}$, $A(T)=A_{25}\,\mathrm{TCF}(T)$ | fixed 25 °C | $T$ — **absent in workbook**; add per-reference default of 20–25 °C with confidence 0.5 | Always, once T is extracted |

## F.9 Data-consistency relations (prerequisites for everything above)

| # | Equation | Why | Inputs | Gate |
|---|---|---|---|---|
| N33 | **Per-membrane pore radius re-fit from neutral solutes** (inverse DSPM): $\hat r_{p,m} = \arg\min_{r_p}\sum_{i\in\text{neutral},\,m}\big(R_i - R_{DSPM}(r_{s,i}, r_p, J_w)\big)^2$ on training folds only, with $r_s$ on the same basis as N5 | Workbook $r_p$ is a MWCO power law and $r_s$ an MW power law on inconsistent bases, so 77.5 % of rows have $\lambda>1$ and pure sieving predicts 100 % rejection for them | neutral-solute rows per membrane (47.6 % of rows are neutral) | Only membranes with ≥ 8 neutral training rows; otherwise shrink to the membrane-class value |
| N34 | **Unit-consistent diffusivity**: detect the two populations ($10^{-9}$–$10^{-8}$ vs $10^{-6}$–$10^{-4}$, both labelled cm²/s) and harmonise, or replace with Hayduk–Laudie (N25) | The workbook D column mixes units by a factor of 10³–10⁴ | D (90.3 %), V (100 %) | Reject any D that disagrees with Hayduk–Laudie by more than 3× |

**Count:** 34 new or replacement equations (N1–N34). 19 of them (N3, N5, N6, N8, N9, N12, N13\*, N15, N17, N18, N19, N22\*, N23, N24, N25, N26\*, N29, N33, N34) can be implemented **today with data already in the workbook** (\* = needs a registry prior for one input). The other 15 need new data (membrane registry values, ionic strength, temperature, cell type or background composition).

---

# PART G — HOW TO IMPROVE (2): CONDITION-BASED ROUTING

## G.1 Why routing is needed

Right now the V3 engine runs **one equation graph for every row**. Mechanisms are switched on or off by 14 soft gates (`_gate` calls) and 18 hand-tuned sigmoids inside `GatedTransportSimulator.simulate` ([gated_hybrid_simulator.py:218-623](../src/gated_hybrid_simulator.py)). Every gate is a product `applicability × input_confidence × domain_confidence`, and when a gate falls the mechanism fades toward **no exclusion**:

```
applied_passage = 1 − w · (1 − φ)        # gated_hybrid_simulator.py:330, :350, :359, :369
```

So *missing data pushes predictions toward lower rejection*. Uncertainty ends up acting as a physical effect. It should widen the interval instead. On top of that, one global `pore_diffusion_scale` has to serve dense RO, tight NF, loose NF, charged, neutral and hydrophobic solutes all at once. That is why V3's learned movement is dominated by `pore_diffusion_scale` (mean |Δlog θ| = 0.341) and `pore_scale` (0.195) (Master report §12.9.5): the model can only express regime differences through the one parameter that affects every row.

Routing fixes this. A cheap, physically defined **regime classifier** picks the governing equation chain, and each chain has its own small parameter vector and its own ML modifier head.

## G.2 Routing variables (all computable from data already present or from registry priors)

| Symbol | Definition | Source | Threshold(s) |
|---|---|---|---|
| λ | $r_s / r_p$ on a **consistent size basis** (after N33 re-fit; raw workbook ratio has 77.5 % of rows > 1) | `Compound stokes radius rs (nm)` + re-fitted $r_p$ | 0.3, 0.8, 1.2 |
| ξ | $\kappa^{-1}/r_p$ (Debye length over pore radius) | ionic strength $I$ (absent → prior 10 mM, flagged) | 0.1 (screened), 1 (overlapping) |
| $\bar z$, $z_{rms}$, $f_{zw}$ | multiprotic speciation (N18/N19) | pKa1 (85.5 %), pKa2 (30.1 %), pH (100 %) | $\|\bar z\|$ 0.1, 0.5; $f_{zw}$ 0.5 |
| ΔpH_IEP | pH − IEP(membrane) | membrane registry | ±1.5 |
| logD(pH) | interpolated from logD 5.5 / 7.4 | 88 % | 1.0, 2.5 |
| τ | $t_{meas} / t_{bt}$ (N27) | `Measurement time (min)` (100 %) | 1, 5 |
| κ_mem | membrane class: RO / tight-NF (MWCO < 300 Da) / loose-NF (MWCO ≥ 300 Da) | `MB MWCO (Da)` (100 %) + `Type of MB` | 300 Da |
| PFAS | ≥ 3 contiguous CF₂ in SMILES | SMILES | boolean |
| tier | completeness tier T0 (all critical inputs measured) … T3 (identity only) | provenance from [parameter_resolution.py](../src/parameter_resolution.py) | — |

## G.3 Route table

| Route | Condition (soft, see G.5) | Governing chain | Equations | Free parameters (per route) | Documented failure it targets |
|---|---|---|---|---|---|
| **R0 Abstain** | identity invalid, or worst-feature OOD > threshold, or tier = T3 | none — return interval from membrane-class prior | — | — | Silent extrapolation |
| **R1 Dense SD** | κ_mem = RO **and** $\|\bar z\|<0.1$ **and** λ < 0.8 | Solution–diffusion + LSER partition + film CP | N1, N3, N22–N25 | LSER coefficients $c,e,s,a,b,v$; $D_0$ | Small neutral / volatile solutes (Master §13.6) |
| **R2 Steric NF** | κ_mem ∈ NF **and** $\|\bar z\|<0.1$ **and** logD < 2.5 | DSPM steric + Hagen–Poiseuille + PSD + film CP | N1, N3–N8, N14 | σ* per membrane, Δx/ε | Flexible polyols, sugars (xylitol) |
| **R3 Charged NF (DSPM-DE)** | $\|\bar z\| \ge 0.1$ **and** ξ > 0.1 | Steric + Donnan (δm, pH-dependent X_d) + Born + ENP | N5, N6, N9–N17 | ε*, pK_COOH | Weak acids, sulfonamides (sulfamethazine −8.11 bias over 29 rows) |
| **R4 Hydrophobic sorption** | $\|\bar z\|<0.3$ **and** logD > 2.0 **and** τ < 5 | R1 or R2 base + mass-balance adsorption transient | N26–N28 on top of R1/R2 | $a, b$ in $\log K_{mw}$; $q_{max}$ scale | Hydrophobic aromatics — early apparent rejection then breakthrough |
| **R5 Zwitterion** | $f_{zw} > 0.5$ | Steric + dielectric on $z_{rms}$; no co-ion Donnan | N5, N6, N15, N18, N19 | hydration-shell factor | Tryptophan (−5.41 over 6 rows), glutamine |
| **R6 PFAS surfactant** | PFAS = true | R3 with head-group charge + chain-length size; micelle guard | N29, N30 (+N31 if Ca²⁺ known) | head-group-specific ε* | Short-chain PFCA leakage in the PFAS corpus |
| **R7 Structure-limited** | λ > 1.2 after PSD | Defect-only passage $R = 1 - f_{def}$, $f_{def}$ per membrane | N7 tail + defect | $f_{def}$ per membrane class | Saturation catastrophe (Master §13) |

## G.4 Secondary routing on the experimental set-up (needs one new column)

| Cell type | CP / mass-transfer equation | Time handling |
|---|---|---|
| Dead-end stirred cell | $k = 0.23\,(\omega r^2/\nu)^{0.567}\,Sc^{0.33}\,D/r$ (Smith–Colton type) | Batch concentration factor $c_f(t)$ |
| Cross-flow flat sheet | Lévêque / Schock–Miquel (N4) | Recirculating steady state |
| Spiral-wound module | Schock–Miquel with spacer + 1-D module ODE (the legacy `simulate_mode_RO` loop, [simulate_removal.py:1102-1212](../src/simulate_removal.py)) | Recovery-dependent |

This needs one column, `cell_type`, which can be extracted once for each of the 58 references in the workbook. The per-row cost is zero.

## G.5 Soft routing: mixture-of-experts, not if/else

Hard thresholds create discontinuities, and those were one of the root failures documented in [Equation_Error_Flow_and_Gated_Refinement.md](Equation_Error_Flow_and_Gated_Refinement.md) §5.7. The router should output weights:

$$
w_k(\mathbf{x}) = \frac{\exp\big(g_k(\mathbf{x})/T\big)}{\sum_j \exp\big(g_j(\mathbf{x})/T\big)},\qquad
R(\mathbf{x}) = 1 - \sum_k w_k(\mathbf{x})\, P_k(\mathbf{x};\theta_k)
$$

Here $g_k$ is a sum of physically centred logistic terms, for example $g_{R3} = \beta_1\,\sigma\!\big((|\bar z|-0.1)/0.05\big) + \beta_2\,\sigma\!\big((\xi-0.1)/0.05\big)$. Two rules apply:

1. The *centres* stay fixed at physical thresholds (λ = 1, ξ = 0.1, logD = 2.5, …). Only the slopes β and the temperature $T$ are fitted, on training folds only.
2. Routing mixes **passages** $P_k$, never rejections. Parallel pathways add in flux, so mixing passages conserves mass.

## G.6 Router pseudocode

```python
def route_and_predict(row, registry, experts, T=0.5):
    s = resolve_state(row, registry)             # provenance + confidence + interval per input
    if s.identity_invalid or s.ood_max > OOD_MAX or s.tier == "T3":
        return abstain(s)                          # R0: interval only, no point estimate
    feats = routing_variables(s)                   # λ, ξ, z̄, z_rms, f_zw, logD, τ, κ_mem, PFAS
    logits = {k: g_k(feats) for k in ROUTES}       # physically centred logits
    w = softmax(logits, T)
    passages, lineage = {}, {}
    for k, wk in w.items():
        if wk < 0.02:                              # prune negligible experts
            continue
        theta_k = experts[k].base_params
        dtheta = experts[k].ml_head(feats) * coupling_gate(s, k)   # bounded log-modifiers
        P_k, trace_k = experts[k].physics(s, theta_k * exp(dtheta))
        passages[k], lineage[k] = P_k, trace_k
    P = sum(w[k] * passages[k] for k in passages) / sum(w[k] for k in passages)
    interval = conformal_interval(P, route=argmax(w), tier=s.tier)   # Part H.3
    assert_gate_circulation(lineage)               # every active gate changed the output
    return 100 * (1 - P), interval, w, lineage
```

## G.7 Implementation order for routing

1. **Wire the workbook columns V3 ignores** (δm, Stokes radius, diffusion coefficient, Abraham E–V, pKa2, MWCO, max projection, water solubility) into `_conditions()` at [train_independent_gated_hybrid.py:97-123](../scripts/train_independent_gated_hybrid.py). No new data is needed.
2. **Build the membrane registry** (IEP, $L_p$, σ*, MWCO class, material) for the distinct membranes in the workbook, from datasheets and literature.
3. **Implement R1, R2, R3 and R7 first.** They cover the bulk of rows, and each has closed-form equations.
4. **Add R5** (needs pKa2, 30.1 % coverage). **Add R4** only for rows with logD > 2 and time data.
5. **Add R6 and validate it only on the PFAS corpus.** Keep that corpus out of training, so it stays a clean external test.

---

# PART H — HOW TO IMPROVE (3): GATING REDESIGN

## H.1 Problems with the current gates (evidence)

| # | Problem | Where | Consequence |
|---|---|---|---|
| GP1 | Low confidence shrinks the mechanism toward **zero exclusion** | [gated_hybrid_simulator.py:330,350,359,369](../src/gated_hybrid_simulator.py) | Missing data becomes a physical bias toward low rejection |
| GP2 | 18 sigmoid centres/widths and ~171 numeric literals in `simulate()` are hand-set; only 23 names are in `PARAMETER_BOUNDS` and only 20 are calibrated | `simulate()` lines 218-623; `CALIBRATED` at [train_independent_gated_hybrid.py:45](../scripts/train_independent_gated_hybrid.py) | The structure is neither calibrated nor sourced; gate shapes cannot be justified from data |
| GP3 | Input confidences are hard-coded constants (0.20, 0.25, 0.30, 0.45, 0.58, 0.62, 0.65, 0.85, 0.90, 0.95), not derived from provenance | lines 250-320 | "Confidence" does not track the real quality of a value. `parameter_resolution.py` already computes provenance confidences, but V3 does not use them |
| GP4 | The residual/coupling gate is not a calibrated probability, yet the server maps it to `high/medium/low` confidence | [server.py](../src/server.py) predict route (`gate > 0.8 → "high"`) | Contradicts the Master report §22.4 caveat |
| GP5 | The mechanism-clash attenuation (0.65) is too permissive: conflict rows worsen 9.06 → 9.25 MAE | Master §22 item 21; [gated_hybrid_simulator.py:845-847](../src/gated_hybrid_simulator.py) | ML still moves parameters where the physics contradicts itself |
| GP6 | OOD distance is the *mean* normalised exceedance over all 38 features, so one far-out critical feature is diluted by 37 in-range ones | lines 726-735, 833-843 | The OOD gate stays high under single-feature extrapolation (e.g. an unseen pore radius) |
| GP7 | The legacy Donnan activity flag uses trace `C_feed` as the ionic strength | [simulate_removal.py:978-980](../src/simulate_removal.py) | At trace concentration the Debye length is ~100 nm ≫ 0.1·r_p, so the flag is effectively always 1 and gates nothing |
| GP8 | No test enforces that every active gate changes the output (the gate-circulation invariant) | `scripts/test_*.py` | The flags-not-gates failure (Master §14) can come back silently |

## H.2 New gate set (each defined by a formula, not a constant)

| Gate | Formula | Acts on | Replaces |
|---|---|---|---|
| **G-prov** provenance confidence | $c_i$ from `ParameterResolver`: measured ≈ 0.95; compound–membrane prior $0.6\,n/(n+3)$; membrane prior; class prior; global ≈ 0.2 | each input | hard-coded 0.20–0.95 |
| **G-unc** uncertainty propagation | Monte Carlo over the resolved intervals (legacy `simulate_mode_RO_distribution` already exists, [simulate_removal.py:1310](../src/simulate_removal.py)): $\hat P = \mathbb E[P]$, width $= q_{90}-q_{10}$ | point estimate + interval | fixes GP1: missingness no longer biases the expected value |
| **G-route** route applicability | softmax weight $w_k$ (G.5) | expert mixture | per-mechanism on/off heuristics |
| **G-ood-max** worst-feature OOD | $\max_{j\in\text{critical}} e_j$ over {λ, pore radius, pH, $\|z\|$, logD, pressure, δm}, plus Mahalanobis distance on the rest | ML coupling | mean exceedance (GP6) |
| **G-clash** | $\exp(-k\cdot\text{clash})$, with $k$ fitted so conflict-row validation MAE never worsens; floor 0 | ML coupling | constant 0.65 (GP5) |
| **G-sign** monotone sign guard | reject a modifier whose effect contradicts physics (e.g. a larger `pore_scale` must never raise rejection); enforce with monotone constraints in HistGB/XGBoost | ML head | none today |
| **G-tail** upper-tail protection | already exists for V1 (`upper_tail_physics_support`, lines 666-683); extend it to V3 | ML coupling | V1 only |
| **G-abstain** | abstain when the conformal interval width > 40 pp, or ood-max > 1, or the identity guard fails | final output | none — the model always answers |
| **G-circ** circulation test | for each active gate, perturb its weight by ±10 % and assert $\|\Delta R\| > 10^{-4}$; fail CI otherwise | test suite | GP8 |

## H.3 Making "confidence" a real probability: route-stratified conformal prediction

On the calibration fold, compute absolute residuals $r_i = |y_i - \hat y_i|$ separately for each (route, completeness-tier) cell (Mondrian conformal). For target coverage $1-\alpha$, set $q_{k,t}$ to the $\lceil (n+1)(1-\alpha)\rceil / n$ empirical quantile of those residuals, and report $\hat y \pm q_{k,t}$. This gives a finite-sample marginal coverage guarantee within each cell, which the current gates cannot give. The server's `high/medium/low` label should come from the interval width, not from the gate value.

## H.4 Training the coupled modifiers properly (fixes a V3 methodological weakness)

`derive_modifier_targets` ([train_coupled_gated_hybrid.py:47-87](../scripts/train_coupled_gated_hybrid.py)) takes **one linearised Tikhonov step** around the base point, with the prior fixed at 36 (= (6 pp)²). Wherever the steric sigmoid is saturated, the local sensitivities are ≈ 0, so the target modifier is ≈ 0 and the ML head **cannot** learn to correct those rows. This is consistent with the observed high-band degradation (Master §23.5: it offsets 79 % of the net gain). Three fixes:

1. **Iterate the per-row solve** (Levenberg–Marquardt, 5–10 steps) inside a trust region equal to the parameter allowance.
2. **Or make the simulator differentiable.** `GatedTransportSimulator.simulate` is pure scalar NumPy, so it can be ported to JAX or PyTorch. Then train the modifier head end-to-end, with the loss on rejection plus an L2 prior on the log-modifiers.
3. **Replace the single split.** Today model selection uses one `GroupShuffleSplit` and picks among 32 candidates on one validation fold. Use 5-fold GroupKFold by molecule, then GroupKFold by membrane, then leave-one-reference-out.

---

# PART I — HOW TO IMPROVE (4): VALIDATION AND PROMOTION REDESIGN

## I.1 Re-baseline first (before any new modelling)

The promotion verdict must be recomputed on a fair footing. Until then no architectural claim, positive or negative, is supported.

| Step | Action | Why |
|---|---|---|
| I.1.1 | **Retrain the legacy hybrid on V3's exact train+val split** (same 1,442 eligible rows, same seeds) with the calibrated engine loaded (SW-1) | Removes the 251-row contamination (EV-1) and the uncalibrated-physics confound (EV-4) |
| I.1.2 | Until I.1.1 exists, **report the 42-row unseen-by-both subset** (V3 18.97 vs legacy 22.21) next to the 369-row numbers | The only clean head-to-head available today |
| I.1.3 | **Run V3 on the PFAS corpus** with the same filters | EV-3: the README may not show PFAS numbers for V3 until they exist |
| I.1.4 | Add **constant-mean, constant-median and membrane-class-mean baselines and R²** beside every MAE | EV-2: on PFAS no current model beats a constant |

## I.2 Cross-validation protocol (replaces the single GroupShuffleSplit)

| Tier | Grouping | Folds × repeats | Purpose |
|---|---|---|---|
| CV-A | molecule (structure-skeleton InChIKey, not canonical SMILES) | 5 × 5 | chemical generalisation; merges stereo/salt variants |
| CV-B | scaffold (Bemis–Murcko) | 5 × 3 | analog-disjoint generalisation |
| CV-C | membrane | leave-one-membrane-out for the top 16 membranes (81 % of rows) | **the most serious gap (Master limitation 16)** |
| CV-D | reference (publication) | leave-one-reference-out (58 folds) | lab/protocol generalisation |
| EXT | Tomsovic unseen-molecule, unseen-reference subset | fixed | true external test |

Rules:

1. All fitting (physics calibration, membrane registry, priors, router slopes, modifier heads, conformal quantiles) happens **inside** each training fold. That includes `parameter_priors.json`, which is currently built on all rows.
2. Hyperparameter search uses nested CV or a fixed inner fold, never the outer test fold.
3. **Freeze a final test set now**: either the Tomsovic unseen-reference subset or a newly extracted reference set. It is evaluated **once**, at promotion time.

## I.3 Uncertainty reporting

- Report the molecule-cluster bootstrap CI (and the reference-cluster CI for PFAS) for every MAE and every paired difference.
- A difference is only claimed when its paired cluster-bootstrap CI excludes zero.

## I.4 New promotion rule (replaces `train_coupled_gated_hybrid.py:349-354`)

A candidate C is promoted over the incumbent B only if **all** of the following hold, each computed on CV-A and CV-C (and EXT when available):

| # | Criterion | Formula |
|---|---|---|
| P1 | Non-inferior overall | upper bound of the 95 % cluster CI of $\text{MAE}_C - \text{MAE}_B$ < +0.5 pp |
| P2 | Band-aware (the thing EV-8 says exists but does not) | for every band $b$ with $n_b \ge 30$: $\text{MAE}_{C,b} \le \text{MAE}_{B,b} + 1.0$ pp, and macro-band MAE strictly lower |
| P3 | Bias bounded per band | $\|\text{bias}_{C,b}\| \le 15$ pp for every band (V3 today: +39.5 in 0–20) |
| P4 | Beats trivial baselines | MAE and RMSE below the membrane-class-mean baseline on EXT |
| P5 | Calibrated intervals | empirical coverage of the nominal 80 % conformal interval within [75 %, 85 %] per route |
| P6 | Architectural invariants | gate-circulation test passes; no additive residual path; all outputs traceable to named mechanisms |
| P7 | External set is large enough | n ≥ 200 rows, ≥ 5 membranes, ≥ 3 references; the 16-row Radjenović set is **reported, never used as a criterion** |

## I.5 Censoring

The PFAS corpus has 307 right-censored rows (">X %"). Evaluate them with a censored loss (error = max(0, X − ŷ) when the truth is "> X") instead of dropping them. When the corpus is used for training (Part J), fit with a Tobit-style likelihood.

---

# PART J — HOW TO IMPROVE (5): DATA ACQUISITION PLAN

Ordered by value per unit effort.

| Priority | Action | Fills | Effort | Unlocks |
|---:|---|---|---|---|
| 1 | **Fix what is already on disk.** Re-derive SMILES from CAS (PubChem PUG-REST, cached), verify InChIKeys, merge the synonym pairs; harmonise the diffusion-coefficient units (N34); fix γm and ΔG unit labels; remove the pressure jitter; fix the Radjenović SMILES and charges; rebuild `app/app_data.js` | DG-4, DG-5 | 1–2 days | Correct chemistry for ~67 rows; usable D column |
| 2 | **Extract per-reference methods metadata** from the 58 source papers into a `reference_conditions.csv`: background electrolyte and ionic strength, Ca²⁺/Mg²⁺, DOC, temperature, flux or pure-water permeability, crossflow velocity, **cell type** (stirred / crossflow / spiral), recovery, virgin vs fouled flag. The top 20 references cover ~80 % of rows | DG-1 | 1–2 weeks | N1–N4, N10, N12, N16, N17, N20, N32; routing G.4 |
| 3 | **Membrane registry** (`models/membrane_registry.json`) for the 16 membranes covering 81 % of rows: material, active-layer thickness, pure-water permeability $L_p$, MWCO, DSPM-fitted $r_p$ and Δx/ε, ζ(pH) curve and IEP, pore-size spread σ*, contact angle with method, per-field uncertainty and source | DG-2, ED-9 | 1–2 weeks | N7, N11, N13, N14, N33; routes R2/R3 |
| 4 | **Descriptors.** EPA CompTox/OPERA pKa, logKow, WS for all 190 structures; microspecies and zwitterion fractions at each row's pH (Dimorphite-DL, MolGpKa or ChemAxon); dipole moment and molar volume from xtb; cross-check Abraham descriptors against the UFZ-LSER database | pKa2 gap, dipole 0 % | 3–5 days | N18, N19, N23; route R5 |
| 5 | **Use the Tomsovic PFAS corpus for training** (not only validation). Keep an unseen-reference, unseen-molecule holdout. It carries IS, DOC, permeance, T and cations, exactly what the primary set lacks | DG-1 for PFAS | 3–5 days | Route R6; N31 |
| 6 | Request the Jeong et al. AFFF dataset (it has IEP and ionic strength) | IEP | email | N11 validation |
| 7 | Temperature studies (e.g. RO temperature-effect papers) | T | 1 week | N21, N32 |
| 8 | Fouling/time-series data (lowest priority): at minimum a fouled/virgin flag and matrix type (pure, synthetic, real) for existing rows | family (j) | ongoing | N26–N28 properly |

**Registry template** (one record per membrane):

```json
{
  "NF270": {
    "material": "semi-aromatic piperazine polyamide",
    "class": "loose-NF",
    "mwco_da": {"value": 200, "source": "datasheet"},
    "Lp_lmh_bar": {"value": 13.0, "low": 11.0, "high": 15.5, "source": "<ref>"},
    "rp_nm_dspm": {"value": 0.42, "low": 0.38, "high": 0.46, "source": "<ref>"},
    "dx_over_eps_um": {"value": 1.2, "source": "<ref>"},
    "pore_sigma_star": {"value": 1.30, "source": "<ref>"},
    "iep": {"value": 3.3, "source": "<ref>"},
    "zeta_ph_curve": [[3, 2.0], [5, -18.0], [7, -30.0], [9, -38.0]],
    "contact_angle_deg": {"value": 28, "method": "sessile drop"},
    "provenance_confidence": 0.8
  }
}
```

(The numeric values above are placeholders showing the shape; fill each one from a cited source.)

---

# PART K — PRIORITISED ROADMAP

Each phase has an acceptance test. Do not start a phase until the previous phase's test passes.

### Phase 0 — Correctness and hygiene (≈ 1 week)

| Item | IDs | Acceptance test |
|---|---|---|
| Fix the SKK exponent; add the R_obs CP correction; fix λ_D input; fix the solubility sign; fix mass conservation at the velocity floor | ED-1, ED-2, ED-6, ED-10, ED-12 | Unit tests against hand-computed SKK values (σ = 0.95, J/P_s = 1 → R = 0.48) and a film-theory example |
| Fix the calibration loader; fix script paths; fix server paths | SW-1–SW-4 | Every README command runs from a clean checkout; a smoke test asserts the calibrated parameters are loaded |
| Remove inert physics (orientation alignment, time-fouling factor) or mark them diagnostic-only | ED-7, ED-8 | Gate-circulation test (G-circ) passes |
| Untrack the Chrome profile | SW-10 | `git ls-files tmp/` is empty |
| Fix identity and unit defects in the data | DG-4, DG-5 | InChIKey–name–CAS consistency test passes for all rows |

### Phase 1 — Honest re-baseline (≈ 3–5 days)

| Item | IDs | Acceptance test |
|---|---|---|
| Retrain the legacy hybrid on V3's split with calibrated physics; run V3 on PFAS; add baselines and cluster CIs | EV-1–EV-5 | A single table: every model × {CV-A, CV-C, 42-row unseen-by-both, PFAS} with MAE, RMSE, R², band MAE, constant baselines and 95 % cluster CIs |
| Apply the claims-correction register | Part L | README and master report updated |

### Phase 2 — Wire existing data and the no-new-data equations (≈ 2 weeks)

| Item | IDs | Acceptance test |
|---|---|---|
| Pass the 11 ignored column groups into V3 `_conditions()`; pass ionic strength through the resolver (with the DG-3 fix: *not* from feed concentration) | DG-6, DG-3 | Warning `IONIC_STRENGTH_INFERRED` rate reported honestly; no feature silently defaulted |
| Replace V3 heuristics with N3, N5, N6, N8, N9, N12, N15, N17, N18, N19, N22–N25, N29, N33, N34 | ED-13 | CV-A macro-band MAE improves; 0–20 % band bias falls below +25 pp |
| Replace hard-coded confidences with resolver provenance (G-prov); Monte Carlo expectation instead of "fade to no exclusion" (G-unc) | GP-1, GP-3 | Predictions no longer shift systematically when an input is masked (masking test: mean Δ ≈ 0, interval widens) |

### Phase 3 — Condition-based routing (≈ 2–3 weeks)

| Item | IDs | Acceptance test |
|---|---|---|
| Implement routes R0, R1, R2, R3, R7 with per-route parameter vectors and modifier heads; soft softmax router | Part G | Per-route CV-A MAE ≤ the single-graph V3 on that route's rows; router weights are smooth (no jumps > 0.3 for 1 % input changes) |
| Add R5 (zwitterion) and R4 (sorption) | Part G | Tryptophan/glutamine bias within ±10 pp; hydrophobic-aromatic early-time rows improve |
| Add R6 (PFAS), trained on Tomsovic training references only | Part G, J.5 | PFAS unseen-reference MAE below the constant-median baseline |

### Phase 4 — Gating and uncertainty (≈ 1–2 weeks)

| Item | IDs | Acceptance test |
|---|---|---|
| Worst-feature OOD, fitted clash gate, monotone sign guard, extend upper-tail protection to V3 | GP-5, GP-6 | Conflict rows never worsen under coupling |
| Iterated (LM) or end-to-end differentiable modifier training | Part H.4 | High-band (80–100) MAE within 0.5 pp of base physics while low bands improve |
| Route × tier Mondrian conformal intervals; abstention gate; server returns intervals, not gate-labels | GP-4, Part H.3 | 80 % nominal interval has 75–85 % empirical coverage per route on CV-C |

### Phase 5 — Data expansion and promotion (≈ 4–6 weeks, overlaps Phases 2–4)

| Item | IDs | Acceptance test |
|---|---|---|
| Reference-conditions extraction; membrane registry; descriptors | Part J 2–4 | Complete-case count for the relaxed DSPM-DE set > 0 (target ≥ 40 % of rows) |
| Enable N1, N2, N4, N7, N10, N11, N13, N14, N16, N20 once data exist | Part F | CV-C (membrane-disjoint) MAE improves over Phase 3 |
| Promotion evaluation on the frozen external set | Part I.4 | All of P1–P7 pass |

### Quantitative targets

| Metric | Today (V3) | Phase 2 target | Phase 5 target |
|---|---:|---:|---:|
| CV-A overall MAE | 12.29 (single split) | ≤ 11.5 | ≤ 10.0 |
| 0–20 % band bias | +39.5 | ≤ +25 | ≤ +12 |
| NF MAE | 15.12 | ≤ 13.5 | ≤ 11.5 |
| CV-C (membrane-disjoint) MAE | not measured | measured | ≤ 13.0 |
| PFAS unseen-reference MAE vs constant median | legacy 10.58 vs 8.86 | measured for V3 | below the constant median |
| 80 % interval empirical coverage | 44 % (missing-parameter audit) | measured | 75–85 % |
| Handbook rejection-relevant equations live | 16 exact + ~21 simplified | +12 (N3, N5, N6, N8, N12, N15, N17, N18, N19, N22–N25) | +22 |

These targets are planning figures, not predictions; each must be checked against the Phase 1 re-baseline.

---

# PART L — CLAIMS CORRECTION REGISTER

| # | Where | Current claim | Suggested correction |
|---:|---|---|---|
| 1 | README:12, Master §1.3 | PFAS hybrid MAE 10.58, 85.76 % within ±20 | Add: "constant-median baseline 8.86 MAE, constant-mean 91.57 % within ±20; R² −0.54; the model does not beat a constant on this corpus. These are legacy-hybrid numbers; V3 has not been evaluated on PFAS." |
| 2 | README:124-126, Master §1.5, §21.8 | V3 12.29 vs legacy 10.55 → not promoted | Add: "The legacy model was trained on 251 of the 369 holdout rows. On the 42 rows unseen by both, V3 scores 18.97 vs legacy 22.21. The promotion comparison is being re-run on a common split." |
| 3 | Master :340 | "36 molecules absent from all fitting" | Restrict to V1–V3 rows of the table |
| 4 | Master :3913 | "The promotion gate is band-aware" | "The implemented gate compares aggregate MAE only; a band-aware rule is specified in the gap audit Part I.4" |
| 5 | Master :386 | "costs roughly 0.4 MAE on the low bands" | "Improves overall MAE by 0.4 vs the V2 residual, but costs 2.9–12.5 pp on the 0–80 % bands" |
| 6 | README:120, Master :386 | "runtime asserts no_additive_residual = true" | "has no additive residual path by construction (output = rerun physics); note that the physics includes a target-fitted per-membrane passage offset" |
| 7 | Master :2593 | "What the model actually learned to move" | "Sensitivity-derived training targets by parameter" |
| 8 | README:11 | "bias −0.15" | Add band biases (+39.5 … −7.0) |
| 9 | Master §11 | "production hybrid" | Add: "embeds uncalibrated default physics; physics output ≈ 100 % constant; behaves as an ML model with offset" |
| 10 | Master :344 | legacy physics 13.92 under a 369-row header | Move to its own row: "n = 1,501, of which 1,081 were calibration training rows" |
| 11 | Master :1701 | 14.1 / R² 0.172 | 16.99 / −0.037 (from `benchmark_perrow_results.csv`) or remove |
| 12 | Master :1917, `Hybrid_Rejection_Model.md:66-72` | 205-row variant 17.95 → 16.01 | Replace with the current 158-row artefact (29.29 → 12.76) or mark historical |
| 13 | `Engine_Equations_Calibrated.md:10` | val MAE 16.7 % | 15.12 (and fix the ED-1/ED-2 doc–code drift) |
| 14 | `Missing_Parameter_Inference.md:22` | "80 % interval" | "nominal 80 %, empirical coverage 44 % (n = 100)" |
| 15 | commit b9978ab message | "8.55 % MAE on unseen PFAS" | Do not cite; no artefact supports it |
| 16 | Master §12.7 | V1 metrics | Mark unverifiable (artefacts overwritten), or re-run and store |
| 17 | Master §17 | "5 of 16 compounds overlap training" | "for the legacy model; for V3's training set 6 of 12 unique molecules overlap" |
| 18 | [server.py](../src/server.py) | gate > 0.8 → "high confidence" | Label from conformal interval width |

---

# APPENDIX

## Appendix 1 — Traceability of every quantitative statement

| Statement family | Primary artefact(s) |
|---|---|
| Equation coverage counts (119 / 25 / 25 / 6 / 63; 16 live) | `docs/references/Membrane_Equations_Comprehensive.txt` vs `src/*.py` (Part B, file:line in-table) |
| SKK and CP defects | [simulate_removal.py:1173-1183](../src/simulate_removal.py) |
| V3 heuristics and literal counts | [gated_hybrid_simulator.py:218-623](../src/gated_hybrid_simulator.py) |
| Data coverage, derived columns, identity/unit errors | `data/Nature paper.xlsx` (RDKit/pandas audit) |
| Resolver ionic strength from feed concentration | [parameter_resolution.py:199-206](../src/parameter_resolution.py) |
| V3 metrics, bands, strata | `results/coupled_gated_holdout_predictions.csv`, `results/coupled_gated_hybrid_results.json` |
| Legacy contamination (251 / 327 / 42 rows) | `results/hybrid_training_results.json` split reconstructed with `scripts/train_hybrid_residual.py` logic (seeds 42/43) |
| Legacy physics ≈ constant | `results/hybrid_holdout_predictions.csv` (`Physics` mean 99.957) |
| PFAS baselines and R² | `results/pfas_external_predictions.csv` (uncensored rows, n = 2,170) |
| Gate activation statistics | `results/independent_gated_failure_trace.json` |
| Promotion rule | [train_coupled_gated_hybrid.py:349-354](../scripts/train_coupled_gated_hybrid.py) |
| Modifier-target derivation | [train_coupled_gated_hybrid.py:47-87](../scripts/train_coupled_gated_hybrid.py) |
| V3 input wiring | [train_independent_gated_hybrid.py:97-123](../scripts/train_independent_gated_hybrid.py) |

## Appendix 2 — Glossary

| Term | Meaning |
|---|---|
| λ | solute-to-pore radius ratio r_s/r_p |
| ξ | Debye length over pore radius |
| σ (reflection) | Staverman reflection coefficient |
| DSPM-DE | Donnan–Steric Pore Model with Dielectric Exclusion |
| ENP | extended Nernst–Planck equation |
| SKK | Spiegler–Kedem–Katchalsky rejection equation |
| CP | concentration polarization |
| IEP | isoelectric point of the membrane surface |
| LSER | linear solvation energy relationship (Abraham descriptors E, S, A, B, V) |
| Mondrian conformal | conformal prediction calibrated separately within each stratum |
| Tier T0–T3 | input-completeness tier from resolver provenance |
| pp | percentage points of rejection |

## Appendix 3 — What this audit did not do

- It did not retrain any model; all numbers come from saved artefacts. The re-baseline in Part I.1 is required to confirm EV-1's reversal on a common split.
- It did not look up the literature values proposed for the membrane registry; the registry template shows the shape only.
- Equation forms in Part F are standard literature forms written from domain knowledge; each should be checked against its primary reference when implemented.
