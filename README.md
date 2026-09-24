# HeatDraft

**Automated contaminant removal-rate prediction for nanofiltration and reverse-osmosis membranes.**

A hybrid physics–machine-learning framework in which learning may act *only* through named,
bounded, auditable physical parameters. Four complete architectures were built and three were
abandoned; the failures are documented as carefully as the results.

| | |
|---|---|
| **Internal holdout** | 369 molecule-disjoint rows · coupled V3 MAE **12.29 pp** · bias **−0.15** |
| **External PFAS corpus** | 2,170 uncensored rows · hybrid MAE **10.58 pp** · 85.76% within ±20 pp |
| **Promotion decision** | **FALSE** — architecture accepted, model not promoted to production |

---

## Start here

| Deliverable | Path |
|---|---|
| **Master technical report** (complete, 4,200+ lines) | [`docs/HeatDraft_Master_Technical_Report.md`](docs/HeatDraft_Master_Technical_Report.md) |
| **Thesis presentation — plain-language story** (34 slides, problems → solutions, speaker notes) | `output/HeatDraft_Thesis_Story_Deck.pptx` · build: [`scripts/build_thesis_deck_v2.py`](scripts/build_thesis_deck_v2.py) |
| Thesis presentation — technical (41 slides) | `output/HeatDraft_Thesis_Master_Deck.pptx` |
| Deck build script (reproducible) | [`scripts/build_thesis_deck.py`](scripts/build_thesis_deck.py) |

The master report is self-contained: every quantitative claim in it is traceable to a named
artifact under `results/`, `models/` or `docs/`.

---

## Repository structure

```
README.md               Entry point (this file)
app/                    Web dashboard — HTML/CSS/JS plus embedded reference dataset
archive/                Superseded experiments and disposable scratch
  legacy_deck_build/      Previous deck toolchain (codex-pptx, codex-finalizer)
  scratch/                Test documents and intermediate render helpers
data/                   Nature paper.xlsx — the primary 1,501-row source workbook
datasets/
  external/               PFAS corpus (Tomsovic et al. 2026), PubChem SMILES cache
  radjenovic_2008_watres.csv
docs/                   Technical documentation
  applications/           PhD application narrative and response documents
  references/             External papers, equation handbooks, source PDFs
models/                 Trained artifacts and calibrated parameter sets
output/
  assets/                 Generated deck charts (rebuilt by build_thesis_deck.py)
  pdf/                    Rendered validation reports
  *.pptx                  Presentation decks
results/                Metrics JSON, per-row prediction CSVs, failure traces
scripts/                Training, calibration, benchmarking, testing, tooling
src/                    Runtime library
tmp/                    Disposable browser/render cache — gitignored, safe to delete
visualizations/         Diagnostic plots from the ML pipeline
```

---

## Documentation map

### Core technical documents (`docs/`)

| Document | Scope |
|---|---|
| `HeatDraft_Master_Technical_Report.md` | Consolidated end-to-end report — **read this first** |
| `HeatDraft_Next_Phase_Work_Plan.md` | Next-phase targets and task-by-task work procedure (file, code, test, pass/fail); verified starter code in `docs/next_phase_code/` |
| `HeatDraft_Study_Guide.md` | Study guide: science and ML primers, line-by-line code walkthroughs, results, audit findings with runnable snippets, self-test Q&A |
| `HeatDraft_Gap_Audit_and_Improvement_Roadmap.md` | Gap audit: equation coverage (119-entry handbook vs code), data availability, evidence/claims re-verification, and the roadmap for new equations, condition-based routing and gating |
| `Equation_Error_Flow_and_Gated_Refinement.md` | The failure autopsy; gate taxonomy; required guards |
| `Independent_Gated_Hybrid_Simulator.md` | V1 gated architecture, calibration, results, failures |
| `Independent_Gated_Hybrid_V2_Parameter_Wiring.md` | V2 parameter routing, clash and consensus gates |
| `Coupled_Physics_Hybrid_V3.md` | V3 coupled architecture and diagnostics |
| `Engine_Equations_Calibrated.md` | Complete legacy equation sheet, in evaluation order |
| `Membrane_Equations_Comprehensive_Flows.md` | Theory handbook: 12 equation chains, 4 hubs, 7 feedback loops |
| `External_Dataset_Validation.md` | PFAS corpus validation |
| `Hybrid_Rejection_Model.md` | Situation-aware residual hybrid |
| `Missing_Parameter_Inference.md` | Parameter-resolution policies and inverse calibration |
| `Empirical_Conditions.md` | Bounded empirical-condition subsystem |
| `HeatDraft_Comprehensive_Report.md` | ML pipeline architecture (Parts 1–4 consolidated) |
| `Part_{1,2,3,4}_Detailed.md` | Original ML pipeline write-ups (superseded) |

### Runtime source (`src/`)

| File | Lines | Role |
|---|---:|---|
| `simulate_removal.py` | 1,898 | `OmniMembraneSimulator` — first-principles engine (RO/NF/MD/PRO/ED) |
| `heatdraft_pipeline.py` | 1,247 | Data pipeline, RDKit/PubChem/XGBoost imputation, `TabularAttentionNet` |
| `gated_hybrid_simulator.py` | 897 | `GatedTransportSimulator`, `IndependentGatedHybrid`, `CoupledPhysicsHybrid` |
| `hybrid_rejection.py` | 419 | `HybridRejectionPredictor` — situation-aware residual hybrid |
| `parameter_resolution.py` | 299 | Provenance and confidence machinery |
| `server.py` | 232 | Flask inference API |
| `inverse_calibration.py` | 194 | `BoundedInverseCalibrator` — the only target-aware component |

---

## Reproducing the results

```powershell
$env:PYTHONPATH='F:\heatdraft local\src;F:\heatdraft local\scripts'
```

| Task | Command |
|---|---|
| Data-quality audit | `python scripts\deep_data_quality_audit.py` |
| Equation failure trace | `python scripts\trace_equation_failures.py` |
| Physics calibration | `python scripts\calibrate.py` |
| Residual hybrid training | `python scripts\train_hybrid_residual.py` |
| Gated hybrid V1/V2 | `python scripts\train_independent_gated_hybrid.py` |
| Coupled hybrid V3 | `python scripts\train_coupled_gated_hybrid.py` |
| External PFAS benchmark | `python scripts\benchmark_pfas_external.py` |
| Serve the application | `python src\server.py` → http://127.0.0.1:5000 |
| Rebuild the thesis deck | `python scripts\build_thesis_deck.py` |

**Environment:** Python 3.14 · RDKit, scikit-learn, XGBoost, PyTorch, Optuna, pandas, NumPy,
SciPy, matplotlib, Flask, Flask-CORS, joblib, python-pptx.

---

## What this project actually establishes

**Accepted.** An architecture in which machine learning predicts bounded log-scale modifiers for
13 *named* physical parameters, gated by domain, completeness, mechanism-clash and structure
confidence, after which the complete equation graph is rerun. The runtime asserts
`no_additive_residual = true`: there is no path from ML to the output that does not travel
through a named physical mechanism.

**Not established.** Statistical promotion. Coupled V3 records 12.29 MAE against the saved legacy
hybrid's 10.55 internally, and 14.12 against 13.37 on the 16-row external check. Two hard
promotion criteria fail, so the decision is **false** and is not revisited by re-weighting
metrics until it passes.

**Binding constraints for future work.** Membrane-specific state, zwitterionic and multi-site
charge representation, molecular orientation, and the absence of membrane-disjoint validation.

See §22 of the master report for all twenty-four recorded limitations, stated without softening.
