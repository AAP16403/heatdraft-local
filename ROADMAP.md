# HeatDraft v2 — Living Roadmap

**Goal:** Build a true sequential, condition-routed first-principles NF/RO transport engine in PyTorch where ML strictly fine-tunes *only* named, physically bounded empirical constitutive closures (`NO_ADDITIVE_RESIDUAL = True`).

**Single Source of Truth for Equations:** [`EQUATION_SEQUENCE.md`](EQUATION_SEQUENCE.md)
**Exhaustive Problem Audit (`294` Issues):** [`PROBLEMS_AUDIT.md`](PROBLEMS_AUDIT.md)
**HTML pages:** [`reports/index.html`](reports/index.html) (plain language), [`reports/technical/index.html`](reports/technical/index.html) (development reports)
**Legacy Reference (read-only):** `legacy/` (git tag `v1-legacy-archive`), `docs/`, `heatdraft-next-phase/`

---

## Status Tracker

| Milestone | Status | Honest Summary / Clean Post-Audit Disk-Verified Results |
|---|---|---|
| **M0 — Equation Sequence, Archive & Scaffold** | ✅ Done | `EQUATION_SEQUENCE.md` frozen; v1 tagged `v1-legacy-archive` & moved to `legacy/`; clean `heatdraft/` + `tests/` scaffold + frozen PFAS/Nature SHA-256 manifests |
| **M1 — Clean Data & Membrane Registry** | ✅ Repaired & Verified | Repaired all 11 SMILES, ChemAxon projection radii (`2×` radius bug fixed), Hayduk–Laudie `0.12 nm` floor, LeBas ring increment (`-15.0`), salt-strip order, `PFBSAm` partial charge, `NO3-`/`ClO4-` labels, divalent cation units, Zenodo conc (`10⁶×`), missing registry membranes (`Desal-5 DK`, `DL`), and duplicate LOMO membrane canonicalization |
| **M2 — Pure Sequential Physics Engine (No ML)** | ✅ Clean Re-Run | `runs/m2_pure_physics/metrics.json`: Untuned Pure Physics (0 ML) jumped to **Nature LOMO `13.96 pp / R² +0.321`**, **Molecule & Reference CV `14.69 pp / R² +0.285`** after speciation, Davies sign, cross-flow `u`, hard-masked router, and `r⁴` Hagen–Poiseuille PSD fixes |
| **M3 — Global Bounded ML Closures (`v2.0`)** | ✅ Clean Re-Run | `runs/m3_ml_closures/metrics.json`: Molecule `14.30 / R² +0.271`, LOMO `13.81 / R² +0.332` |
| **M4 — Frozen PFAS Eval, Conformal & CLI** | ✅ Clean Re-Run | `runs/m4_final/{model.pt, metrics.json}`: Truly PFAS-free Nature training (`133` PFAS rows excluded, `409` missing-pH/T3 PFAS rows abstained to `R0`), `1,801` scored PFAS rows: Pure Physics `10.12 pp`, M4 ML `11.05 pp`, exact 80% split conformal `85.23%` coverage (`±17.16 pp`) |
| **M5 — Open Corpus + Strict Academic Gating** | ✅ Clean Re-Run | `runs/m5_new_datasets_eval/metrics.json`: Single_salt (`644`) `15.81 pp` vs Oracle `17.88`; ES&T Ions (`941`) `23.53` vs Oracle `24.84`; Zenodo (`120`) `15.10` vs Oracle `15.57`; ES&T Unseen 60 (`575`) `17.23` vs Oracle `10.36`. Unified `engine.py` & `gating/` (`0` crashes, exact `INTERVAL_BOUNDED`) |
| **M6 / M6b / M6c — Zone Physics, OOF Calibration & 5-Band Forensics (`v2.1/v2.2`)** | ✅ Clean Re-Run | `runs/m6_zone_experiments/`: Molecule `13.43 (+0.364)`, LOMO `13.86 (+0.327)`, Reference `14.26 (+0.329)` (all strictly leak-free OOF calibrators, exact 80% split conformal `83.9%`, `ρ(r_p)=0.902`, `0.00 pp` interior pH/I inversions) |
| **M7 — Ion Partial Dehydration + Single-Salt Mix (`v2.3`)** | ✅ Clean Re-Run | `runs/m7_zonal_mix_v23/metrics.json`: 3-seed physics ensemble reaches Molecule `13.11 (+0.423)`, LOMO `13.29 (+0.415)`, Reference `14.33 (+0.349)`, Unseen-Ref Ions `15.65 (+0.391)` with OOF ZPC (beating Fair XGBoost `16.39`), `ρ(r_p)=0.9965` |
| **M8 — Fair Apples-to-Apples 5-Band Recovery** | ✅ Clean Re-Run | `runs/m8_5band_recovery/metrics.json`: Identical `4,668`-row split across all models. Exposed MLP closure trade-offs (2× `r_p` shrinkage in `g0.50`, Ions↔PFAS `γ` trade-off) that motivated M9 v2.4 |
| **Pre-M9 — Forensic Audit Remediation (Waves 1–4)** | ✅ **Complete & Verified** | All 4 Waves complete, all M2–M8 JSONs & checkpoints cleanly regenerated (strict RFC-8259 JSON, zero `NaN`s), all 8 HTML reports rebuilt, `132/132` pytest green (`0` warnings) |
| **M9 — HeatDraft v2.4 Coupled Autograd-Sensitivity Tree Closures** | ✅ **Done & Verified** | `heatdraft/closures/coupled_tree_closures.py` + `runs/m9_coupled_tree_v24/metrics.json` (`NO_ADDITIVE_RESIDUAL = True`): Ports V3's best ideas (tree closures on exact PyTorch-autograd sensitivities `∂R/∂δ`, OOD confidence coupling gate `G_couple`, fold-safe Empirical-Bayes membrane priors, dedicated PFAS channel with `gamma_pfas <= 0.10`) directly into `SequentialMembraneEngine`. MAE / Macro-5 MAE: LOMO `13.28 / 18.62 pp`, Paper-Disjoint Reference CV `13.39 / 20.45 pp`, Molecule `12.63 pp`, Ions `17.78 pp` (`γ=0.70`). Paired re-analysis (2026-12-23): the lead on LOMO and Reference CV is not statistically resolved, additive trees are better on Molecule CV, and PFAS error varies between `9.2` and `17.4 pp` over five seeds |
| **M10 — Next-Phase Fundamental Membrane Physics (`P-001`–`P-012`)** | ⬜ Next | Mechanistic physics upgrades to close the remaining gap on seen-membrane Molecule CV (`12.63` vs XGB `11.34`) & Unseen-Ref Ions (`17.78` vs RF `14.21`): (1) coupled multicomponent ENP salt transport & negative rejection (`P-001`); (2) coupon-anchored $r_p(A, R_{\text{NaCl}})$ (`P-002`); (3) Stern anion adsorption & pore-swelling physics (`P-003`, `P-004`); (4) mechanistic neutral partitioning + DOC fouling / module recovery (`P-005`–`P-012`) |

---

## Non-Negotiable Ground Rules
1. **No additive residual** — `NO_ADDITIVE_RESIDUAL = True` enforced at runtime across every version (v2.0–v2.4).
2. **Strict apples-to-apples comparisons** — every baseline (`Pure Physics`, `XGBoost`, `Random Forest`, `MLP`, `Unconstrained Hybrid`) MUST receive the exact same training rows, features, and folds.
3. **Report all 5 equal 20% removal bands** (`0–20%`, `20–40%`, `40–60%`, `60–80%`, `80–100%`) plus **Macro-5-Band MAE**, overall MAE, and $R^2$ — never hide `0–40%` failures behind an `80–100%`-dominated average.
4. **Zero silent guessing of missing inputs** — `heatdraft/gating/` propagates physical intervals whenever required inputs (`I`, `u`, `T`) are unmeasured.
5. **Brutal honesty** — state both wins AND remaining gaps plainly without softening.

---

## Milestone Log
- **2026-11-29 (M0–M7):** Revamped v1 cleanly from scratch on `v2-revamp`; built Stages 1–8 differentiable SI physics engine, 7-zone closures, open-corpus loaders, strict academic gating, OOF calibrators, and 3-seed physics ensemble.
- **2026-11-30 (M8 + Exhaustive Forensic Audit):** Audited all `51/51` Python files, `7` corpora, `9` run JSONs, `4` checkpoints, and `8` HTML reports ([`PROBLEMS_AUDIT.md`](PROBLEMS_AUDIT.md)), documenting `294` distinct issues across 11 dimensions.
- **2026-12-01 (Waves 1–4 + Clean M2–M8 Re-Runs + M9 HeatDraft v2.4):** Completed all 4 Pre-M9 Remediation Waves, cleanly re-ran M2–M8, audited legacy Coupled Physics–ML Hybrid V3 archives, designed & iteratively refined **HeatDraft v2.4 (`CoupledAutogradTreeEngine`)** across 3 empirical iterations (v2.4 → v2.4.1 → v2.4.2 → v2.4.3), verified `132/132` pytest green (`0` warnings), and rebuilt all 8 HTML reports from clean M2–M9 JSON artifacts.
- **2026-12-23 (M9c paired re-analysis + thesis paper):** Stored row-level predictions for all M9/M9b comparisons, added ablations, five-seed refits, an additive-tree comparator, membrane-ranking and reliability tests, and rewrote the paper. Claims in the paper take precedence over earlier summaries; corrections are listed in `README.md`.
- **2026-12-25 (M10, final benchmark of the thesis paper):** Repeated all comparisons with five seeds after correcting the sulfonamide speciation, category labels, nine structures, one feed concentration and the PFAS strength. Added a matched additive model, tuned comparators, a sensitivity study and data-sheet ranking rules. Correcting parameters shows no resolved gain in average error over correcting the output. The `M10` physics targets in the table above remain open under their `P-` numbers.
