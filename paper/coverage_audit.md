# Legacy and archived work: what the paper uses

Checked 2026-12-23. Every legacy, archived and unused item in the repository has a row below. Two defects found during
this check (shared publications and wrong structures in the training pool of test 4) were corrected and the test was
repeated; see Sections 4.2, 4.3 and 6.6 of the paper and `heatdraft/training/run_m9d_clean_transfer.py`. The attempt to
recalibrate the output is now in Section 5, and the abstention count in Section 4.4.

"Lineage" and "goals" refer to working notes of the same audit; their content is in Section 5 of the paper.

## Part 1. Status of every item

| Item or group | What it is | Status in paper | Reason or recommendation |
|---|---|---|---|
| `archive/train_small_set.py` | BW30-only random split, then the same model on NF270 | not used | Illustration of split dependence; verified. Optional insert (item 6). |
| `archive/hybrid_training_results_scrubbed.json` | Another run of the legacy residual hybrid on the same 158-row split (physics 29.27, hybrid 13.56; external 16 rows 15.79 / 12.80) | stage in Table 5 (12.8 version) | Superseded run on the target-scrubbed data. Omit. |
| `archive/legacy_deck_build/codex-finalizer/` v3-v8 pptx, inspect and validation files (scope, landscape, gated-equations variants) | Drafts of the 12-slide thesis deck: scope, literature landscape, design rules | not used | Same content as v10. No new result. Omit. |
| same, `thesis_v9*`, `thesis_complete_v10*` | Final drafts of that deck (V3 results) | stage in Table 5 | Covered by goals.md and lineage. The deck cites NF-10K, Dykstra 2022, Abuhabib 2026, which the paper does not cite; not needed for the paper's claims. |
| `archive/legacy_deck_build/codex-pptx/` `.mjs`, `equations/*.svg`, `slide-*.png` | Deck build scripts and renders (scripts sampled; all 12 slides viewed) | not used | Tooling. Omit. |
| `archive/scratch/` (`columns.json`, `assemble_portable_artifact.mjs`, `test_*math.docx`) | Column list, packaging script, equation rendering tests (both opened: formula rendering tests) | not used | Trivial. |
| `docs/Part_1..4_Detailed.md` | Narrative of the TabularAttentionNet pipeline, imputation, KNN dashboard, "76%" | Section 5 covers only later stages; this one has no row in Table 5 | No reproducible metric; test rows likely used in tuning (lineage G1). Omit. |
| `docs/HeatDraft_Study_Guide.md` | Teaching guide to V3 and legacy engines, audit findings | Section 5 | Nothing beyond lineage. Omit. |
| `docs/HeatDraft_Gated_Equation_Chains.md` | Gate-by-gate inventory and design routes R0-R7; code/doc disagreements | Sections 2.7, 5 | Design document for superseded engines. Its abstention tiers were later partly built (item 4). |
| `docs/HeatDraft_Equation_Value_and_Range_Reference.md` | Value, source and range of every old constant | superseded by Table 2, S2, S3 | Omit. |
| `docs/Membrane_Equations_Comprehensive_Flows.md` | Generic membrane handbook relations (fouling, module, MD, ED) | scope excludes | Omit. |
| `docs/Engine_Equations_Calibrated.md` | 24-parameter legacy equation sheet | Section 5 (first engine) | Superseded. |
| `docs/Empirical_Conditions.md` | Bounded empirical constants; legacy 13.92 / 14.1 / 15.2 | Section 5 | 13.92 already in Table 5. |
| `docs/references/*` | Membrane handbook (PDF, txt), PFAS reader report JSON, Petsagkourakis 2020 (reinforcement learning for bioprocesses; opened: unrelated to membranes) | not used | Background or unrelated. |
| `docs/next_phase_code/*` | Pure transport functions, evaluation helpers (cluster bootstrap, per-stratum conformal), assertion script | ideas realised in 4.5, 6.7 | No result. Omit. |
| Other `docs/*` (master report, gap audit, work plan, V1/V2/V3 notes, external validation, comprehensive report, missing-parameter note, applications) | Covered by lineage/goals | Section 5 | Not redone. |
| `legacy/src` | First engine, residual hybrid, gated simulator, TabularAttention pipeline, parameter inference, inverse calibration, Flask server | Section 5, Table 5 | Covered. |
| `legacy/scripts` | Calibration, training, benchmark, audit and deck-building scripts | Section 5 | No result beyond `legacy/results`. |
| `legacy/app`, `legacy/report_queries.sql` | Web dashboard with KNN lookup; SQL behind the PFAS report | not used | Delivery layer. Omit. |
| `legacy/models/calibrated_params*.json`, `parameter_priors.json`, `*.joblib` | Seven snapshots of the legacy fitted constants (values differ widely, e.g. `pore_scale` 0.84-1.06, `eps_pore` 30.6-74.5); per-membrane/compound priors built from the primary workbook; saved models (all four loaded: the coupled model adjusts 13 parameters, as in Table 5; calibration had reduced its solution-diffusion scale to 0.0003) | not used | The spread supports the equifinality remark already in 3.2 but the snapshots are not controlled experiments. Omit. |
| `legacy/results` not in lineage: `simulation_error_categories.json`, `.db` | Error of the first engine by band, charge, size (0-20% MAE 38.4) | Section 5 (13.9) | Superseded. |
| `equation_failure_trace.json` | 34 failed rows (same as rows CSV) | Section 5 | Covered. |
| `condition_aware_contradictions.csv` | The single condition-matched contradiction (acetic acid, ES20, 30.0 vs 78.2) | 7.3 treats disagreement with its own analysis | Superseded and probably a wrong structure (lineage B7). Omit. |
| `molecule_anomaly_report.md` | 19 molecules behind the 34 failures, chloroform worst | not used | Specific to superseded hybrid. Omit. |
| `independent_gated_*` (compound summary, external, failure trace), `merged_hybrid_*`, `coupled_gated_external`, `hybrid_external`, `missing_parameter_simulation_detailed.json` | Per-row and per-compound outputs of V1-V3 and merged variants, 16-row external set | Table 5 | Covered. |
| `legacy/visualizations` | Exploratory plots and statistics of the old pipeline (all six viewed: distributions, correlations, clusters; they show the two diffusivity groups and the skew toward high rejection described in Section 4) | not used | Omit. |
| `heatdraft-next-phase/next_phase/`, `simulation/` | Equation library with unit tests; MATLAB ENP study | ENP in Section 5; library has no data metric | Covered by lineage. |
| `heatdraft-next-phase/` other differences | Line-ending or path differences in src, scripts, docs, archive. `independent_gated_hybrid_results.json` and `merged_hybrid_results.json` parse to identical content (closes lineage E) | n/a | Nothing new. |
| `output/pdf` equation reference and PFAS validation report; `output/assets`; decks | Rendered docs; PFAS report of the legacy hybrid (10.58 vs physics 10.70) | Table 5 (10.6 vs constant 8.9) | Covered (lineage G3b). |
| `tmp/pdfs` text reports, packages, chrome profiles; `tmp/*.png`, `tmp/viva_slides` | Text of the same PFAS report; render checks of an earlier manuscript (contact sheets viewed for the current paper; older previews show the same PFAS report) | not used | Scratch. Omit. |
| `runs/m2` | Reference 14.69; global refit 14.88 | 6.1, Section 5, Fig. 9 | Covered. |
| `runs/m3`, `m7`, `m8` | Neural closures, seed ensemble, band weighting; physical audits | Section 5, Fig. 9 | Covered. M8 also shrank SW30HR pore radius to 0.54 of registry; same lesson as NF270. |
| `runs/m4` | PFAS-free fit scored on 1,801 PFAS rows; 409 abstentions; conformal coverage 85.2% | partly (4.4 gives 310 and 99) | Metrics superseded. Abstention total is item 4. |
| `runs/m5` | External scoring of an early model, incl. Wang compilation and 575 "unseen molecules" | not used | Superseded, and the Wang numbers are distorted by wrong structures (item 2). Do NOT quote. |
| `runs/m6` (m6, m6b, m6c) | Class-wise parameters; post-hoc output recalibration; 20-point-band monotone maps; monotonicity audit | recalibration not mentioned | Item 3. |
| `runs/m9`, `m9b` | Final benchmark; per-class conformal half-widths; coupling-gate and monotonicity audits; train-pool (in-sample) scores | 6, S6 | Item 5. Coupling-gate means (0.81-0.92) and in-sample scores: omit. |
| `datasets/open_corpus` used | Wang (figshare 25431100), Jeong ions (22272254), Surlan (zenodo 17732831), OMD, loose NF, TFN, OMD SRNF aqueous | Table 4, 4.3 | Wang has no held-out result of its own (item 7). |
| `datasets/open_corpus` not used | EPMC ion-separation supplement (PDF and images), HKU (provenance file only), negative-rejection source data, dynamic-PFAS repo (README only), forward-osmosis ML tables, PIML-HMP repo, organic-solvent NF (ignaczgerg), duplicate ion workbook (nohyeong), NatWater figure data, Sea4Value moving-lab NF, phenolics wastewater NF270; four empty folders (est2026 PFAS, gonf, nf_dl, pa_nf_bo) | not used | No reason is recorded in CATALOG.md. From the content: different process or solvent, no per-observation rejection table, duplicates, or nothing downloaded. No paper change needed. |
| `datasets/external` | NF-10K repo (no measured rows), Jeong PFAS archive (workbook absent): reasons recorded in README | not used | Fine. |
| `datasets/radjenovic_2008_watres.csv` | 16-row external set used by legacy versions | not used | The final model was never run on it; 16 rows, constant median 13.1 matched every old model. Omit. |
| branches `main`, `docs/audit-deck-guide-plan`, `next-phase-engine` | Ancestors of `v2-revamp` (0 unique commits) | n/a | Files were moved to `legacy/`/`archive/`; nothing absent apart from caches and browser-profile junk in history. |
