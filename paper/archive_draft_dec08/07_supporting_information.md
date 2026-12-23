# Supporting information

## S1. Model parameters and archived evaluation

The 19 closure coordinates and their order, bounds, step allowances and masks are defined in &code&heatdraft/closures/coupled_tree_closures.py&code&. The 0.45 configuration is followed across the main comparisons. The unweighted configuration is reported separately where available. The protocol in Section 3 describes the associated changes to internal model selection.

**Table S1.** Rejection-band MAE (pp) and pooled out-of-fold $R^2$ on the trace organic contaminant benchmark. The band counts apply to all models in each protocol.

| Held-out group | Model | <20% | 20–<40% | 40–<60% | 60–<80% | 80–100% | $R^2$ |
|---|---|---:|---:|---:|---:|---:|---:|
| Membrane | Observations | 90 | 84 | 93 | 172 | 909 | — |
| Membrane | Reference transport | 33.91 | 33.32 | 21.06 | 18.69 | 8.57 | 0.321 |
| Membrane | HeatDraft (γ = 0.45) | 25.81 | 22.72 | 17.63 | 16.93 | 10.03 | 0.419 |
| Membrane | HeatDraft (γ = 0) | 27.40 | 24.07 | 18.09 | 17.24 | 9.66 | 0.415 |
| Membrane | XGBoost | 30.93 | 24.86 | 17.46 | 11.46 | 13.04 | 0.432 |
| Membrane | Band-weighted XGBoost | 30.05 | 24.40 | 16.06 | 10.96 | 12.26 | 0.467 |
| Membrane | Random forest | 34.15 | 27.00 | 16.35 | 10.51 | 12.21 | 0.467 |
| Membrane | Additive residual | 32.03 | 26.53 | 17.24 | 14.33 | 10.18 | 0.439 |
| Study | Observations | 107 | 99 | 115 | 202 | 978 | — |
| Study | Reference transport | 34.65 | 33.79 | 21.64 | 19.22 | 8.83 | 0.285 |
| Study | HeatDraft (γ = 0.45) | 30.29 | 26.42 | 17.65 | 18.27 | 9.08 | 0.381 |
| Study | HeatDraft (γ = 0) | 31.46 | 26.71 | 17.52 | 17.93 | 8.64 | 0.389 |
| Study | XGBoost | 39.93 | 28.56 | 18.71 | 13.89 | 11.33 | 0.366 |
| Study | Band-weighted XGBoost | 38.03 | 27.61 | 16.78 | 13.97 | 12.75 | 0.350 |
| Study | Random forest | 41.54 | 27.40 | 16.25 | 12.75 | 11.35 | 0.402 |
| Study | Additive residual | 37.95 | 28.21 | 17.26 | 15.44 | 10.41 | 0.366 |
| Molecule | Observations | 107 | 99 | 115 | 202 | 978 | — |
| Molecule | Reference transport | 34.65 | 33.79 | 21.64 | 19.22 | 8.83 | 0.285 |
| Molecule | HeatDraft (γ = 0.45) | 26.31 | 23.32 | 17.41 | 17.18 | 8.99 | 0.473 |
| Molecule | HeatDraft (γ = 0) | 28.20 | 25.81 | 17.81 | 16.40 | 8.21 | 0.485 |
| Molecule | XGBoost | 28.91 | 23.29 | 16.52 | 10.93 | 7.69 | 0.605 |
| Molecule | Band-weighted XGBoost | 27.16 | 20.68 | 14.00 | 11.91 | 9.10 | 0.605 |
| Molecule | Random forest | 33.54 | 24.75 | 16.13 | 11.28 | 8.28 | 0.560 |
| Molecule | Additive residual | 35.78 | 27.67 | 17.54 | 13.14 | 7.52 | 0.489 |

## S2. Transport sweeps and interval coverage

![Simulated pH, ionic strength and pressure sweeps, with registry and fitted pore radii](figures/fig4_physical_verification.png)

**Figure S1.** HeatDraft ($\gamma=0.45$) predictions on a bromoacetic acid–NF270 template after base and expanded training. The pH sweep uses 10 mM ionic strength and the membrane charge model in place of measured zeta potential. The ionic-strength and pressure sweeps use pH 7. The pressure sweep uses 10 mM ionic strength and recomputes water flux. Panel d compares the model radii at 10 bar with the registry values supplied to the model for the 12 membranes. The dashed line shows equality.

![Empirical coverage and mean half-width of nominal 80% prediction intervals](figures/fig5_multicorpus_and_conformal.png)

**Figure S2.** Empirical coverage and mean half-width of nominal 80% residual intervals for the separately fitted calibration models. The external workbook estimates retain the coded nondetections and feed input described in Section 3.1.

**Table S2.** Band counts and empirical interval performance on the scored transfer sets. The received PFAS holdout included 744 records, of which 645 were eligible for scoring.

| Holdout | <20% | 20–<40% | 40–<60% | 60–<80% | 80–100% | Base coverage / half-width (% / pp) | Expanded coverage / half-width (% / pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixed ions | 27 | 27 | 40 | 63 | 196 | 76.8 / 23.83 | 73.7 / 21.70 |
| PFAS | 0 | 3 | 37 | 64 | 541 | 76.1 / 18.94 | 61.6 / 13.98 |
| External workbook | 6 | 1 | 14 | 18 | 81 | 62.5 / 18.31 | 61.7 / 16.75 |

The external workbook sensitivity estimate in Section 4.3 is an arithmetic calculation from archived results. It recomputes the count-weighted MAE over the four bands that remain after excluding the six pH-10 records coded as zero. Because the underlying band MAEs were rounded in the archive, the recomputed values are approximate.

## S3. Data and execution record

The primary compilation is `data/Nature paper.xlsx`. Its SHA-256 is `26366f0adf578018c3794b77f14f06c3cf2b36bb2b1f41a740444133856da749`. Dataset links are provided in the references and local source details are listed in `datasets/external/README.md` and `datasets/open_corpus/CATALOG.md`.

The tables and figures use these archived metric files. Hashes are SHA-256.

- `runs/m9_coupled_tree_v24/metrics.json` — `bd8e5019231184de2c4892488ee7d5bc831e4fb81ee880021d0669febacb9cb7`
- `runs/m9b_expanded_corpus_v24/metrics.json` — `ff9223c54e5b623f7078973d67d32b1c84a5b7fb08acc22ab6af3d0ea22b5abe`

From the repository root, regenerate figures with the project dependencies and Matplotlib installed. This step reads the input workbooks and saved metrics.

```shell
python -X utf8 -m paper.generate_figures
```

The commands below launch the archived experiment configurations and write metrics to their respective run directories. Preserve the archived files before running them into the same directories.

```shell
python -X utf8 -m heatdraft.training.run_m9_coupled_tree_v24
python -X utf8 -m heatdraft.training.run_m9b_expanded_corpus_v24
```

## S4. Fitted coordinates

**Table S3.** The 19 raw fitting coordinates in implementation order. The allowance is the baseline value of $a_{ij}$ before applying observation-specific mechanism masks.

| Coordinate | Physical use | $L_j$ | Allowance |
|---|---|---:|---:|
| `d_log_rp` | Uncompacted radius | 0.42 | 0.35 |
| `d_log_sigma` | Pore-size spread | 0.35 | 0.30 |
| `d_log_p_defect` | Common defect passage | 1.10 | 0.40 |
| `d_log_rsol_nf` | NF and zwitterion size | 0.65 | 0.78 |
| `d_log_rsol_ion` | Ion size | 1.05 | 0.98 |
| `d_log_rsol_pfas` | PFAS size | 0.65 | 0.75 |
| `d_log_chg_co` | Co-ion charge | 1.55 | 0.85 |
| `d_log_chg_ci` | Counter-ion charge | 1.55 | 0.85 |
| `d_log_beta_ci` | Counter-ion exit factor | 1.40 | 0.85 |
| `d_log_eps_ion` | Ion and zwitterion dielectric | 0.92 | 0.88 |
| `d_log_chg_pfas` | PFAS charge | 1.55 | 0.80 |
| `d_log_eps_pfas` | PFAS dielectric | 0.92 | 0.80 |
| `d_log10_km` | RO partition shift | 2.00 | 0.88 |
| `d_log_dm` | RO diffusivity | 2.00 | 0.82 |
| `d_log_phi_nf` | NF and zwitterion affinity | 1.80 | 0.85 |
| `d_log_phi_ion` | Ion affinity | 1.80 | 0.88 |
| `d_log_phi_pfas` | PFAS affinity | 1.80 | 0.80 |
| `d_log_b_nf` | NF matrix permeability and coupling | 4.20 | 1.00 |
| `d_log_gamma_k` | Sherwood multiplier | 0.90 | 0.45 |

## S5. Experiment development and archived evidence

The model developed through a sequence of physics, closure and evaluation experiments. Earlier stages used different model and evaluation settings. The final cross-model comparisons use the M9 and M9b protocols in Section 3.

**Table S4.** Development experiments and metric archives. Paths are relative to the repository root.

| Stage | Experiment | Archive |
|---|---|---|
| M2 | Established the sequential reference calculation and its grouped organic-solute benchmarks. | `runs/m2_pure_physics/metrics.json` |
| M3 | Tested shared bounded neural closures inside the same transport chain. | `runs/m3_ml_closures/metrics.json` |
| M4 | Tested transfer from organics to an uncensored PFAS cohort, recording abstention and empirical interval coverage. | `runs/m4_final/metrics.json` |
| M5 | Extended ingestion and evaluation to additional trace-organic, mixed-ion, single-salt, PFAS and external workbook data. | `runs/m5_new_datasets_eval/metrics.json` |
| M6 | Evaluated regime-specific neural closures, grouped organic and pooled transfer benchmarks, and physical response sweeps. | `runs/m6_zone_experiments/metrics.json` |
| M6b and M6c | Tested post-physics calibration and separated errors by observed rejection band. | `runs/m6_zone_experiments/metrics_m6b_zone_cal.json` |
| M6c | Recorded raw and calibrated rejection-band diagnostics. | `runs/m6_zone_experiments/metrics_m6c_20pct_bands.json` |
| M7 | Tested zone-dependent ion-radius adjustments and single-salt augmentation with neural closures. | `runs/m7_zonal_mix_v23/metrics.json` |
| M8 | Compared neural closures with feature-based predictors under common outer partitions and emphasized errors in low-rejection bands. | `runs/m8_5band_recovery/metrics.json` |
| M9 | Replaced neural closure fitting with the sensitivity-target tree algorithm and ran the final grouped and pooled comparisons. | `runs/m9_coupled_tree_v24/metrics.json` |
| M9b | Tested training-study scarcity and aqueous expansion while holding evaluation partitions fixed. | `runs/m9b_expanded_corpus_v24/metrics.json` |
