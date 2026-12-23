# SOTA Literature Matrix & Empirical Bias Evidence Reference

*Historical development notes. The revised [manuscript](HeatDraft_v24_Manuscript.md) contains the checked citations, benchmark counts and interpretations used in the paper.*

---

## 1. Four Streams of Prior SOTA Research

### Stream 1 — First-Principles NF/RO Transport Models
- **Bowen & Welfoot (2002), *Chem. Eng. Sci.*** — Canonical Donnan–Steric Pore Model with Dielectric Exclusion (DSPM-DE) and confined pore water dielectric model ($\varepsilon_p$).
- **Dechadilok & Deen (2006), *Ind. Eng. Chem. Res.*** — Exact hydrodynamic hindrance correlations ($K_d(\lambda), K_c(\lambda)$) for hindered diffusion and convection in cylindrical pores.
- **Geraldes & Brites Alves (2008), *J. Membr. Sci.*** — Linearized and multicomponent DSPM-DE transport formulation.
- **Wang & Lin (2021), *J. Membr. Sci.*** — *Pore model for nanofiltration: History, theoretical framework, key predictions, limitations, and prospects.*
- **Wang, He, He, Elimelech & Lin (2023), *Nature Water*, 1(3), 291–300** — *Performance metrics for nanofiltration-based selective separation for resource extraction and recovery.*
- **Advanced Pore-Flow & High-Salinity Dielectric Models (*ES&T*, 2025)** — Pore-flow transport extensions for trace organic micropollutants and high-salinity dielectric exclusion.

### Stream 2 — Pure ML & Explainable AI (XAI) for Contaminant Rejection
- **Yangali-Quintanilla et al. (*J. Membr. Sci.*, 2009; *Water Res.*, 2010)** — Foundational QSAR-MLR and QSAR-ANN models for pharmaceuticals and EDCs on polyamide NF/RO membranes.
- **Jeong, Chung & Tong (*ES&T*, 2021, 55(16), 11348–11359)** — *Predicting Micropollutant Removal by Reverse Osmosis and Nanofiltration Membranes: Is Machine Learning Viable?* (`1,968` rows, `231` OMPs, `49` membranes, XGBoost + SHAP). Exposed point-level random-split data leakage (inflating $R^2 > 0.90$) and showed tree models capture size exclusion well but struggle to generalize electrostatic and hydrophobic/adsorption interactions.
- **Jeong, Epsztein, Wang, Park, Lin & Tong (*ES&T*, 2023, `es2c08384`)** — *Exploring the Knowledge Attained by Machine Learning on Ion Transport across Polyamide Membranes Using Explainable Artificial Intelligence* (`1,585` rows: `463` cations + `478` anions + `644` single-salt rows, `26` membranes; RF/ANN + SHAP).
- **Wang, Zeng, Dai & Wang (*ES&T*, 2024, 58(13), 5878–5888, `es3c08523`)** — *Understanding Rejection Mechanisms of Trace Organic Contaminants by Polyamide Membranes via Data-Knowledge Codriven Machine Learning* (`2,160` rows, `226–227` TrOCs, `32–37` membranes, `49` studies; XGBoost/RF/MLP + SHAP).
- **Tomsovic, Gu, Doudrick & Straub (*ES&T*, 2026, 60(18), 13711–13723, `es6c02287`)** — *Mechanistic Insights into PFAS Rejection in Nanofiltration and Reverse Osmosis from Data-Driven Analysis* (`2,353` rows, `60` studies, `111+` membranes; probabilistic/censored ML, NLL = `1.91`, C-index = `0.89`).

### Stream 3 — Hybrid & Physics-Informed ML (PIML / PINNs)
- **Ignacz, Beke, Toth & Szekely (*Nature Energy*, 2024/2025, 10, 308–317, `10.1038/s41560-024-01668-7`)** — NF-10K hybrid modeling framework comparing chemical separation technologies on energy and $\text{CO}_2$ emissions.
- **PIML / PINN / Neural-DE Membrane Models (2024–2026, *Sep. Purif. Technol.*, *Water Res.*, *ES&T*)** — Embedding transport laws as soft loss penalties or coupling DSPM-DE surrogates with ML for micropollutants and ion selectivity.

### Stream 4 — Rigorous Generalization & Uncertainty Quantification
- **OSN-HiFT (`Liubo-520/OSN-HiFT`, 2025–2026)** — Unseen-paper splits, inter-lab variance decomposition, and conformal coverage in membrane separation ML.

---

## 2. Live-Verified Statistics of Recorded HeatDraft v2 Corpora

*(Computed directly from repaired `heatdraft/data/loaders.py` and `heatdraft/data/open_loaders.py` + `PROBLEMS_AUDIT.md`)*

| Corpus | Rows (`N`) | Comp / Mem / Refs | `0–20%` | `20–40%` | `40–60%` | `60–80%` | **`80–100%`** | Unmeasured (`T` / `I` / `u`) | Max Inter-Lab Spread (`P-002`) |
|---|---:|---|---:|---:|---:|---:|---:|---|---|
| **Nature TrOCs** (`Nature paper.xlsx`) | `1,501` | `174` / `39` / `58` | `7.1%` | `6.6%` | `7.7%` | `13.5%` | **`65.2%`** | `100%` / `100%` / `100%` | `90.6 pp` (`12` groups `>40 pp`) |
| **ES&T 2024 TrOCs** (`es3c08523`) | `2,160` | `226` / `32` / `49` | `6.9%` | `6.4%` | `6.2%` | `13.4%` | **`67.2%`** | `0%` / `100%` / `60%` | Overlaps Nature (`49` refs) |
| **ES&T 2023 Ions (Mixed)** (`es2c08384`) | `941` | `27` / `12` / `22` | `11.5%` | `11.7%` | `11.1%` | `13.7%` | **`52.1%`** | `100%` / `0%` / `100%` | `44.8 pp` (`3` groups `>40 pp`) |
| **ES&T 2023 Single-Salt** (`es2c08384`) | `644` | `36` / `22` / `48` | `2.6%` | `8.7%` | `11.0%` | `17.9%` | **`59.8%`** | `100%` / `0%` / `100%` | `63.2 pp` (`22` groups `>40 pp`) |
| **Tomsovic 2026 PFAS** (`es6c02287`, uncensored) | `2,210` | `35` / `117` / `61` | `0.4%` | `1.2%` | `4.0%` | `11.6%` | **`82.8%`** | `0%` / `~44%` (DI) / `100%` | `71.7 pp` (`3` groups `>40 pp`) |
| **Zenodo 2025 CECs** (`zenodo.17732831`) | `120` | `12` / `3` / `1` | `5.0%` | `0.8%` | `11.7%` | `15.0%` | **`67.5%`** | `100%` / `60%` / `100%` | Single lab (`1` ref) |

---

## 3. Empirical Bias & High-Removal Confidence Zone Evidence (Full Prior-Work Lineage)

- **Stage 1 — Zone-split & cluster-wise pure ML ensembles (git commits `58a7840`–`9a4bd5f`, `outputs/reports/model_report.json`, `outputs_matlab/data/cluster_performance.csv`):**
  - `90%` threshold split on `Nature paper.xlsx` (`760` high vs. `741` low rows): all 5 ensembles (`HistGB`, `RF`, `Stacking`, `XGBoost`, `Extra Trees`) achieved `mae_high = 1.31–1.57 pp` and `high_hit_rate = 94.1–99.3%` in `>=90%`, yet on `149` `<90%` test rows suffered `false_high_rate = 52.3–57.0%`, `mean_overprediction = +27.4 to +30.2 pp`, `low_mae = 28.2–30.8 pp`, `low_rmse = 37.4–39.2 pp` (`r2_global = 0.153` for `HistGB`).
  - Feature-gap analysis (`outputs/low_zone_feature_gaps_visualization.png`): high-zone medians had tighter MWCO (`~118` vs `~200 Da`), higher pressure (`~725` vs `~550 kPa`), larger MW (`~252` vs `~215 Da`), lower water solubility (`~550` vs `~795 mg/L`), and higher roughness (`~60` vs `~10 nm`).
  - Unsupervised cluster-wise ML (`outputs_matlab/figures/cluster_detail.png`): Cluster 2 (`n=4`, `MeanTarget = 94.4%`, `MAE = 3.20 pp`) vs. Cluster 1 (`n=296`, `MeanTarget = 75.1%`, `MAE = 11.39 pp`, `RMSE = 19.11 pp`) — proving unsupervised clustering cannot separate the physical transport regimes.
- **Stage 2 — Deep tabular attention ML (`TabularAttentionNet`, git commit `af07118`, `docs/HeatDraft_Comprehensive_Report.md`):**
- **Headline metrics:** Test $R^2 = 0.7533$, RMSE $= 12.90\%$ (`5_predicted_vs_actual.png`), driven by a dense cluster in `85–100%` removal.
- **Single-factor confidence zone (`7_error_analysis.png`):**
  - High standardized $r_s/r_p$ (`> +0.5` to `+2.1`): absolute error collapses to `0–10%` (`0–3%` above `+1.4`).
  - Strongly charged states: absolute error compresses to `0–12%`.
- **Multi-factor error cone (`7_error_analysis.png`):**
  - Low standardized $r_s/r_p$ (`-1.5` to `0.0`) and neutral charge: absolute error explodes up to `35–53%`, spanning the entire range of membrane contact angle (confirming no single secondary feature resolves it).
- **Global importance distortion (`6_feature_importance.png`):** `rs/rp` (`+207` MSE) and `Compound charge` (`+168` MSE) dominate global permutation importance because they saturate the `80–100%` majority.
- **Additive-residual hybrid failure (`output/assets/bands.png`, `models.png`, `pfas.png`):** Legacy additive-residual hybrid wins aggregate MAE (`10.55 pp`) solely via `3.5 pp` MAE in `80–100%`, while carrying `+7.03 pp` global bias and collapsing to `52.8 pp` (`0–20%`) and `43.7 pp` (`20–40%`) MAE—and up to `+76.4 pp` overprediction bias on low-removal external PFAS.
