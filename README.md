# HeatDraft v2 (v2.4 Coupled Autograd-Sensitivity Tree Closures)

**Sequential, condition-routed, differentiable first-principles NF/RO contaminant rejection simulator with strictly bounded ML empirical closures (`NO_ADDITIVE_RESIDUAL = True`).**

> **Current Status (Clean Post-Audit Verified — Updated 2026-12-01):** All 4 Pre-M9 Forensic Audit Remediation Waves are complete, all benchmarks **M2–M9** have been cleanly re-run on the repaired codebase (zero `NaN` tokens, NFKC ref-disjoint splits, zero PFAS leakage, exact finite-sample split conformal), all 8 HTML reports have been rebuilt dynamically from disk JSONs, and the full test suite (`132/132` pytest tests, `0` warnings) is green. **HeatDraft v2.4 (M9)** ports the coupled tree-closure, OOD confidence gating, and Empirical-Bayes membrane calibration mechanisms from the legacy Coupled Physics–ML Hybrid V3 archive directly into `SequentialMembraneEngine` via exact PyTorch-autograd sensitivities `∂R/∂δ` (`NO_ADDITIVE_RESIDUAL = True`), with MAE / Macro-5 MAE of `13.28 / 18.62 pp` on 19-fold Unseen-Membrane LOMO and `13.39 / 20.45 pp` on 5-fold Paper-Disjoint Reference CV. These are the lowest overall MAEs in the comparison, but the lead over the best comparators is within the 95% interval, and additive tree corrections have a lower Macro-5 MAE (see **Corrections of 2026-12-23** below). Legacy v1 is preserved read-only under `legacy/` (git tag `v1-legacy-archive`).

---

## Key Entry Points

| Artifact | Path | Purpose |
|---|---|---|
| **Exhaustive Problem Audit (`294` issues)** | [`PROBLEMS_AUDIT.md`](PROBLEMS_AUDIT.md) | Complete line-cited register of all `294` issues across 11 dimensions + 4-Wave Fix Plan & clean verification |
| **Plain-language pages** | [`reports/index.html`](reports/index.html) | What the model does, how it was tested and where it fails, for readers without a technical background |
| **Project Atlas** | [`reports/share/`](reports/share/) | The whole project on one page: a self-contained HTML file and a PDF (built by `heatdraft.eval.build_atlas`) |
| **Technical HTML reports** | [`reports/technical/index.html`](reports/technical/index.html) | Development reports: benchmarks, 20%-band forensics, equations and gating, corpus catalog, roadmap, Project Atlas |
| **Equation Blueprint (SI, Stages 0–9)** | [`EQUATION_SEQUENCE.md`](EQUATION_SEQUENCE.md) | Frozen SI physical `[LAW]` equations, `[GATE]` conditions, and bounded `[EMP -> ML]` closures |
| **Living Milestone Roadmap** | [`ROADMAP.md`](ROADMAP.md) | M0–M9 verified benchmark log and remaining fundamental membrane-physics targets (`P-001`–`P-012`) |
| **Open-Access Data Catalog** | [`datasets/open_corpus/CATALOG.md`](datasets/open_corpus/CATALOG.md) | `21` downloaded open-access directories (`183` cataloged tables, `227.2 MB`) |

---

## Repository Structure (`v2-revamp`)

```text
README.md                       This file (v2.4 entry point)
PROBLEMS_AUDIT.md               Exhaustive 294-issue forensic audit across all 11 dimensions + fix waves
EQUATION_SEQUENCE.md            Frozen SI physical laws, gates, and empirical closures (Stages 0-9)
ROADMAP.md                      Living milestone log (M0-M9) & fundamental physics targets
pyproject.toml                  Package metadata & dependencies
heatdraft/
  constants.py                  Exact SI physical constants
  engine.py                     Differentiable Stages 1-8 sequential physics engine (NO_ADDITIVE_RESIDUAL=True)
  cli.py                        CLI for prediction, Stage 1-8 trace, and gate-first interval audit
  data/                         SI schema, RDKit chemistry/SMILES repairs, membrane registry, open-corpus loaders
  physics/                      Stages 1-8 SI equations (fluid_solute, speciation, membrane_state, hydrodynamics, transport)
  routing/                      Condition-based physical regime router (R0 Abstain, R1-R7 passage mixing)
  closures/                     LiteratureClosures, BoundedMLClosures (v2.0), ZoneSpecializedClosures (v2.1-v2.3),
                                CoupledAutogradTreeEngine (v2.4), ZonePermeanceCalibrator & MonotoneBandRemovalCalibrator
  gating/                       Strict academic gate-first executor (ACTIVE_EXACT / INTERVAL_BOUNDED / ABSTAIN; zero silent guessing)
  eval/                         Metrics, cluster-bootstrap CIs, split conformal, zero-shot transfer, HTML report builder
  training/                     M2-M9 training, fair ML baselines (XGBoost, RF, MLP, Unconstrained Hybrid), and ablation runners
tests/                          132 automated unit, parity, invariance, gating, conformal, CLI, coupled-tree, and report tests
reports/                        Plain-language pages for general readers (heatdraft.eval.build_plain_site)
  technical/                    8 interlinked HTML development reports + Project Atlas (heatdraft.eval.build_html_report)
datasets/open_corpus/           20 open-access membrane repositories (raw files gitignored; CATALOG.md tracked)
runs/                           Clean post-audit benchmark metrics JSONs (m2..m9) and checkpoints (gitignored)
legacy/                         Archived v1 codebase (also tagged v1-legacy-archive)
```

---

## Verified Clean Post-Audit Scorecard (M2–M9, Strict Apples-to-Apples Splits)

All numbers below are freshly generated on the repaired codebase (`runs/m9_coupled_tree_v24/metrics.json`, `runs/m8_5band_recovery/metrics.json`, `runs/m7_zonal_mix_v23/metrics.json`). Every model in each block receives the **exact same training rows, features, and folds**; HeatDraft v2.4 strictly enforces `NO_ADDITIVE_RESIDUAL = True`.

### 1. Nature `1,501`-Row Internal Cross-Validation — All 3 Generalization Protocols (`M9 v2.4`)

| CV Protocol | Model | MAE (pp) | Macro-5 MAE | $R^2$ | `0–20%` | `20–40%` | `40–60%` | `60–80%` | `80–100%` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **19-Fold Unseen-Membrane LOMO** | Pure Physics (0 ML) | `13.96` | `23.11` | `+0.321` | `33.9` | `33.3` | `21.1` | `18.7` | **`8.6`** |
| | M7 Physics Ens (v2.3) / M8 5-Band (`γ=0.75`) | `13.36` / `13.49` | `—` / `20.88` | `+0.398` / `+0.399` | `35.9` / `29.8` | `26.4` / `24.7` | `17.0` / `18.2` | `16.8` / `17.9` | `8.9` / `10.6` |
| | **M9 v2.4 Coupled Tree Ens (`γ=0.45`)** | **`13.28`** | **`18.62`** | `+0.419` | **`25.8`** | **`22.7`** | `17.6` | `16.9` | `10.0` |
| | Fair XGBoost / Fair XGBoost (5-Band W) | `15.07` / `14.30` | `19.55` / `18.75` | `+0.432` / **`+0.467`** | `30.9` / `30.1` | `24.9` / `24.4` | `17.5` / **`16.1`** | `11.5` / `11.0` | `13.0` / `12.3` |
| | Fair Random Forest | `14.66` | `20.05` | **`+0.467`** | `34.1` | `27.0` | `16.4` | **`10.5`** | `12.2` |
| | Fair Unconstrained Hybrid (`R_phys + f_ML`) | `13.67` | `20.06` | `+0.439` | `32.0` | `26.5` | `17.2` | `14.3` | `10.2` |
| **5-Fold Paper-Disjoint Reference CV** | Pure Physics (0 ML) | `14.69` | `23.62` | `+0.285` | `34.6` | `33.8` | `21.6` | `19.2` | `8.8` |
| | M7 Physics Ens (`+20pct`, v2.3) | `14.33` | `—` | `+0.349` | `38.4` | `30.6` | `20.1` | `17.4` | `8.7` |
| | **M9 v2.4 Coupled Tree Ens (`γ=0.0` / `γ=0.45`)** | **`13.39`** / `13.63` | `20.45` / **`20.34`** | `+0.389` / `+0.381` | `31.5` / **`30.3`** | `26.7` / **`26.4`** | `17.5` / `17.6` | `17.9` / `18.3` | **`8.6`** / `9.1` |
| | Fair XGBoost / Fair XGBoost (5-Band W) | `15.41` / `16.01` | `22.48` / `21.83` | `+0.366` / `+0.350` | `39.9` / `38.0` | `28.6` / `27.6` | `18.7` / `16.8` | `13.9` / `14.0` | `11.3` / `12.8` |
| | Fair Random Forest | `15.12` | `21.86` | **`+0.402`** | `41.5` | `27.4` | **`16.2`** | **`12.8`** | `11.3` |
| | Fair Unconstrained Hybrid (`R_phys + f_ML`) | `14.75` | `21.85` | `+0.366` | `38.0` | `28.2` | `17.3` | `15.4` | `10.4` |
| **5-Fold Molecule-Disjoint CV** | Pure Physics (0 ML) | `14.69` | `23.62` | `+0.285` | `34.6` | `33.8` | `21.6` | `19.2` | `8.8` |
| | M7 Physics Ens (v2.3) | `13.11` | `—` | `+0.415` | `35.2` | `30.7` | `20.1` | `16.6` | `7.4` |
| | **M9 v2.4 Coupled Tree Ens (`γ=0.0` / `γ=0.45`)** | `12.63` / `12.92` | `19.29` / `18.64` | `+0.485` / `+0.473` | `28.2` / **`26.3`** | `25.8` / `23.3` | `17.8` / `17.4` | `16.4` / `17.2` | `8.2` / `9.0` |
| | Fair XGBoost / Fair XGBoost (5-Band W) | **`11.34`** / `11.90` | `17.47` / **`16.57`** | **`+0.605`** / **`+0.605`** | `28.9` / `27.2` | `23.3` / **`20.7`** | `16.5` / **`14.0`** | **`10.9`** / `11.9` | `7.7` / `9.1` |
| | Fair Random Forest | `12.17` | `18.80` | `+0.560` | `33.5` | `24.8` | `16.1` | `11.3` | `8.3` |
| | Fair Unconstrained Hybrid (`R_phys + f_ML`) | `12.39` | `20.33` | `+0.489` | `35.8` | `27.7` | `17.5` | `13.1` | **`7.5`** |

### 2. Multi-Corpus Unseen-Reference Holdouts (`4,668` Training Rows — Identical Split Across ALL Models)

| Holdout (Strict Unseen Papers / Study) | Model | MAE (pp) | Macro-5 MAE | $R^2$ | `0–20%` | `20–40%` | `40–60%` | `60–80%` | `80–100%` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unseen-Ref Inorganic Ions** (`353` rows) | Pure Physics (0 ML) | `22.18` | `40.66` | `-0.439` | `78.9` | `60.5` | `36.4` | `20.9` | `6.6` |
| | M7c 3-Seed Physics Ens + OOF ZPC | `15.65` | `—` | `+0.391` | `38.3` | `32.1` | `21.6` | **`11.0`** | `10.5` |
| | M9 v2.4 Coupled Tree Ens (`γ=0.70`) | `17.78` | `30.62` | `+0.099` | `58.4` | `40.8` | `27.9` | `19.7` | **`6.3`** |
| | Fair XGBoost / Fair Random Forest | `16.39` / **`14.21`** | `19.08` / **`16.64`** | `+0.504` / **`+0.582`** | `30.6` / **`23.1`** | `20.1` / **`18.6`** | `15.4` / **`13.8`** | `14.6` / `15.8` | `14.7` / `12.0` |
| | Fair Black-Box MLP / Unconstrained Hybrid | `20.00` / `17.78` | `20.12` / `21.76` | `+0.278` / `+0.372` | `31.6` / `37.0` | `18.5` / `24.0` | `11.9` / `14.6` | `17.5` / `18.5` | `21.1` / `14.7` |
| **Unseen-Ref PFAS** (`645` scored rows) | Pure Physics (0 ML) | `12.07` | `31.20` | `-0.745` | — | `66.6` | `28.0` | `20.5` | `9.7` |
| | M9 v2.4 Coupled Tree Ens (`γ=0.0` / `γ=0.45`) | `9.08` / `9.19` | `29.78` / `30.08` | `-0.254` / `-0.279` | — | `69.7` / `70.2` | `27.3` / `27.4` | `15.3` / `15.8` | `6.8` / `6.8` |
| | Fair XGBoost / Fair Random Forest | **`7.89`** / `8.44` | `24.78` / `26.44` | **`+0.299`** / `+0.244` | — | `58.9` / `62.8` | `24.6` / `27.1` | `9.3` / `9.1` | **`6.3`** / `6.8` |
| | Fair Black-Box MLP / Unconstrained Hybrid | `9.81` / `9.82` | `24.39` / `24.79` | `+0.126` / `-0.201` | — | `57.4` / `56.4` | `23.9` / `24.2` | **`7.4`** / `10.0` | `8.9` / `8.6` |
| **Untouched Zenodo 2025 CECs** (`120` rows) | Pure Physics (0 ML) | **`15.38`** | `40.61` | `-0.138` | `87.3` | `63.6` | `25.2` | `20.3` | `6.7` |
| | M9 v2.4 Coupled Tree Ens (`γ=0.0`) | `16.15` | `40.73` | `-0.185` | `87.2` | `63.9` | `24.2` | `20.3` | `8.0` |
| | Fair XGBoost / Fair Random Forest | `16.29` / `15.42` | `40.44` / `39.66` | `-0.188` / **`-0.122`** | `90.5` / `89.5` | `62.1` / `60.6` | `22.9` / `23.8` | `17.9` / **`16.8`** | `8.7` / `7.6` |
| | Fair Black-Box MLP / Unconstrained Hybrid | `44.77` / `15.37` | `34.60` / `42.31` | `-2.978` / `-0.239` | `39.0` / `95.1` | `25.4` / `61.7` | `26.9` / `27.4` | `29.9` / `22.0` | `51.8` / **`5.3`** |

**Physical & Microstructure Audit (M9 v2.4):** 12-membrane learned vs literature `r_p` Spearman **`ρ = 0.9965`** (all 12 commercial membranes within `±0.003 nm`, zero 2× pore collapse), interior pH inversion above IEP = **`0.00 pp`** (`pH 2→10: 12.9% → 58.8%`), interior ionic-strength inversion = **`0.00 pp`** (`I 1→200 mM: 93.3% → 5.3%`), exact `NO_ADDITIVE_RESIDUAL = True`.

### 3. M9b — Cross-Corpus Scaling (`4,668 → 6,983` Rows) & Data-Scarcity Learning Curve (`runs/m9b_expanded_corpus_v24/metrics.json`)

Adding `+2,315` ref-disjoint aqueous NF/RO rows (`Open Membrane DB NaCl` `1,078`, `Loose-NF salts & dyes` `928`, `OMD_SRNF water NF ≤2 kDa` `187`, `ES&T TFN MgCl2` `122`) raised the number of `0–20%` rows from `244` to `721`. In the single-seed run, HeatDraft's ion MAE changed from `18.29` to `16.62 pp` while the comparators changed by `+0.3` to `+1.5 pp`. With only seven withheld ion studies this change is not resolved (95% interval `−7.5` to `+3.3 pp` at `γ=0.45`).

| Nature 5-Fold Unseen-Paper Reference CV | Pure Physics | **HeatDraft v2.4 (`g0.45`)** | Fair XGBoost | Fair Random Forest | Fair Unconstrained Hybrid |
|---|---:|---:|---:|---:|---:|
| **25% of training papers (~9 papers)** | `14.69` (`+0.285`) | **`14.48` (`+0.290`)** | `18.48` (`+0.157`) | `18.24` (`+0.184`) | `19.36` (`+0.018`) |
| **50% of training papers (~18 papers)** | `14.69` (`+0.285`) | **`13.88` (`+0.364`)** | `16.97` (`+0.267`) | `16.75` (`+0.312`) | `16.90` (`+0.235`) |
| **100% of training papers (~37 papers)** | `14.69` (`+0.285`) | **`13.63` (`+0.381`)** *(g0.0: **13.39**)* | `15.41` (`+0.366`) | `15.12` (`+0.402`) | `14.75` (`+0.366`) |

---

## Final benchmark of the thesis paper (M10, 2026-12-25)

`heatdraft/training/run_m10_final.py` repeats every comparison with five seeds after correcting the errors listed below. The thesis paper ([`paper/HeatDraft_v24_Manuscript.pdf`](paper/HeatDraft_v24_Manuscript.pdf)) and the plain-language pages use these results. They replace the scorecard above and the corrections of 2026-12-23. MAE in percentage points, mean of five fits:

| Model | New membranes | New studies | New molecules | Ions (7 studies) | PFAS (16 studies) |
|---|---:|---:|---:|---:|---:|
| Transport model without learning | 13.8 | 14.6 | 14.6 | 23.7 | 9.0 |
| HeatDraft, `γ = 0.45` | 13.3 | 13.8 | 12.6 | 17.9 | 14.3 |
| Matched additive model | 13.6 | 13.2 | 11.0 | 18.8 | 9.8 |
| XGBoost | 14.6 | 15.1 | 11.4 | 16.5 | 8.2 |
| Random forest | 14.7 | 15.1 | 12.3 | 14.7 | 8.5 |

- **Main result:** the matched additive model copies HeatDraft's procedure and corrects the rejection instead of the parameters. HeatDraft has no resolved lead over it in average error, and is worse on new molecules and PFAS.
- **Ranking membranes:** the molecular-weight cut-off on the data sheet orders 84–86% of pairs correctly, HeatDraft 77–82%.
- **Corrected before this run:** sulfonamides treated as zwitterions between their two pKa values, material and class labels lost by the tree features, nine wrong structures, a CEC feed concentration 1,000 times too high, and a PFAS strength factor that was not applied.

---

## Corrections of 2026-12-23

The benchmarks were repeated with every prediction stored (`runs/m9c_paired_oof/`), which reproduced the MAEs above and allowed paired comparisons. The thesis paper ([`paper/HeatDraft_v24_Manuscript.pdf`](paper/HeatDraft_v24_Manuscript.pdf)) reports the results in full and takes precedence over statements elsewhere in this repository, including the HTML reports.

- **New membranes and new studies:** HeatDraft has the lowest overall MAE, but the difference from most comparators is within the 95% interval.
- **Same tree learners applied to the output (additive trees):** about as accurate on new studies (`14.5` vs `13.6 pp` at `γ=0.45`, not resolved) and more accurate on new molecules (`11.4` vs `12.9 pp`, resolved).
- **PFAS:** the `9.08`/`9.19 pp` above came from the most favourable of five seeds. The five fits range from `9.2` to `17.4 pp`. With all learned coordinates at zero the error is `9.0 pp`.
- **Pore radii:** `ρ(r_p) = 0.9965` follows from the bounds and the validation step, which rejected tree updates to membrane coordinates. It is not evidence that the radii are right.
- **Training-pool errors in the multi-corpus test:** 102 rows of the ES&T 2024 source carried perfluorinated acids without fluorine, and two withheld PFAS studies also appeared in that source under a different citation format. `heatdraft/training/run_m9d_clean_transfer.py` repairs the structures, removes the shared and repeated rows (62) and repeats the test with five seeds (`runs/m9d_clean_transfer/`). PFAS MAE is then `9.3`–`17.4 pp` (mean `12.7`) and ion MAE `16.5`–`19.0 pp` (mean `17.8`). The multi-corpus tables above are from the uncorrected pool.
- **Material names:** the tree features used names (`aromatic_pa`, `pes`) that do not match the data (`mpd_pa`, `spes`). This was corrected for M10.

---

## Remaining Fundamental Membrane-Physics Gaps (Stated Without Softening)

1. **In-Distribution Seen-Membrane Molecule CV & Multi-Corpus Ions/PFAS Ceiling:** On unseen membranes (LOMO) and unseen papers (Reference CV), M9 v2.4 has the lowest overall MAE, but its lead over the best comparators is not statistically resolved. On **seen-membrane Molecule CV** (`12.63` vs Fair XGBoost `11.34`), **Unseen-Ref Ions** (`17.78` raw / `15.65` with M7c+ZPC vs Fair RF `14.21`), and **Unseen-Ref PFAS** (`9.08` vs Fair XGBoost `7.89`), black-box trees still retain an edge on overall MAE/$R^2$ because the single-ion ENP physics engine still lacks **coupled multicomponent salt transport & negative rejection (`P-001`)**, **coupon-anchored `r_p(A, R_NaCl)` (`P-002`)**, **Stern anion adsorption (`P-003`)**, **ionic-strength pore swelling (`P-004`)**, and **mechanistic neutral partitioning/DOC fouling (`P-005`–`P-012`)**.
2. **Zenodo 2025 Low-Rejection Outliers (`0–40%`):** Extreme low-rejection outliers on dense RO membranes (`0–20%: 87–95 pp`) fail across *both* physics and all tree baselines, indicating experimental/hydrolysis effects outside steady-state transport.

---

## Reproducing Everything

```powershell
# Run full automated test suite (132/132 unit, parity, invariance, gating, coupled-tree & report tests)
python -X utf8 -m pytest -q

# Rebuild all 8 interlinked HTML reports from verified M2-M9 disk artifacts
python -X utf8 -m heatdraft.eval.build_html_report

# Run M9 HeatDraft v2.4 Coupled Autograd-Sensitivity Tree Closures benchmark
python -X utf8 -m heatdraft.training.run_m9_coupled_tree_v24

# Live CLI trace or strict gate-first interval audit on any Nature row
python -X utf8 -m heatdraft.cli trace --row 0
python -X utf8 -m heatdraft.cli gated --row 0
```
