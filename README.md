# HeatDraft v2

**Sequential, condition-routed, differentiable first-principles NF/RO contaminant rejection simulator with strictly bounded ML empirical closures (`NO_ADDITIVE_RESIDUAL = True`).**

> **Current Status (Honest Assessment):** Architecture, unit-verified physics engine (`34/34` tests), open-access data curation (`20` sources, `227 MB`), gate-first zero-guessing engine, and fair ML benchmarks are complete on branch `v2-revamp`. **Not yet Q1 submission-ready:** the model beats fair apples-to-apples ML baselines on Unseen-Reference Inorganic Ions (`13.03` pp MAE, $R^2 = +0.576$ vs. Fair XGBoost `17.91`, $R^2 = +0.405$) and Unseen-Membrane LOMO MAE (`13.71` vs. XGBoost `14.62`), **but still trails XGBoost substantially on Molecule-Disjoint CV (`16.01` vs. `11.48`, $R^2 = +0.204$ vs. `+0.615`), Paper-Disjoint CV (`16.10` vs. `14.47`), and low-rejection `0–40%` bands (`28–33 pp` OOF).** Legacy v1 is preserved read-only under `legacy/` (git tag `v1-legacy-archive`).

---

## Key Entry Points

| Artifact | Path | Purpose |
|---|---|---|
| **HTML Report Suite (8 linked reports)** | [`reports/index.html`](reports/index.html) | Interactive portal linking Master Report, M6/M7/M8 Benchmarks, 20%-Band Forensics, Equations & Gating, Open Corpus Catalog, and Roadmap |
| **Equation Blueprint (SI, Stages 0–9)** | [`EQUATION_SEQUENCE.md`](EQUATION_SEQUENCE.md) | Complete specification of exact physical `[LAW]` equations, `[GATE]` conditions, and bounded `[EMP -> ML]` closures |
| **Living Milestone Roadmap** | [`ROADMAP.md`](ROADMAP.md) | M0–M8 verified metrics, honest failure analysis, and M9 low-removal targets |
| **Open-Access Data Catalog** | [`datasets/open_corpus/CATALOG.md`](datasets/open_corpus/CATALOG.md) | 20 downloaded open-access membrane sources (`145` tables, `227.2 MB`, `463,586` raw rows) |

---

## Repository Structure (`v2-revamp`)

```text
README.md                       This file (v2 entry point)
EQUATION_SEQUENCE.md            Frozen SI physical laws, gates, and empirical closures (Stages 0-9)
ROADMAP.md                      Living milestone log (M0-M8) and open bottlenecks
pyproject.toml                  Package metadata & dependencies
heatdraft/
  constants.py                  Exact SI physical constants
  engine.py                     Differentiable Stages 1-8 sequential physics engine (NO_ADDITIVE_RESIDUAL=True)
  cli.py                        CLI for prediction, Stage 1-8 trace, and gate-first interval audit
  data/                         SI schema, RDKit chemistry/SMILES repairs, membrane registry, open-corpus loaders
  physics/                      Stages 1-8 SI equations (fluid_solute, speciation, membrane_state, hydrodynamics, transport)
  routing/                      Condition-based physical regime router (R0 Abstain, R1-R7 passage mixing)
  closures/                     LiteratureClosures, BoundedMLClosures (v2.0), ZoneSpecializedClosures (v2.1-v2.3), ZonePermeanceCalibrator & MonotoneBandRemovalCalibrator
  gating/                       Strict academic gate-first executor (ACTIVE_EXACT / INTERVAL_BOUNDED / ABSTAIN; zero silent guessing)
  eval/                         Metrics, cluster-bootstrap CIs, split conformal, zero-shot transfer, HTML report builder
  training/                     M2-M8 training, fair ML baselines (XGBoost, RF, MLP, Unconstrained Hybrid), and ablation runners
tests/                          34 automated unit, parity, invariance, gating, and monotonicity tests
reports/                        8 interlinked HTML technical & diagnostic reports
datasets/open_corpus/           20 open-access membrane repositories (raw files gitignored; CATALOG.md tracked)
runs/                           Verified benchmark metrics JSONs and checkpoints (gitignored)
legacy/                         Archived v1 codebase (also tagged v1-legacy-archive)
```

---

## Verified Benchmark Scorecard (Honest, Apples-to-Apples)

### 1. Multi-Corpus Untouched Holdouts (`M8`: ALL models trained on identical `4,962` rows — Unified TrOCs + 70% ref-split PFAS + 70% ref-split Ions + 644 ref-disjoint Single-Salt, all with `r_bare`)

| Holdout (Strict Unseen Papers / Study) | Model | MAE (pp) | Macro 5-Band MAE | $R^2$ | `0–20%` | `20–40%` | `40–60%` | `60–80%` | `80–100%` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unseen-Ref Ions** (`320` rows, 7 papers) | Pure Physics (0 ML) | `23.10` | `42.34` | `-0.572` | `80.3` | `63.1` | `36.8` | `25.4` | `6.1` |
| | **M8 Physics 5-Band (`γ=0.50`)** | **`13.03`** | **`20.62`** | **`+0.576`** | `32.5` | `27.9` | `22.0` | **`14.5`** | **`6.1`** |
| | Fair XGBoost | `17.91` | `21.37` | `+0.405` | `36.5` | `25.5` | `14.3` | `14.8` | `15.7` |
| | Fair XGBoost (5-Band weighted) | `21.79` | `20.61` | `+0.121` | `28.7` | `20.1` | `13.2` | `17.2` | `23.9` |
| | Fair Random Forest | `21.22` | `21.22` | `+0.128` | `28.8` | `24.9` | `14.1` | `15.8` | `22.5` |
| | Fair Unconstrained Hybrid | `17.65` | `22.70` | `+0.381` | `39.2` | `27.8` | `16.2` | `16.8` | `13.5` |
| **Unseen-Ref PFAS** (`734` rows, 18 papers) | Pure Physics (0 ML) | `7.56` | `31.81` | `+0.005` | — | `71.8` | `34.6` | `16.4` | **`4.4`** |
| | M8 Physics 5-Band (`γ=0.50`) | `9.76` | `27.63` | `-0.384` | — | `65.4` | `26.2` | `10.6` | `8.3` |
| | M8 Physics 5-Band (`γ=0.75`) | **`7.33`** | `27.93` | `+0.198` | — | `68.9` | `25.5` | `12.1` | `5.2` |
| | Fair XGBoost | `9.31` | `22.23` | `+0.206` | — | `51.0` | `21.9` | **`7.7`** | `8.4` |
| | Fair Random Forest | `8.50` | `23.92` | **`+0.267`** | — | `58.9` | `20.1` | `9.4` | `7.4` |
| **Untouched Zenodo 2025** (`120` rows) | Pure Physics (0 ML) | `16.55` | `43.80` | `-0.326` | `92.2` | `64.3` | `33.7` | `22.8` | **`6.0`** |
| | M6b/M7 Zone Physics (`+ZPS`) | `16.19` | `40.02` | `-0.148` | `81.1` | `63.7` | `27.3` | `19.5` | `8.1` |
| | Fair XGBoost | `16.56` | `39.66` | `-0.159` | `89.7` | `59.7` | `23.3` | `16.1` | `9.6` |
| | Fair Unconstrained Hybrid | **`15.81`** | `41.45` | `-0.205` | `91.9` | `63.7` | `26.3` | `18.2` | `7.2` |

### 2. Nature `1,501`-Row Internal Cross-Validation (`M6` / `M6c` / `M8`)

| CV Protocol | Pure Physics | Best Bounded Physics (`v2.1–v2.3`) | Fair XGBoost | Fair Unconstrained Hybrid |
|---|---:|---:|---:|---:|
| **5-Fold Molecule-Disjoint** | `17.07` ($R^2=+0.014$) | `16.01` ($R^2=+0.204$, `M6c`) | **`11.48`** ($R^2=+0.615$) | `12.84` ($R^2=+0.434$) |
| **18-Fold Unseen-Membrane LOMO** | `15.86` ($R^2=+0.018$) | `13.71` ($R^2=+0.292$, `M6`) / `14.29` ($R^2=+0.297$, `M7`) | `14.62` ($R^2=+0.429$) | **`13.06`** ($R^2=+0.383$) |
| **5-Fold Paper-Disjoint** | `17.07` ($R^2=+0.014$) | `16.10` ($R^2=+0.179$, `M8`) / `16.34` ($R^2=+0.202$, `M7`) | `14.47` ($R^2=+0.420$) | **`13.59`** ($R^2=+0.404$) |

---

## Known Open Bottlenecks (Stated Without Softening)

1. **Low-removal (`0–40%`) accuracy vs. `80–100%` stability trade-off:** Uncapping NF matrix leakage and applying `γ=0.50` 5-band weighting broke the training-set ceiling (`0–20%` dropped from `48.2 → 20.1 pp` in-sample) and lifted Unseen-Ref Ions to `13.03` ($R^2 = +0.576$), but on Nature OOF CV, 5-band weighting traded `80–100%` accuracy (`10.1 → 14.5 pp`) for low-band gains (`39.5 → 33.3 pp`), hurting overall $R^2$.
2. **Ions vs. PFAS sensitivity under shared wide-pore `#1A`:** Widening `#1A` to `±0.72` log caused `γ=0.50` to excel on Ions (`13.03`, $R^2=+0.576$) while hurting PFAS (`9.76`, $R^2=-0.384$), whereas `γ=0.75` flipped (`7.33` / `+0.198` on PFAS, `18.90` on Ions).
3. **Organic feature expressiveness vs. XGBoost (`16.01` vs. `11.48` on Molecule CV):** Missing operating conditions in Nature (`0%` real $T, I, u, J_w$) plus coupon-level variability across labs still favor tree ensembles when membranes are shared between train and test.
4. **Zenodo 2025 negative $R^2$ across all models (`-0.15` to `-0.40`):** Driven by 7 of 120 rows (`Malathion 0%`, `Carbofuran 0%`, `PFOS 35.5%` on dense seawater RO `SW30HR`), where all 10 models fail identically.

---

## Reproducing Everything

```powershell
# Run full automated test suite (34/34 unit, parity, invariance, gating & monotonicity tests)
python -X utf8 -m pytest -q

# Rebuild all 8 interlinked HTML reports from verified disk artifacts
python -X utf8 -m heatdraft.eval.build_html_report

# Run M8 fair 5-band recovery + apples-to-apples ML baselines
python -X utf8 -m heatdraft.training.run_m8_5band_recovery

# Live CLI trace or strict gate-first interval audit on any Nature row
python -X utf8 -m heatdraft.cli trace --row 0
python -X utf8 -m heatdraft.cli gated --row 0
```
