# HeatDraft v2

**Sequential, condition-routed, differentiable first-principles NF/RO contaminant rejection simulator with strictly bounded ML empirical closures (`NO_ADDITIVE_RESIDUAL = True`).**

> **Current Status (Brutally Honest Assessment — Updated 2026-12-01):** **All 4 Pre-M9 Code Remediation Waves (data, chemistry, speciation, registry, physics engine, router, closures, calibrators, academic gating, conformal, metrics, fair ML baselines, training scripts, CLI, packaging, HTML builder, and `129/129` pytest tests with `0` warnings) are now fixed and verified in code** (see [`PROBLEMS_AUDIT.md`](PROBLEMS_AUDIT.md)). **Two items remain before any Q1 claims:** (1) **re-running M2–M8** on the repaired codebase to replace pre-audit contaminated `runs/**/metrics*.json` & `*.pt` disk artifacts (the historical scorecard below is pre-remediation!), and (2) addressing the fundamental membrane-science gaps (`P-001`–`P-012`, M9 targets). Legacy v1 is preserved read-only under `legacy/` (git tag `v1-legacy-archive`).

---

## Key Entry Points

| Artifact | Path | Purpose |
|---|---|---|
| **Exhaustive Problem Audit (`294` issues)** | [`PROBLEMS_AUDIT.md`](PROBLEMS_AUDIT.md) | Complete line-cited register of all `43` Critical, `96` High, `88` Medium, `41` Low, and `26` Minute issues across all 11 dimensions + 4-Wave Fix Plan |
| **HTML Report Suite (8 linked reports)** | [`reports/index.html`](reports/index.html) | Interactive portal linking Master Report, M6/M7/M8 Benchmarks, 20%-Band Forensics, Equations & Gating, Open Corpus Catalog, and Roadmap *(contains stale specs noted in `PROBLEMS_AUDIT.md` §10)* |
| **Equation Blueprint (SI, Stages 0–9)** | [`EQUATION_SEQUENCE.md`](EQUATION_SEQUENCE.md) | Specification of physical `[LAW]` equations, `[GATE]` conditions, and bounded `[EMP -> ML]` closures *(with audit sync notice)* |
| **Living Milestone Roadmap** | [`ROADMAP.md`](ROADMAP.md) | M0–M8 log, Pre-M9 Integrity Fix Waves 1–4, and M9 modeling targets |
| **Open-Access Data Catalog** | [`datasets/open_corpus/CATALOG.md`](datasets/open_corpus/CATALOG.md) | `21` downloaded open-access directories (`183` cataloged tables, `227.2 MB`; only `3` currently ingested) |

---

## Repository Structure (`v2-revamp`)

```text
README.md                       This file (v2 entry point)
PROBLEMS_AUDIT.md               Exhaustive 294-issue forensic audit across all 11 dimensions + fix waves
EQUATION_SEQUENCE.md            Frozen SI physical laws, gates, and empirical closures (Stages 0-9)
ROADMAP.md                      Living milestone log (M0-M8), Pre-M9 Integrity Waves, and M9 targets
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
tests/                          129 automated unit, parity, invariance, gating, conformal, CLI, and report tests
reports/                        8 interlinked HTML technical & diagnostic reports
datasets/open_corpus/           20 open-access membrane repositories (raw files gitignored; CATALOG.md tracked)
runs/                           Verified benchmark metrics JSONs and checkpoints (gitignored)
legacy/                         Archived v1 codebase (also tagged v1-legacy-archive)
```

---

## Historical M6–M8 Scorecard *(Pre-Audit — Contaminated by Known Bugs in [`PROBLEMS_AUDIT.md`](PROBLEMS_AUDIT.md))*

> **Warning:** The M6–M8 numbers below are preserved verbatim from disk JSONs for historical traceability only. The 2026-11-30 forensic audit proved they are affected by: `137/1,501` Nature + `20/120` Zenodo speciation charge errors, `2×` halved ChemAxon projection radii on `3,661` rows, `93` sub-atomic (`0.055–0.098 nm`) TrOC Stokes radii, `+98.8 pp` corrupted `NO3-` labels, `3–115×` inflated divalent cations, `127` dropped registry rows (`30%` of Zenodo `Desal-5 DK`, `79` `DL` ions), `r_hyd/r_bare` shrinking `Mg²⁺` by `-29%`, `133`/`49` PFAS rows inside "zero-PFAS" training sets, unfair `ml_baselines.py` handicaps, in-sample `ZPS`/`ZPC` fitting, and invalid conformal splits. **All numbers must be re-run cleanly after Wave 1–3 fixes.**

### 1. Multi-Corpus Holdouts (`M8`: `4,962` rows — see `PROBLEMS_AUDIT.md` `P-175` for baseline asymmetries & `P-149` for in-sample `ZPS` on Zenodo row)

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

## Known Open Bottlenecks (Stated Without Softening — Full Register in [`PROBLEMS_AUDIT.md`](PROBLEMS_AUDIT.md))

1. **Critical Data, Speciation & Registry Corruptions (`P-013`, `P-070`, `P-082`, `P-093`, `P-109`–`P-114`):** `9.1%` of Nature rows and `16.7%` of Zenodo rows get wrong ionic charges (inverting weak bases to `-1` and sulfonamides to `-2`); `3,661` TrOC rows have `2×` halved projection radii; `93` small organics have sub-atomic `0.055–0.098 nm` Stokes radii; `NO3-`/`ClO4-` anion labels are corrupted up to `+98.8 pp`; `283` divalent cation concentrations are inflated `3–115×`; `127` rows (`30%` of Zenodo `Desal-5 DK` + `79` `DL` ions) miss the membrane registry; Zenodo feed concentration is `10⁶×` too low.
2. **Evaluation, Leakage & Calibration Invalidities (`P-136`, `P-149`, `P-171`–`P-175`, `P-236`):** M4/M6 "zero-PFAS" training sets actually contain `133`/`49` PFAS rows; ES&T "unseen molecules" leaks `74` rows on 14-char InChIKey; duplicate membranes (`TFC-SR2`/`SR2`, `Desal51HL`/`HL`, `BW30`/`BW400`/`BW440`) leak across LOMO CV; M6b conformal is `100%` in-sample and `conformal.py` has a `+1` order-statistic bug; `ml_baselines.py` withholds 10 physics columns & skips T3 filtering.
3. **Physics Engine, Router & Dual-Simulator Gaps (`P-001`–`P-009`, `P-014`, `P-041`–`P-043`, `P-147`–`P-148`):** `846` measured cross-flow velocities are completely ignored; router softmax leaks up to `27.5%` weight into inactive routes; `Z3_CO` & `Z2_NF` closures leak across zones; `SequentialMembraneEngine` bypasses Stage 0 bounds and diverges up to `17.95 pp` from `GatedSequentialSimulator` (which has 3 reproduced crashes); single-ion ENP cannot model coupled multicomponent salt transport or negative rejection; no Stern adsorption, pore swelling, DOC fouling, or module recovery model exists.
4. **Low-Removal (`0–40%`) Accuracy, Ions↔PFAS Instability & Reproducibility (`P-009`, `P-250`–`P-257`, `P-284`–`P-288`):** Wide `#1A` pore bounds create an Ions↔PFAS `γ` instability; `cli.py` crashes on missing checkpoints and cannot load v2.2/v2.3 checkpoints; `5/9` `runs/**/metrics.json` files contain invalid JSON `NaN`s; `pyproject.toml` omits `scikit-learn`/`xgboost`; `cli.py`, `metrics.py`, and `open_loaders.py` have `0%` test coverage.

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
