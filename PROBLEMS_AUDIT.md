# HeatDraft v2 — Complete Exhaustive Problem Register

> **Brutally Honest Assessment (2026-11-30, branch `v2-revamp` @ `27699be`):**
> A line-by-line forensic audit of **all 51 Python files** (`44` in `heatdraft/`, `7` in `tests/`), **all 7 loaded corpora**, **all 9 `runs/**/metrics.json` files**, **all 4 checkpoints**, **all 8 rendered HTML reports**, **all root & `docs/` Markdown files**, and the underlying membrane transport physics uncovered **`294` distinct deduplicated problems** spanning **11 technical & scientific dimensions** — from critical physics, speciation, label-corruption, data-leakage, and conformal-math bugs down to minute hygiene defects.
>
> **Core Takeaway:** The project is **not** stuck on a single modeling issue (such as 20%-band reweighting). A large fraction of the current `0–40%` failure, Molecule-CV gap vs. XGBoost, Zenodo 2025 negative $R^2$, and Ions↔PFAS instability is directly contaminated by **compounding data, speciation, registry, router, baseline, and calibration bugs**, compounded by **fundamental membrane-science omissions** that a Q1 reviewer (*Water Research*, *ES&T*, *J. Membr. Sci.*) will flag immediately.

---

## Verified repairs after the audit (Updated 2026-12-01 — `132 / 132` `pytest` passing, `0` warnings, Clean M2–M9 Re-Runs Complete)

All **4 Pre-M9 Code Remediation Waves** + **Clean Benchmark Re-Runs (M2–M8)** + **M9 HeatDraft v2.4 Coupled Autograd-Sensitivity Tree Closures** have been completed and verified by **`132 / 132` automated tests** across `22` test modules (`0` warnings), **10 strict RFC-8259 JSONs** (`runs/m2_pure_physics` through `runs/m9_coupled_tree_v24`, zero `NaN`/`Infinity`), and **8 rebuilt HTML reports** (`reports/*.html`):

- **Wave 1 — Data, Chemistry, Registry & External Eval (`P-013`, `P-015`, `P-016`, `P-059`–`P-146`):** Fixed strict boolean/SI/range schema validation (`schema.py`), salt-strip-after-MW & repaired-MW handling, `harmonize_diffusivity_si` (`ratio <= 1.75 & D <= 2.2e-9`), exact LeBas Table 11-3 increments, exact longest-path `_largest_cf2_chain` + OECD PFAS rules, RDKit `classify_acid_base_type`, missing registry aliases (`Desal-5 DK`/`DL`/`ESPA1`/`DuracidNF`) & LOMO deduplication, `2×` ChemAxon radius halving on Nature (`1,501`) & ES&T (`2,160`), `+98.8 pp` Anion `%` conversion, `3–115×` divalent cation fix, Zenodo `0.3 mg/L` & weak-base fixes, alphanumeric `LFC1` disambiguation, `u > 200` dead-end quarantine, `Single_salt` counter-ion preservation, streaming atomic downloads in `fetch_open_datasets.py`, and spherical hydrated ion adapter + 14-char InChIKey unseen filter in `evaluate_new_datasets.py`.
- **Wave 2 — Physics Engine, Router, Closures, Calibrators & Academic Gating (`P-014`, `P-017`–`P-058`, `P-147`–`P-170`, `P-209`–`P-235`):** Fixed step-specific Davies `z_acid` + `A_DH(T)` + Malmberg–Maryott `water_dielectric(T)` + van 't Hoff `pKa(T)`, wired real `crossflow_u_m_s` & `stirrer_rpm` + Lévêque→Dittus–Boelter transition + adaptive Picard convergence, C¹ `effective_entry_radius` & continuous PFAS pre-micellar onset, balanced pH-7-anchored `amphoteric_site_charge` & positive-`zeta` sign preservation, dimensionless `r⁴` volumetric PSD weighting + per-node `eps_p(r_i)` Born grids, `-20.0` router hard eligibility masks + `R1` `lambda < 0.80` + Stage 0 physical-bound abstention, exact parallel defect law `p_def + (1 - p_def) * P_mix`, decoupled RO/NF closures & masked missing Abraham/surface features, eliminated `Z3 -> Z4` `X_d` clamp & `Z2 -> Router` `lambda` leakage, softplus sign-constrained `conditioned_zpc` + general `n_bands >= 2` monotone spline, and fixed all 3 gating crashes + unified `heatdraft/gating/` onto `heatdraft.physics.*` (`< 1.5 pp` parity vs `engine.py`).
- **Wave 3 — Conformal, Metrics, ML Baselines & Training Runners (`P-171`–`P-208`, `P-236`–`P-249`):** Fixed exact finite-sample split-conformal quantile (`split_conformal_quantile`) + NaN/OOB/empty guards, `metrics.py` shape/empty/`R²`/negative-band/14-char-IK/RFC-8259 `None` fixes, `ml_baselines.py` full physical feature parity + log-scaling + one-hot categoricals + missingness masks + T3/NaN filtering + MLP early stopping, `select_pfas_free_training_rows` (`P-173`: `133` Nature & `49` Unified TrOC rows excluded), Phase 1/2/3 commensurate early stopping (`P-174`, `P-179`, `P-199`), full 3-phase joint epoch budget (`P-186`), M7 LOMO `val_group_col` (`P-182`), 3-way ref-disjoint OOF calibrator & exact same-model split-conformal calibration (`P-149`, `P-171`, `P-172`), NFKC `Single_salt`/`Ions` dedup (`P-194`), ABI-safe versioned checkpoints (`P-176`, `P-200`), Suite D own-membrane surface props & interior monotonicity checks (`P-180`, `P-192`), and M8 unrounded Macro-5 MAE + low-`n` flags (`P-193`).
- **Wave 4 — CLI, Packaging, Caching, Strict JSON, Reports & Tests (`P-250`–`P-267`, `P-270`–`P-279`, `P-283`–`P-294`):** Fixed `cli.py` `StopIteration`, v2.0–v2.3 checkpoint loader, `--dataset`, `--row` bounds, `predict` subcommand, and strict `allow_nan=False` JSON across all runners; updated `pyproject.toml` (`2.3.0`, `scikit-learn`, `xgboost`, `heatdraft` script) and all subpackage `__init__.py` exports; added mtime-keyed in-process loader caching (`P-256`) and `Nature paper.xlsx` SHA-256 provenance (`P-257`); fixed `build_html_report.py` (`ML_CLOSURES_SPEC`, SVG legend wrap/auto-`y_max`/`NaN` safety, interior monotonicity audit, dynamic KPIs, portal numbering, `&amp;` MathJax escaping, live backticks, dynamic M9 section) and synced `EQUATION_SEQUENCE.md`.
- **Clean Benchmark Re-Runs (M2–M8) + M9 HeatDraft v2.4 (`coupled_tree_closures.py`, `run_m9_coupled_tree_v24.py`):** Regenerated all 10 metrics JSONs & checkpoints on the clean codebase (`exit 0`, zero `NaN`s). M9 v2.4 (`NO_ADDITIVE_RESIDUAL = True`, exact PyTorch-autograd sensitivities + ExtraTrees/XGBoost closures + OOD coupling gate + fold-safe Empirical-Bayes membrane priors + dedicated PFAS channel) achieves **#1 Overall MAE & #1 Macro-5 MAE** on both **19-fold LOMO (`13.28 / 18.62 pp`)** and **5-fold Reference CV (`13.39 / 20.45 pp`)**, **Molecule `12.63 / R² +0.485`** (`0–20%: 26.3 pp` #1 vs all ML), **PFAS `9.08 pp`** (zero gamma degradation), **`ρ(r_p)=0.9965`**, and **`0.00 pp`** interior pH & ionic-strength inversions.

### Remaining Open Items (Honest Status)
1. **Fundamental Membrane-Science Gaps (`P-001`–`P-012`, M10 Research Targets):** Coupled multicomponent salt transport & transmembrane potential (`P-001`), inter-lab coupon/operating-condition variance (`P-002`), Stern anion adsorption (`P-003`), pH/salinity pore swelling (`P-004`), and `P-005`–`P-012` — these explain the remaining seen-membrane Molecule CV (`12.63` vs XGB `11.34`) and Unseen-Ref Ions (`17.78` raw / `15.65` with M7c+ZPC vs RF `14.21`) gaps.
2. **Optional Workspace/Refactor Hygiene (`P-255`, `P-259`, `P-269`, `P-281`, `P-282`):** `runs/` gitignore policy, directory consolidation across `data/` vs `datasets/`, archival cleanup of `docs/`/`archive/`/`heatdraft-next-phase/`, and modularizing `build_html_report.py`.

## Executive Severity & Dimension Summary

*(Counts programmatically verified against every `P-001`–`P-294` entry below; `323/323` relative file links verified.)*

| Dimension / Subsystem | CRITICAL | HIGH | MEDIUM | LOW | MINUTE | Total |
|---|---:|---:|---:|---:|---:|---:|
| **1. Fundamental Physics & Scientific Modeling Gaps (Q1 Readiness)** | 2 | 7 | 3 | 0 | 0 | **12** |
| **2. Physics & Speciation Code Bugs (`heatdraft/physics/`)** | 4 | 10 | 8 | 4 | 2 | **28** |
| **3. Routing & Core Engine (`heatdraft/routing/`, `heatdraft/engine.py`)** | 3 | 6 | 5 | 2 | 2 | **18** |
| **4. Data Pipeline, Chemistry, Registry & Raw Corpora (`heatdraft/data/`, `evaluate_new_datasets.py`)** | 16 | 31 | 26 | 9 | 6 | **88** |
| **5. ML Closures & Post-Hoc Calibrators (`heatdraft/closures/`)** | 4 | 4 | 8 | 5 | 3 | **24** |
| **6. Training, Baselines & Evaluation Scripts (`heatdraft/training/`)** | 6 | 8 | 11 | 8 | 5 | **38** |
| **7. Strict Academic Gating Engine (`heatdraft/gating/`)** | 3 | 9 | 8 | 4 | 3 | **27** |
| **8. Metrics & Conformal Calibration (`heatdraft/eval/metrics.py`, `conformal.py`)** | 1 | 6 | 5 | 1 | 1 | **14** |
| **9. CLI, Packaging, Caching & Reproducibility (`cli.py`, `pyproject.toml`, `runs/`, `.gitignore`)** | 3 | 5 | 2 | 2 | 2 | **14** |
| **10. HTML Reports, Documentation & Workspace Hygiene (`build_html_report.py`, `*.md`, `docs/`)** | 0 | 6 | 8 | 5 | 1 | **20** |
| **11. Test Suite Coverage & Validity (`tests/`)** | 1 | 4 | 4 | 1 | 1 | **11** |
| **TOTAL (Deduplicated Unique Problems)** | **43** | **96** | **88** | **41** | **26** | **294** |

---

## 1. Fundamental Physics & Scientific Modeling Gaps (Beyond Code Bugs — Q1 Paper Blockers)

These are **structural physical and experimental-science limitations** of the current model formulation — even if every software bug in Sections 2–11 were fixed tomorrow, a Q1 membrane-science reviewer would still challenge these:

- **`P-001` [CRITICAL] — Single-ion trace-limit ENP instead of coupled multicomponent salt transport & transmembrane electric potential**
  - **Location:** [`heatdraft/physics/transport.py`](heatdraft/physics/transport.py#L180-L297), [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L347-L366)
  - **Issue:** In real NF/RO electrolyte transport (`Single_salt` and mixed-salt `Cation`/`Anion`), cation and anion fluxes are rigidly coupled by **zero-current electroneutrality** and a self-consistent **transmembrane diffusion/streaming electric potential** ($d\psi/dx$). HeatDraft solves single-solute trace-limit hindered ENP and reduces `Single_salt` (`MgCl2`, `Na2SO4`, `NaCl`) to a single co-ion, making it physically impossible to capture counter-ion steric coupling (`Mg²⁺` controlling `Cl⁻` rejection in `MgCl2`!) or Donnan co-transport **negative rejection** (`Cl⁻`/`NO3⁻` in mixed `SO4²⁻` brines).

- **`P-002` [CRITICAL] — Unmeasured operating & coupon-level confounding imposes an irreducible noise floor (`40–90 pp` duplicate label spread)**
  - **Location:** Cross-corpus physics & data structure (`Nature`, `Unified TrOCs`, `EST23 Ions`, `Single_salt`, `PFAS`)
  - **Issue:** Verified live across all loaded corpora: identical `(compound, membrane, pH, P)` tuples have inter-lab experimental rejection spreads up to **`90.6 pp`** in Nature (`12` groups `>40 pp`), **`71.7 pp`** in PFAS (`3` groups), **`63.2 pp`** in `Single_salt` (`22` groups), and **`44.8 pp`** in Ions (`3` groups). Commercial coupons of the same label (e.g., `NF270`) vary `±15–25%` in water permeance $A$, pore radius $r_p$, and surface charge across lots, compaction histories, and labs, while `Nature` has **100% missing** $T, I, J_w, u$ and `Unified TrOCs` has **100% missing** $I$ and **62% missing** $u$. Treating nominal datasheet priors as exact point inputs limits achievable accuracy and favors tree models that memorize lab/membrane quirks on shared-membrane splits.

- **`P-003` [HIGH] — No Stern-layer / specific anion adsorption charging isotherm on polyamide pores**
  - **Location:** [`heatdraft/physics/membrane_state.py`](heatdraft/physics/membrane_state.py#L55-L122)
  - **Issue:** Polyamide NF membranes (especially piperazine `NF270`) acquire a large fraction of their effective volume charge $X_d$ via **specific adsorption of anions** (`Cl⁻`, `SO4²⁻`, `PFOS⁻`, `HCO3⁻`) modeled by Freundlich/Langmuir isotherms ($X_d \propto I^n$), not just fixed `COOH`/`NH2` site dissociation. Relying solely on fixed-site amphoteric dissociation + fixed `zeta = -20 mV` mispredicts charge-vs-salinity behavior across `0.5–500 mM`.

- **`P-004` [HIGH] — No pH-, salinity-, or organic-swelling dependence of pore radius $r_p$**
  - **Location:** [`heatdraft/physics/membrane_state.py`](heatdraft/physics/membrane_state.py#L22-L33)
  - **Issue:** Electrostatic repulsion between deprotonated `COO⁻` groups at high pH and ionic-strength osmotic deswelling shift polyamide/loose-NF pore radius by `5–15%`, directly altering steric sieving in the sensitive `λ ∈ [0.6, 1.0]` transition region. HeatDraft models only mechanical pressure compaction.

- **`P-005` [HIGH] — No mechanistic organic-solute dipole / polarizability / H-bonding pore-wall partitioning model**
  - **Location:** [`heatdraft/physics/transport.py`](heatdraft/physics/transport.py#L118-L133), [`heatdraft/closures/zone_closures.py`](heatdraft/closures/zone_closures.py#L294-L315)
  - **Issue:** Neutral small polar/amphiphilic organics (`Z2_NF_NEUT`, `0–40%` rejection band) permeate via hydrated-pore H-bonding, dipole orientation in confined water, and polymer-matrix partitioning. HeatDraft currently lumps this into an empirical parallel matrix patch (`f_mat * P_mat`) + a heuristic `exp(0.25 * log10_K_m)` affinity factor rather than a true solvation/cavity-work partition law — directly causing the `16.01` vs. `11.48` Molecule-CV gap against XGBoost.

- **`P-006` [HIGH] — No module-scale axial recovery / bulk-concentration mass balance (`R_system` vs. local `R_obs`)**
  - **Location:** [`heatdraft/physics/transport.py`](heatdraft/physics/transport.py#L299-L315), [`heatdraft/physics/hydrodynamics.py`](heatdraft/physics/hydrodynamics.py#L84-L109)
  - **Issue:** `R_obs` is computed strictly at a single local differential element (`0%` recovery). Yet Tomsovic PFAS includes `206` pilot/spiral-wound rows and multi-element systems operating at `10–80%` water recovery, where feed concentration increases axially along the module and shifts system rejection substantially below local rejection.

- **`P-007` [HIGH] — Zero physical fouling / NOM–DOC–Ca²⁺ complexation model despite loading `doc_mg_l` on 99% of PFAS rows**
  - **Location:** [`heatdraft/engine.py`](heatdraft/engine.py#L147), [`heatdraft/closures/zone_closures.py`](heatdraft/closures/zone_closures.py#L319)
  - **Issue:** `doc_mg_l` is measured on `99%` of Tomsovic PFAS rows (`1%` missing) and drives real fouling-layer pore narrowing, charge modification, and `Ca²⁺`–NOM–PFAS co-rejection, yet NEVER enters any physical equation (only an unmasked neural scalar `doc_norm` in `zone_closures.py`).

- **`P-008` [HIGH] — No chemical degradation / pH-hydrolysis / apparatus-adsorption domain guard**
  - **Location:** [`heatdraft/gating/conditions.py`](heatdraft/gating/conditions.py#L62-L97), [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L397-L497)
  - **Issue:** Base-catalyzed hydrolysis (e.g., organophosphate `Malathion` and carbamate `Carbofuran` at `pH 10` in Zenodo 2025, yielding `0%` apparent rejection on dense `SW30HR` RO!) and non-membrane tubing/cell losses are treated as physical membrane permeation, driving negative $R^2$ (`-0.15` to `-0.40`) across all models on Zenodo 2025.

- **`P-009` [HIGH] — Shared global `#1A` pore-size closure creates a fundamental Ions↔PFAS coupling instability**
  - **Location:** [`heatdraft/closures/zone_closures.py`](heatdraft/closures/zone_closures.py#L225-L234), [`heatdraft/training/run_m8_5band_recovery.py`](heatdraft/training/run_m8_5band_recovery.py#L130-L190)
  - **Issue:** Widening shared `#1A` pore bounds to `±0.72` log (`2.5 nm`) caused `γ=0.50` to win on Unseen-Ref Ions (`13.03`, $R^2=+0.576$) while collapsing on Unseen-Ref PFAS (`9.76`, $R^2=-0.384$), whereas `γ=0.75` flipped completely (`7.33` / `+0.198` on PFAS, `18.90` on Ions). Pore size is coupled globally across chemically distinct training regimes instead of being anchored to coupon-level hydraulic permeability & reference-salt rejection $r_p(A, R_{\text{NaCl}})$.

- **`P-010` [MEDIUM] — Missing electrolyte activity coefficients & Pitzer/Debye–Hückel osmotic non-ideality at high salinity**
  - **Location:** [`heatdraft/physics/hydrodynamics.py`](heatdraft/physics/hydrodynamics.py#L66-L81), [`heatdraft/physics/transport.py`](heatdraft/physics/transport.py#L99-L115)
  - **Issue:** Ideal Donnan equilibrium assumes $\gamma_i^{\text{pore}} / \gamma_i^{\text{bulk}} = 1$ and constant $\phi_{\text{osm}} = 0.93$, which breaks down above `100 mM` and for divalent/trivalent electrolytes (`SO4²⁻`, `Mg²⁺`, `Ca²⁺`, `Al³⁺`) and 80–150 bar HPRO brines (`Single_salt`).

- **`P-011` [MEDIUM] — `NO_ADDITIVE_RESIDUAL = True` architectural claim is partially undermined by `conditioned_zpc` and 49-parameter post-hoc `20%-Band` splines**
  - **Location:** [`heatdraft/closures/zone_calibrator.py`](heatdraft/closures/zone_calibrator.py#L10-L250)
  - **Issue:** While the core physics engine has no additive residual, attaching a 35-parameter `conditioned_zpc` (adding unconstrained `tanh(u @ w)` directly to `logit(R)`) or 49-parameter per-zone monotone spline on output rejection acts as a post-hoc black-box remapping of $R_{\text{phys}}$ that Q1 reviewers will challenge as violating the pure-constitutive-closure design contract.

- **`P-012` [MEDIUM] — Missing systematic ablation & sensitivity study proving ML closures learn physically identifiable parameters (vs. compensating for upstream bugs)**
  - **Location:** Training & evaluation suite (`M3`–`M8`)
  - **Issue:** Because upstream inputs had 2× radius errors (`P-093`/`P-109`), 2–3× diffusivity discontinuities (`P-070`), and 9.1% speciation errors (`P-013`), trained closures (`r_p`, `r_sol`, `X_d`, `f_mat`, `eps*`) partially absorbed **bug compensation** rather than pure physical constitutive refinement. All prior learned-parameter claims (e.g., `r_p` Spearman $\rho=0.996$ with NF270 surface properties cloned onto all 12 membranes!) must be re-verified after bug fixes.

---

## 2. Physics & Speciation Code Bugs (`heatdraft/physics/`)

### CRITICAL

- **`P-013` [CRITICAL] — Massive speciation charge inversion & dianion corruption (`137 / 1,501 = 9.1%` of Nature rows wrong)**
  - **Location:** [`heatdraft/physics/speciation.py`](heatdraft/physics/speciation.py#L60-L106)
  - **Root Cause:** Without an explicit acid/base/ampholyte type flag, `multiprotic_speciation` uses broken heuristics:
    1. `L94`: `is_base = reported_charge > 0.05` misclassifies neutral/weak bases (`Urea`, `Aniline`, `MTBE`, `Nitrobenzene`, `Aminopyrine`, `Dimethyl phthalate`, `Dibutyl phthalate`, `Antipyrine`, `Simazine`) as monoprotic **ACIDS**, flipping all of them into **`z_bar = -1.0` ANIONS** at pH 7 (routed to `Z3_COION` -> `90–98%` predicted rejection instead of `0–30%`).
    2. `L80`: `is_amphoteric = (reported_charge > -0.5) | ((pka_lo < 5.5) & (pka_hi > 6.5))` turns **Sulfamethoxazole** (`pKa 1.60, 5.70`) and **Sulfamethizole** (`pKa 2.10, 5.30`) into **`-1.95 / -1.98` DIANIONS** (the #1 and #2 worst M6c `20–40%` LOMO outliers!), turns **Naproxen** & **Norfloxacin** into **`-2.00 / -1.92` DIANIONS**, turns neutral **Hydrochlorothiazide** into a **`+0.89` CATION**, turns anionic **Salicylic acid** (`pH 8`) into **`0.00` NEUTRAL**, and cannot represent dibasic (`+2, +1, 0`) or disulfonic (`1,5-naphthalenedisulfonic acid`, `-2 -> -1`) solutes.

- **`P-014` [CRITICAL] — Real measured cross-flow velocity `crossflow_u_m_s` completely ignored; turbulent Dittus-Boelter missing**
  - **Location:** [`heatdraft/physics/hydrodynamics.py`](heatdraft/physics/hydrodynamics.py#L21-L62), [`heatdraft/engine.py`](heatdraft/engine.py#L111-L195)
  - **Root Cause:** `mass_transfer_coefficient` takes no velocity or RPM input, hardcodes laminar flat-sheet `u = 0.50 m/s, d_h = 1.5 mm, L = 0.06 m`, and never implements turbulent Dittus-Boelter (`Re >= 2100`), throwing away `846` measured ES&T 2024 velocities.

- **`P-015` [CRITICAL] — Davies `pKa` correction hardcodes `z_acid = 0.0` for BOTH `pka1` and `pka2`**
  - **Location:** [`heatdraft/physics/speciation.py`](heatdraft/physics/speciation.py#L26-L42)
  - **Root Cause:** Gives the **exact opposite sign** for protonated bases (`z_acid = +1 -> +1` instead of `-1`) and is **3× too small** for 2nd diacid dissociations (`z_acid = -1 -> -3` instead of `-1`).

- **`P-016` [CRITICAL] — `effective_entry_radius` shrinks spherical inorganic ions by up to `-29%` & leaks `4.2%` on perfect spheres (`asphericity = 1.0`)**
  - **Location:** [`heatdraft/physics/fluid_solute.py`](heatdraft/physics/fluid_solute.py#L50-L68) + [`heatdraft/eval/evaluate_new_datasets.py`](heatdraft/eval/evaluate_new_datasets.py#L66-L68)
  - **Root Cause:** Passing `r_bare` as `r_min_proj_m` and `r_hyd/r_bare` as `asphericity` (`5.0` for `Mg²⁺`) activates the rod-entry formula, shrinking spherical `Mg²⁺` from `0.428 -> 0.303 nm` (`-29%`) even in Pure Physics (explaining the unannounced `24.91 -> 23.10` Pure Physics Ion shift between M6 and M7). Also `sigmoid((1.0 - 1.5)/0.25) = 0.1192` leaks `4.2%` weight on perfect spheres.

### HIGH

- **`P-017` [HIGH] — Temperature-independent bulk water dielectric permittivity `eps_b = 78.36` across all stages (~18% error across `5–45 °C`)**
  - **Location:** [`heatdraft/physics/speciation.py`](heatdraft/physics/speciation.py#L148), [`heatdraft/physics/membrane_state.py`](heatdraft/physics/membrane_state.py#L48), [`heatdraft/physics/transport.py`](heatdraft/physics/transport.py#L141)

- **`P-018` [HIGH] — PFAS micellisation dead zone `(0.1 * CMC, 1.0 * CMC]`**
  - **Location:** [`heatdraft/physics/fluid_solute.py`](heatdraft/physics/fluid_solute.py#L88-L106)
  - **Root Cause:** `mic_active` triggers at `c > 0.1 * CMC`, yet `f_mono = clamp(CMC / c, max=1.0)` equals `1.0` for all `c <= CMC` -> zero physical effect throughout `(0.1 CMC, 1.0 CMC]`.

- **`P-019` [HIGH] — `amphoteric_site_charge` breaks `X_d(IEP) = 0` for positively charged membranes (`IEP >= 8.5`) and blows up `10×` for `IEP > 7.0`**
  - **Location:** [`heatdraft/physics/membrane_state.py`](heatdraft/physics/membrane_state.py#L55-L78)

- **`P-020` [HIGH] — `effective_membrane_charge` discards measured positive `zeta_mV` sign (`torch.abs`) & scales `X_d ~ sqrt(I)` at constant `zeta`**
  - **Location:** [`heatdraft/physics/membrane_state.py`](heatdraft/physics/membrane_state.py#L94-L122)

- **`P-021` [HIGH] — `hagen_poiseuille_thickness` mixes compacted `r_p(P)` with uncompacted `A(T)` (makes membrane look thinner under pressure)**
  - **Location:** [`heatdraft/physics/membrane_state.py`](heatdraft/physics/membrane_state.py#L36-L42), [`heatdraft/engine.py`](heatdraft/engine.py#L279)

- **`P-022` [HIGH] — `psd_hindered_pore_passage` freezes `Phi_D`, `Phi_B`, `Phi_im`, `dx/eps`, `J_w` across PSD nodes and weights by `r²` instead of Hagen–Poiseuille `r⁴`**
  - **Location:** [`heatdraft/physics/transport.py`](heatdraft/physics/transport.py#L219-L297)

- **`P-023` [HIGH] — `transient_sorption_apparent_rejection` omits `|z_bar| < 0.30` gate (fires on charged hydrophobic anions across 100% of ES&T 2024)**
  - **Location:** [`heatdraft/physics/transport.py`](heatdraft/physics/transport.py#L318-L344)

- **`P-024` [HIGH] — Hard clamping `P_int <= 1.0` and `R_final >= 0.0` makes physical negative rejection impossible**
  - **Location:** [`heatdraft/physics/transport.py`](heatdraft/physics/transport.py#L296), [`heatdraft/engine.py`](heatdraft/engine.py#L459)

- **`P-025` [HIGH] — `coupled_water_flux` hardcodes `sigma_salt = 0.85` even for loose NF (`0.15–0.45`) and clamps `net_dp >= 100 Pa` (masks osmotic stall)**
  - **Location:** [`heatdraft/physics/hydrodynamics.py`](heatdraft/physics/hydrodynamics.py#L87-L108)

- **`P-026` [HIGH] — `log_d_at_ph` flat-clamps outside `[5.5, 7.4]` instead of Henderson–Hasselbalch extrapolation (contradicts docstring)**
  - **Location:** [`heatdraft/physics/speciation.py`](heatdraft/physics/speciation.py#L115-L143)

### MEDIUM

- **`P-027` [MEDIUM] — `stokes_radius_at_T` algebraically cancels `T` and `mu(T)` when fed `bulk_diffusivity_at_T` (no hydration-shell thermal contraction)**
  - **Location:** [`heatdraft/physics/fluid_solute.py`](heatdraft/physics/fluid_solute.py#L36-L47)

- **`P-028` [MEDIUM] — `water_density` assumes 1:1 NaCl molar mass (`58.44 g/mol`) for salinity mass fraction**
  - **Location:** [`heatdraft/physics/fluid_solute.py`](heatdraft/physics/fluid_solute.py#L24-L33)

- **`P-029` [MEDIUM] — Zwitterion `z_rms` docstring-vs-code contradiction (`sqrt(2)` claimed vs. `1.0` implemented, 2× lower Born energy)**
  - **Location:** [`heatdraft/physics/speciation.py`](heatdraft/physics/speciation.py#L47) (`L47` vs. `L87`)

- **`P-030` [MEDIUM] — `background_osmotic_pressure` assumes 1:1 electrolyte (`2 * I * R * T`), overestimating divalent `MgSO4` osmotic pressure by `4×`**
  - **Location:** [`heatdraft/physics/hydrodynamics.py`](heatdraft/physics/hydrodynamics.py#L66-L81)

- **`P-031` [MEDIUM] — Fixed 8-step Picard loop in `coupled_water_flux` with no convergence check or residual guard**
  - **Location:** [`heatdraft/physics/hydrodynamics.py`](heatdraft/physics/hydrodynamics.py#L84-L109)

- **`P-032` [MEDIUM] — `water_permeability_at_T` ASTM TCF has derivative kink at `298.15 K` and applies FilmTec polyamide constants (`2640/3020`) to CA/SPES/RC**
  - **Location:** [`heatdraft/physics/fluid_solute.py`](heatdraft/physics/fluid_solute.py#L71-L85)

- **`P-033` [MEDIUM] — `image_force_partition` double-gated (`sigmoid` at `10 mM` in `transport.py` + hard cut in `gating/`)**
  - **Location:** [`heatdraft/physics/transport.py`](heatdraft/physics/transport.py#L155-L175)

- **`P-034` [MEDIUM] — `transient_sorption_apparent_rejection` hardcodes `m_mem / A_m = 0.05 kg/m²` for all membranes**
  - **Location:** [`heatdraft/physics/transport.py`](heatdraft/physics/transport.py#L318-L344)

### LOW & MINUTE

- **`P-035` [LOW] — `two_interface_donnan_transport_factor` has slope discontinuity at `log_phi = 0` (`1.0` vs. `0.5 * beta_ci`)** — [`heatdraft/physics/transport.py`](heatdraft/physics/transport.py#L99-L115)
- **`P-036` [LOW] — `debye_length_m` silently clamps `I = 0` to `0.05 mol/m³` (`lambda_D = 43.2 nm` instead of `~300 nm` in DI water)** — [`heatdraft/physics/speciation.py`](heatdraft/physics/speciation.py#L146-L157)
- **`P-037` [LOW] — Van 't Hoff temperature `pKa(T)` specified in `EQUATION_SEQUENCE.md:L50` is never implemented** — [`heatdraft/physics/speciation.py`](heatdraft/physics/speciation.py#L26-L42)
- **`P-038` [LOW] — `compacted_pore_radius` hardcodes elastic modulus `E = 2.0e7 Pa` across loose NF and 150-bar HPRO** — [`heatdraft/physics/membrane_state.py`](heatdraft/physics/membrane_state.py#L22-L33)
- **`P-039` [MINUTE] — `donnan_partition` in `transport.py` is unused by `engine.py` (dead import at `engine.py:L60`)** — [`heatdraft/physics/transport.py`](heatdraft/physics/transport.py#L82-L96)
- **`P-040` [MINUTE] — `precompute_psd_steric_grid` reallocates 11-node `torch.linspace` grid every forward pass instead of caching buffer** — [`heatdraft/physics/transport.py`](heatdraft/physics/transport.py#L219-L253)

---

## 3. Routing & Core Engine (`heatdraft/routing/`, `heatdraft/engine.py`)

### CRITICAL

- **`P-041` [CRITICAL] — `SequentialMembraneEngine` completely bypasses Stage 0 physical domain bounds & academic gating**
  - **Location:** [`heatdraft/engine.py`](heatdraft/engine.py#L99-L195), [`heatdraft/routing/router.py`](heatdraft/routing/router.py#L63)
  - **Root Cause:** Verified live: ALL 6 physically impossible inputs return `abstain = False` and emit confident predictions (`pH=99 -> 99.70%`, `T=500K -> 86.17%`, `P=NaN & Jw=NaN -> 99.48%`, `P=-5 bar -> 2.25%`, `I=0 -> 76.70%`, `MW=0 -> 85.37%`). `dataframe_to_batch` silently fabricates 25+ missing inputs; `heatdraft/gating/` is never called by `engine.py` or training.

- **`P-042` [CRITICAL] — Router softmax leaks up to `27.5%` weight into physically inactive routes (`R6 PFAS`, `R1 RO`, etc.)**
  - **Location:** [`heatdraft/routing/router.py`](heatdraft/routing/router.py#L79-L94)
  - **Root Cause:** Inactive routes receive logit `0.0` (not `-inf`/`-20`), so `softmax(logits / 0.5)` leaks up to `5.3%` into `R6 (PFAS)` on non-PFAS organics, `2.9%` into `R1 (RO)` on NF membranes, and up to `27.5%` combined inactive leakage for charged solutes at low `xi` (`min_dom_w = 0.286` on Nature).

- **`P-043` [CRITICAL] — Dual-engine divergence: `SequentialMembraneEngine` vs. `GatedSequentialSimulator` diverge by up to `17.95 pp` on identical Nature rows**
  - **Location:** [`heatdraft/engine.py`](heatdraft/engine.py#L220-L524) vs. [`heatdraft/gating/executor.py`](heatdraft/gating/executor.py#L129-L433)
  - **Root Cause:** Verified live on 100 Nature rows (pure textbook physics on both): `MAE = 3.04 pp`, `Max = 17.95 pp`, `19/100` rows diverge `> 5 pp`, `4/100 > 15 pp`; on Row 1 (`Caprolactam/AK`), `engine = 90.57%` lies completely outside `GatedSequentialSimulator`'s admissible interval `(92.05%, 95.45%)`.

### HIGH

- **`P-044` [HIGH] — Undocumented `0.25 * (1 - w[:, 5])` defect floor formula contradicts `EQUATION_SEQUENCE.md` & `build_html_report.py`** — [`heatdraft/engine.py`](heatdraft/engine.py#L459)
- **`P-045` [HIGH] — `router.py:L74` threshold (`lambda < 1.05`) contradicts its own docstring (`L5`) and `EQUATION_SEQUENCE.md:L110` (`lambda < 0.8`)** — [`heatdraft/routing/router.py`](heatdraft/routing/router.py#L74)
- **`P-046` [HIGH] — `router.py:L89-L90` (`R7`) contradicts its own comment (`neutral non-PFAS`) and leaks large charged & PFAS solutes into `R7`** — [`heatdraft/routing/router.py`](heatdraft/routing/router.py#L89-L90)
- **`P-047` [HIGH] — `dataframe_to_batch` silently casts `NaN`/`"False"` strings in `is_pfas` and `identity_valid` to `True`** — [`heatdraft/engine.py`](heatdraft/engine.py#L168)
- **`P-048` [HIGH] — `.item()` CPU syncs and `> 1e-3` conditional branches inside `forward()` break `torch.compile`, ONNX export, and exact gradients** — [`heatdraft/engine.py`](heatdraft/engine.py#L361-L441)
- **`P-049` [HIGH] — `router.py:L63` never implements severe-OOD abstention despite docstring & `EQUATION_SEQUENCE.md:L109`** — [`heatdraft/routing/router.py`](heatdraft/routing/router.py#L63)

### MEDIUM, LOW & MINUTE

- **`P-050` [MEDIUM] — `dataframe_to_batch` silently maps unknown/`NaN` categoricals to arbitrary defaults (`MEM_TIGHT_NF`, `CELL_UNKNOWN`, `none`)** — [`heatdraft/engine.py`](heatdraft/engine.py#L173-L192)
- **`P-051` [MEDIUM] — `batch["r_stokes_25_m"]` is loaded yet ignored by Stage 1 (which recomputes `r_s` from `D_T`)** — [`heatdraft/engine.py`](heatdraft/engine.py#L115)
- **`P-052` [MEDIUM] — `zone_id` misassigns charged solutes at `X_d == 0` (IEP) to `Z3_COION`** — [`heatdraft/engine.py`](heatdraft/engine.py#L451-L452)
- **`P-053` [MEDIUM] — `ledger["Phi_D"]`/`Phi_B`/`Phi_im` reflect only one branch overwrite order rather than route-weighted effective factors** — [`heatdraft/engine.py`](heatdraft/engine.py#L500-L502)
- **`P-054` [MEDIUM] — `router.py:L93` hard-clamps `log_beta` to `[-0.5, 0.5]` (zero gradient at boundary when `learnable_sharpness=True`)** — [`heatdraft/routing/router.py`](heatdraft/routing/router.py#L93)
- **`P-055` [LOW] — `dataframe_to_batch` forces `float32`, losing precision on `1e-12`–`1e-10` SI quantities & blocking `float64` verification** — [`heatdraft/engine.py`](heatdraft/engine.py#L100-L103)
- **`P-056` [LOW] — `NO_ADDITIVE_RESIDUAL` asserted only in `__init__`, never re-checked in `forward()`** — [`heatdraft/engine.py`](heatdraft/engine.py#L217-L218)
- **`P-057` [MINUTE] — Dead imports `donnan_partition` (`L60`) and `ACTIVE_ROUTES` (`L71`) in `engine.py`** — [`heatdraft/engine.py`](heatdraft/engine.py#L60)
- **`P-058` [MINUTE] — `engine.py:L1-L12` docstring omits Stage 0 and 7-zone `zone_id` assignment** — [`heatdraft/engine.py`](heatdraft/engine.py#L1-L12)

---

## 4. Data Pipeline, Chemistry, Membrane Registry & Raw Corpora (`heatdraft/data/`, `evaluate_new_datasets.py`)

### 4A. Canonical Schema (`heatdraft/data/schema.py`)

- **`P-059` [CRITICAL] — `identity_valid.astype(bool)` silently converts `NaN` and `"False"` strings to `True` & permits empty `smiles`/`inchikey` when `identity_valid=True`** — [`heatdraft/data/schema.py`](heatdraft/data/schema.py#L137-L140)
- **`P-060` [HIGH] — Target `rejection_frac` (`[0, 1]`), `flux_measured_m_s` (LMH = `3.6e6×` error!), and 15+ SI columns have ZERO range/unit validation** — [`heatdraft/data/schema.py`](heatdraft/data/schema.py#L77)
- **`P-061` [HIGH] — Silent coercion of non-numeric garbage strings (`"10 bar"`, `"N/A"`) and silent pass on 100%-`NaN` columns** — [`heatdraft/data/schema.py`](heatdraft/data/schema.py#L125-L128)
- **`P-062` [HIGH] — `pressure_pa` upper bound (`120 bar`) fails on real `150 bar` HPRO rows in `EST23_SingleSalt` (`19` rows `> 65 bar`)** — [`heatdraft/data/schema.py`](heatdraft/data/schema.py#L120)
- **`P-063` [MEDIUM] — Categorical domain checks silently ignore `NaN`/`None` values (allowing 100% `NaN` in `membrane_class`/`input_tier`/`cell_type`)** — [`heatdraft/data/schema.py`](heatdraft/data/schema.py#L99-L110)
- **`P-064` [MEDIUM] — Missing categorical validation for `membrane_material`, `pfas_headgroup`, and all provenance columns** — [`heatdraft/data/schema.py`](heatdraft/data/schema.py#L45)
- **`P-065` [MEDIUM] — No uniqueness check on `row_id` and no non-null check on CV grouping columns (`reference`, `inchikey`, `membrane_name`)** — [`heatdraft/data/schema.py`](heatdraft/data/schema.py#L14-L17)
- **`P-066` [LOW] — Overly loose/restrictive bounds (`d_bulk <= 1e-8` misses 216 inflated rows; `mw >= 10` rejects `Li+`/`Be2+`; `I <= 2000` rejects hypersaline RO while allowing `0.0`)** — [`heatdraft/data/schema.py`](heatdraft/data/schema.py#L113-L124)
- **`P-067` [LOW] — Schema drift: `crossflow_u_m_s` absent from `REQUIRED_COLUMNS`; `surface_energy_j_m2` required/validated yet 0% used in physics or closures** — [`heatdraft/data/schema.py`](heatdraft/data/schema.py#L61)
- **`P-068` [MINUTE] — Unused imports `math` and `numpy as np` (`L5, L8`) and early return on missing columns hiding range errors (`L90-L93`)** — [`heatdraft/data/schema.py`](heatdraft/data/schema.py#L5-L8)

### 4B. Chemistry & RDKit Processing (`heatdraft/data/chemistry.py`)

- **`P-069` [CRITICAL] — Salt/hydrate stripping runs BEFORE MW validation, falsely invalidating `51` valid rows to `T3` abstention (`48` ES&T 2024 + `3` PFAS `PFBS_K`)** — [`heatdraft/data/chemistry.py`](heatdraft/data/chemistry.py#L159-L194)
- **`P-070` [CRITICAL] — `harmonize_diffusivity_si` `3.0×` cutoff bisects a systematically `~3.6×`-inflated 817-row Nature diffusivity population, turning `93` TrOC rows (`76` Nature) into sub-atomic particles (`r_stokes = 0.055–0.098 nm`!)**
  - **Location:** [`heatdraft/data/chemistry.py`](heatdraft/data/chemistry.py#L226-L254)
  - **Root Cause:** Verified live: `216` Nature rows (`D_raw / D_HL ∈ [1.95, 3.00]`) are accepted as `"measured_m2_s_fixed"` with `D = 2.5–4.5e-9 m²/s` (faster than water self-diffusion!), shrinking `Formaldehyde` to `0.055 nm`, `Acetic acid` to `0.062 nm`, `Ethanol` to `0.067 nm`, `Chloroform` (`MW 119`) to `0.079 nm`, `1,4-Dioxane` to `0.087 nm`, `CCl4` (`MW 154`) to `0.094 nm` — directly corrupting the `0–40%` `Z2` neutral regime!
- **`P-071` [HIGH] — Textbook LeBas molar volume formula uses `-6.0` (3-ring) instead of `-15.0` (6-ring), systematically overestimating every aromatic ring by `+9 cm³/mol` (`+18..27` on multi-ring drugs), plus wrong O/N/macrocycle/unmapped-element terms** — [`heatdraft/data/chemistry.py`](heatdraft/data/chemistry.py#L42-L53)
- **`P-072` [HIGH] — `_largest_cf2_chain` breaks on branched `-CF-` (`OBS`, 9 rows -> `is_pfas=False`), ether-PFAS (`PFMOPrA`, 31 rows -> `is_pfas=False`; miscounts `HFPO-DA`/`DONA`), violates OECD 2021 `n_cf2 >= 1` rule, and counts component vertices instead of longest chain** — [`heatdraft/data/chemistry.py`](heatdraft/data/chemistry.py#L71-L100)
- **`P-073` [HIGH] — `_strip_salts_hydrates` fails to neutralize charges (`[nH+]`, `[s+]`, `[O-]`, corrupting `InChIKey`/`MolLogP`/`TPSA`), can pick heavy counterions over analyte, and lacks sanitization error guard** — [`heatdraft/data/chemistry.py`](heatdraft/data/chemistry.py#L63-L68)
- **`P-074` [HIGH] — `_pfas_headgroup` SMARTS match esters/anhydrides/furans, hide ether-carboxylates, miss phosphonates/zwitterions/FTOHs, and recompile every row** — [`heatdraft/data/chemistry.py`](heatdraft/data/chemistry.py#L103-L114)
- **`P-075` [MEDIUM] — `if not repaired` skips MW validation on repaired rows; `max(20.0, 0.10 * rep)` allows `33–67%` MW error on 30–60 Da organics** — [`heatdraft/data/chemistry.py`](heatdraft/data/chemistry.py#L192)
- **`P-076` [MEDIUM] — Emits only isomeric SMILES and 27-char InChIKey (no 14-char connectivity block), breaking cross-corpus molecule joins** — [`heatdraft/data/chemistry.py`](heatdraft/data/chemistry.py#L195-L196)
- **`P-077` [MEDIUM] — `max(molar_volume_cm3_mol, 10.0)` silently propagates `NaN` in Python** — [`heatdraft/data/chemistry.py`](heatdraft/data/chemistry.py#L222)
- **`P-078` [MEDIUM] — `stokes_einstein_radius_m` lacks `<= 0`/`NaN` guards (`ZeroDivisionError`/negative radii); uncaught `ValueError` & `x == x` accepting `±inf`** — [`heatdraft/data/chemistry.py`](heatdraft/data/chemistry.py#L176)
- **`P-079` [LOW] — `COMPOUND_SYNONYMS` covers only 3 compounds (misses `Propanolol`/`Propranolol`, `PFOS`, `PFOA`); `normalize_compound_name` turns `None`/`NaN` into `"nan"`; assumes all reported `D` at 25 °C** — [`heatdraft/data/chemistry.py`](heatdraft/data/chemistry.py#L35-L60)
- **`P-080` [LOW] — RDKit emits `20` stderr warnings (`not removing hydrogen atom without neighbors`) on every load** — [`heatdraft/data/chemistry.py`](heatdraft/data/chemistry.py#L157-L162)
- **`P-081` [MINUTE] — Dead entry `"benzylalcohol"` in `VERIFIED_SMILES_REPAIRS`, dead variable `needs_repair`, and missing `None` guard on `target_mol`** — [`heatdraft/data/chemistry.py`](heatdraft/data/chemistry.py#L28)

### 4C. Membrane Registry (`heatdraft/data/membrane_registry.py`)

- **`P-082` [CRITICAL] — Missing aliases (`"DESAL5DK"`, `"DL"`, `"ESPA"`, `"DURACIDNF"`) silently drop `127` rows to generic `tight-NF` priors (`36/120 = 30%` of Zenodo 2025 + `79` `DL` Ions + `3` `ESPA` RO + `9` `Duracid NF`)** — [`heatdraft/data/membrane_registry.py`](heatdraft/data/membrane_registry.py#L117-L135)
- **`P-083` [HIGH] — Duplicate canonical names for physically identical membranes leak across LOMO CV folds & carry contradictory IEPs/radii (`TFC-SR2`/`SR2`, `Desal51HL` IEP 2.3 vs `HL` IEP 4.0, `BW30`/`BW400`/`BW440`, `XLE`/`XLE440`)** — [`heatdraft/data/membrane_registry.py`](heatdraft/data/membrane_registry.py#L60-L91)
- **`P-084` [HIGH] — Substring collision `"RO" in t` misclassifies `"Aromatic PA"`, `"Crosslinked"`, `"Hydrophilic"` as `"RO"`** — [`heatdraft/data/membrane_registry.py`](heatdraft/data/membrane_registry.py#L141)
- **`P-085` [HIGH] — Multiple substring collisions in `infer_material` (`"pa"`, `"ps"`, `"ca"`) & unreachable `"rc"` / `"unknown"` classes (`"regenerated cellulose"` -> `"ca"`)** — [`heatdraft/data/membrane_registry.py`](heatdraft/data/membrane_registry.py#L152-L162)
- **`P-086` [HIGH] — `classify_membrane_class` misclassifies unseen RO membranes as `"tight-NF"` whenever `mwco_da` is supplied without `mem_type`; `a_pwp < 4.5` misclassifies high-flux RO (`XLE`, `ESPA3`, `AK`) as NF; accepts `0`/`±inf`** — [`heatdraft/data/membrane_registry.py`](heatdraft/data/membrane_registry.py#L138-L149)
- **`P-087` [MEDIUM] — Registry entries contradict docstring MWCO boundaries (`NF200`/`NF70` labeled `loose-NF` despite `MWCO 180–200`; `ESPA1`/`X20`/`CK` RO with `MWCO 200–225`)** — [`heatdraft/data/membrane_registry.py`](heatdraft/data/membrane_registry.py#L56-L57)
- **`P-088` [MEDIUM] — Misspelled canonical name `"Crosslined_RC"` (missing `k`) with no alias for `"Crosslinked_RC"`** — [`heatdraft/data/membrane_registry.py`](heatdraft/data/membrane_registry.py#L74)
- **`P-089` [MEDIUM] — Imprecise aliases collapse distinct commercial membranes (`SW30 -> SW30XLE`, `LFC3 -> LFC1`, `CPA2 -> CPA3`)** — [`heatdraft/data/membrane_registry.py`](heatdraft/data/membrane_registry.py#L132-L134)
- **`P-090` [MEDIUM] — `lookup_membrane` accepts `+inf` and leaves unseen-membrane `rp_nm`/`sigma_star`/`delta_m_nm` uncoupled from provided `MWCO`/`PWP`** — [`heatdraft/data/membrane_registry.py`](heatdraft/data/membrane_registry.py#L196-L205)
- **`P-091` [LOW] — Code values contradict inline `source` citations (`TFC-SR2` `0.50 vs 0.52`, `TS80` `0.40 vs 0.42`); `_norm_key(None/NaN)` fabricates a `"tight-NF"` membrane named `"nan"`** — [`heatdraft/data/membrane_registry.py`](heatdraft/data/membrane_registry.py#L60)
- **`P-092` [MINUTE] — Dead no-op self-alias `"TFCSR2": "TFCSR2"`** — [`heatdraft/data/membrane_registry.py`](heatdraft/data/membrane_registry.py#L131)

### 4D. Primary Loaders (`heatdraft/data/loaders.py`)

- **`P-093` [CRITICAL] — Factor-of-2× radius error across ALL `1,501` rows of `Nature paper.xlsx` (`0.5 * min_proj_a` halves already-radius ChemAxon values, verified via RDKit 3D conformers!)** — [`heatdraft/data/loaders.py`](heatdraft/data/loaders.py#L118-L122)
- **`P-094` [CRITICAL] — Maps Tomsovic `total_partial_charge` (`-0.516..-0.253`) into formal `reported_charge`, inverting cationic `PFBSAm` (`17` rows) into `-1.0` anions** — [`heatdraft/data/loaders.py`](heatdraft/data/loaders.py#L389)
- **`P-095` [HIGH] — Silent pH guessing (`7.0`) on `377` Tomsovic PFAS rows (`15%` of corpus) with zero provenance column (treated downstream as `MEASURED`)** — [`heatdraft/data/loaders.py`](heatdraft/data/loaders.py#L414)
- **`P-096` [HIGH] — PFAS `n_cf2` & `pfas_headgroup` fallbacks misclassify `40+` Tomsovic rows (`PFMOPrA` 31, `OBS` 9) and subtract `1` from carbons for sulfonates & telomers** — [`heatdraft/data/loaders.py`](heatdraft/data/loaders.py#L338-L352)
- **`P-097` [HIGH] — Silent pressure synthesis `p_pa = flux_m_s / a_si` ignores temperature TCF (~2× viscosity swing) and osmotic pressure, with zero provenance (`33` PFAS rows still `NaN`)** — [`heatdraft/data/loaders.py`](heatdraft/data/loaders.py#L313-L315)
- **`P-098` [HIGH] — Inflates ALL `1,501` Nature rows from `T2` to `T1` by falsely treating registry prior `A` as `has_measured_a=True` (contradicts `L362`)** — [`heatdraft/data/loaders.py`](heatdraft/data/loaders.py#L159)
- **`P-099` [HIGH] — Pervasive silent priors (`298.15 K`, `10 mM`, `0.0 mM Ca²⁺`) and `973` DI-water PFAS rows clamped `0.0 -> 0.05 mM` while tagged `"measured"`** — [`heatdraft/data/loaders.py`](heatdraft/data/loaders.py#L214-L218)
- **`P-100` [HIGH] — `_infer_cell_type` keyword precedence bug (`"module"` beats `"cross"`/`"flat"`) and `206` `"Pilot"` PFAS rows dropped to `"unknown"`** — [`heatdraft/data/loaders.py`](heatdraft/data/loaders.py#L48-L56)
- **`P-101` [MEDIUM] — Fragile type-dependent `LOQ` censoring check (`== 1` vs `str(row["LOQ"]) != "1"` breaks if float `1.0`)** — [`heatdraft/data/loaders.py`](heatdraft/data/loaders.py#L261)
- **`P-102` [MEDIUM] — Silent clipping of rejection to `[0.0, 1.0]` destroys physical negative rejections & masks `>100%` analytical errors** — [`heatdraft/data/loaders.py`](heatdraft/data/loaders.py#L151)
- **`P-103` [MEDIUM] — `NaN` propagation in `max(mw_rep / 1.15, 30.0)` & ~30%-too-low vdW->LeBas factor `1.15` (plus hardcoded Avogadro literal `0.602214076`)** — [`heatdraft/data/loaders.py`](heatdraft/data/loaders.py#L114)
- **`P-104` [MEDIUM] — Inconsistent default `asphericity` across loaders (`1.0` Nature / `1.5` PFAS / `1.3` Zenodo / `1.2` engine) & no `r_max >= r_min` guard** — [`heatdraft/data/loaders.py`](heatdraft/data/loaders.py#L123)
- **`P-105` [MEDIUM] — Unnormalized `reference` strings containing unicode ligatures (`ﬁ`/`ﬂ`/`ﬀ`) and `\xa0` non-breaking spaces** — [`heatdraft/data/loaders.py`](heatdraft/data/loaders.py#L167)
- **`P-106` [MEDIUM] — Provenance-less mixing of workbook vs. RDKit `log_kow`/`tpsa_a2` and raw workbook `mwco` vs. registry `rp`** — [`heatdraft/data/loaders.py`](heatdraft/data/loaders.py#L181)
- **`P-107` [LOW] — `int(row['Number'])` crashes on `"1.0"`; missing `isfinite`/`> 0` guards; `NaN -> "nan"` membrane name; `_assign_input_tier` ignores `has_ph`; fragile Excel/path assumptions; un-neutralized `PFPrS` `[O-]` in `pfas_pubchem_smiles.json`** — [`heatdraft/data/loaders.py`](heatdraft/data/loaders.py#L68)
- **`P-108` [MINUTE] — Unused import `NM_TO_M` (`L21`) and redundant double `_to_float(...)` calls (`L181, L384, L390`)** — [`heatdraft/data/loaders.py`](heatdraft/data/loaders.py#L21)

### 4E. Open-Corpus Loaders (`heatdraft/data/open_loaders.py`)

- **`P-109` [CRITICAL] — Factor-of-2× radius error across ALL `2,160` rows of `es3c08523` (`0.5 * min_p_nm` halves already-radius ChemAxon values!)** — [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L129-L133)
- **`P-110` [CRITICAL] — Ground-truth rejection corruption (`rej / 100.0 if rej > 1.5 else rej`) turns `0.25%–1.37%` Anion rejections into `25.3%–100.0%` (+98.76 pp error on `NO3-`!)** — [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L299)
- **`P-111` [CRITICAL] — Overestimates `divalent_cation_mol_m3` by `3× to 115×` across all `283` divalent/trivalent cation rows in `es2c08384` (feeds total ionic strength instead of `initial_conc`)** — [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L317)
- **`P-112` [CRITICAL] — Weak bases `Acetamiprid` & `Propiconazole` in `_ZENODO_2025_CHEM` inverted into strong `-1.0` anions across all `20` Zenodo rows** — [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L52)
- **`P-113` [CRITICAL] — `1,000,000×` feed concentration unit error across ALL `120` rows of Zenodo 2025 (`0.3 ng/L` header typo vs. actual `0.3 mg/L` proven by `30–120 ng/mL` retentate!)** — [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L427-L428)
- **`P-114` [CRITICAL] — `load_unified_troc_corpus()` FAILS to implement its own comment (`L266`), leaving Nature's guessed `298.15 K` and `10 mM` priors intact** — [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L266-L272)
- **`P-115` [HIGH] — Duplicate `LFC1` rows in `Membrane characteristics ` silently overwrite each other (`135.8 -> 34.5 nm` 4× roughness corruption)** — [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L86-L93)
- **`P-116` [HIGH] — `crossflow_u_m_s` is dead data & `u > 200 cm/s` / `cell_type` heuristic misclassifies spiral-wound, low-`u`, and `273` stirred-cell RPM rows** — [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L168-L176)
- **`P-117` [HIGH] — `load_zenodo_2025_dataset` violates zero-silent-guessing docstring (`0.5 mM` tagged `"measured"`, `1.0 mM` on 72 rows, hardcoded `298.15 K`, `asphericity=1.3`, `T1`)** — [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L414-L426)
- **`P-118` [HIGH] — `enrich_abraham_from_nature` re-loads Nature Excel every call (`2×` per `Unified_TrOCs` load!), misses `74` overlapping rows via 27-char InChIKey, and creates train-vs-unseen feature shift** — [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L95-L108)
- **`P-119` [HIGH] — `load_est_inorg_ions_dataset` docstring falsely claims `1,585` rows (loads `941`), discards registry provenance, and omits `delta_m_prior_m`** — [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L275-L282)
- **`P-120` [HIGH] — `load_est_single_salt_dataset` co-ion reduction discards counter-ion steric radius (`Mg²⁺` in `MgCl2`), breaks at `pH == IEP`, and assumes 1:1 stoichiometry for `ca_div`** — [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L347-L366)
- **`P-121` [MEDIUM] — `_ZENODO_2025_CHEM` hardcodes pH-7 `nominal_charge` across pH 4/7/10 and mixes stereo/non-stereo SMILES** — [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L51-L62)
- **`P-122` [MEDIUM] — Literature-compiled `Membrane characteristics` PWP falsely tagged `a_src = "measured"`** — [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L147-L149)
- **`P-123` [MEDIUM] — `load_est_trocs_dataset` bypasses `_assign_input_tier()` (`"T1" if identity_valid else "T3"`)** — [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L251)
- **`P-124` [MEDIUM] — Reference deduplication omits NFKC normalization & whitespace collapsing** — [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L270-L272)
- **`P-125` [MEDIUM] — None of `load_est_trocs_dataset`, `load_unified_troc_corpus`, or `load_zenodo_2025_dataset` call `validate_canonical_frame()`** — [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L256)
- **`P-126` [LOW] — Raw `raw_name.lower()` lookup; missing `NaN`/`<= 0`/`KeyError` guards; brittle trailing-space sheet names & unguarded `next(...)`** — [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L83)
- **`P-127` [MINUTE] — Hardcodes `1.0e3` instead of importing `KPA_TO_PA` from `heatdraft.constants`** — [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L291)

### 4F. Open Dataset Fetcher (`heatdraft/data/fetch_open_datasets.py`)

- **`P-128` [HIGH] — Path traversal vulnerability (`../` not stripped) & incomplete Windows filename sanitization (`< > |`, reserved names, `fetch_github` skips `_safe_filename`)** — [`heatdraft/data/fetch_open_datasets.py`](heatdraft/data/fetch_open_datasets.py#L83-L84)
- **`P-129` [HIGH] — Non-atomic downloads, unverified cache hits (API MD5/SHA checksums never checked), and bypassable `MAX_FILE_BYTES` RAM cap** — [`heatdraft/data/fetch_open_datasets.py`](heatdraft/data/fetch_open_datasets.py#L71-L80)
- **`P-130` [HIGH] — `_detect_physics_flags` suffers massive substring false positives in `CATALOG.md` (`"ph"` -> `"hydrophobic"`, `"conc"` -> `IonicStr/Salt`, `"rp"` -> `"sorption"`, `"bar"` -> `"carbonate"`, `" a "` -> English `"a"`)** — [`heatdraft/data/fetch_open_datasets.py`](heatdraft/data/fetch_open_datasets.py#L209-L227)
- **`P-131` [MEDIUM] — Unauthenticated GitHub API rate limits (no `GITHUB_TOKEN`/retry), unchecked `truncated` tree, unquoted `branch`** — [`heatdraft/data/fetch_open_datasets.py`](heatdraft/data/fetch_open_datasets.py#L157-L166)
- **`P-132` [MEDIUM] — `inspect_corpus` silently truncates CSVs at `50,000` rows, skips sheets `> 8`, ignores `.parquet`/`.zip`, and doesn't escape `|`/`\n` in Markdown** — [`heatdraft/data/fetch_open_datasets.py`](heatdraft/data/fetch_open_datasets.py#L254-L288)
- **`P-133` [MEDIUM] — `main()` swallows all exceptions and always exits `0`** — [`heatdraft/data/fetch_open_datasets.py`](heatdraft/data/fetch_open_datasets.py#L297-L322)
- **`P-134` [LOW] — `fetch_zenodo` assumes `links["self"]` serves file bytes; `.ipynb_checkpoints` filter only skips `.json`; naive local timestamps; no `https://` URL scheme validation** — [`heatdraft/data/fetch_open_datasets.py`](heatdraft/data/fetch_open_datasets.py#L145)
- **`P-135` [MINUTE] — Unused import `urllib.error` (`L18`) and dead boolean element `0` in `(True, sha, nbytes)`** — [`heatdraft/data/fetch_open_datasets.py`](heatdraft/data/fetch_open_datasets.py#L18)

### 4G. External Dataset Evaluator & Corpus-Level Statistical Defects (`heatdraft/eval/evaluate_new_datasets.py` + All 7 Corpora)

- **`P-136` [CRITICAL] — `74`-row (`11.5%`, 10 compounds) 14-char InChIKey leakage inside `"STRICTLY UNSEEN MOLECULES"` benchmark** — [`heatdraft/eval/evaluate_new_datasets.py`](heatdraft/eval/evaluate_new_datasets.py#L187)
- **`P-137` [CRITICAL] — Misleading `"Zero-shot / strictly out-of-sample"` claim on `est_2024_full` (`49/49` papers overlap Nature!) & false `(with real T, flux, A, u)` claim** — [`heatdraft/eval/evaluate_new_datasets.py`](heatdraft/eval/evaluate_new_datasets.py#L4-L6)
- **`P-138` [CRITICAL] — Undisclosed cross-corpus paper & molecule overlaps across the 7 corpora (`Nature × PFAS`: 7 PFAS compounds; `Single_salt × Ions`: 9 NFKC papers; `Single_salt × Unified TrOCs`: 12 NFKC papers)** — Verified live across all 7 corpora
- **`P-139` [CRITICAL] — Severe target distribution skew & low-removal starvation across all 7 corpora (`PFAS`: `82.8% >= 80%`, `0.4% < 20%`; `Zenodo`: `1` single row in `20–40%`; `Nature`: `65.2% >= 80%`)** — Verified live across all 7 corpora
- **`P-140` [HIGH] — `_ions_to_canonical_frame` fabricates physics constants (`mw=50`, `V_b=30`, `delta_m=100 nm`), lies about provenance (`87` prior rows tagged `"registry"`), and throws away `meas_time_s` & `initial_conc`** — [`heatdraft/eval/evaluate_new_datasets.py`](heatdraft/eval/evaluate_new_datasets.py#L61-L109)
- **`P-141` [HIGH] — Silent imputation of `T=298.15`, `I=10 mM`, `Ca²⁺=0` contradicts `open_loaders.py` without updating provenance** — [`heatdraft/eval/evaluate_new_datasets.py`](heatdraft/eval/evaluate_new_datasets.py#L125-L129)
- **`P-142` [HIGH] — Asymmetric abstention mask (`out_ml.abstain` only) and conflated `n_abstained` count** — [`heatdraft/eval/evaluate_new_datasets.py`](heatdraft/eval/evaluate_new_datasets.py#L136)
- **`P-143` [HIGH] — Extreme membrane & paper concentration risk (`Single_salt`: `75.2%` of rows on top-3 membranes; `Ions`: `65.0%` on top-3 membranes & `41.7%` from top-3 papers)** — Verified live across all 7 corpora
- **`P-144` [HIGH] — `18 / 21` downloaded open-corpus repositories (`227.2 MB`) + `datasets/radjenovic_2008_watres.csv` are completely unused** — [`datasets/open_corpus/`](datasets/open_corpus/CATALOG.md), including `figshare_31573588_negative_rejection`, `github_ruoyuwang16_natwater_nf`, `github_atlantis111_dynamic_pfas`, `zenodo_14764699_sea4value_nf`, `zenodo_18328556_phenolics_nf270`
- **`P-145` [MEDIUM] — Cluster bootstrap uses 27-char InChIKey (narrowing CIs), writes invalid RFC 8259 JSON `NaN`, hardcodes M4 architecture/path, and omits `Single_salt` (`644` rows)** — [`heatdraft/eval/evaluate_new_datasets.py`](heatdraft/eval/evaluate_new_datasets.py#L138)
- **`P-146` [LOW] — Unprotected `np.median` on empty/`NaN` arrays & redundant Nature Excel re-parse via `enrich_abraham_from_nature=True`** — [`heatdraft/eval/evaluate_new_datasets.py`](heatdraft/eval/evaluate_new_datasets.py#L141)

---

## 5. ML Closures & Post-Hoc Calibrators (`heatdraft/closures/`)

### CRITICAL

- **`P-147` [CRITICAL] — Cross-zone leakage & nonlinear `[1, 300]` clamp corruption of `X_d_ci` (Z4) and `X_d_pfas` (Z6) by `Z3_CO` expert (`>10×` error & breaches `300 mol/m³` cap)** — [`heatdraft/closures/zone_closures.py`](heatdraft/closures/zone_closures.py#L338), [`heatdraft/engine.py`](heatdraft/engine.py#L381)
- **`P-148` [CRITICAL] — `Z2_NF` expert's `r_sol_z2` leaks into Stage 5 Router `lambda` and `ledger["lambda"]` for ALL zones (breaks zero cross-zone interference & invalidates cached `mid_zones`)** — [`heatdraft/closures/zone_closures.py`](heatdraft/closures/zone_closures.py#L383), [`heatdraft/engine.py`](heatdraft/engine.py#L278)
- **`P-149` [CRITICAL] — All post-hoc calibrators (`ZPS`, `ZPC`, `5-Band Monotone Spline`) are fitted IN-SAMPLE on compressed training predictions everywhere** — [`heatdraft/closures/zone_calibrator.py`](heatdraft/closures/zone_calibrator.py#L135-L200)
- **`P-150` [CRITICAL] — `z6_kca_base` has exact zero gradient on Nature (`divalent_cation = 0`) & `net_sorption` is dead on corpora without `meas_time_s`** — [`heatdraft/closures/zone_closures.py`](heatdraft/closures/zone_closures.py#L256-L262)

### HIGH

- **`P-151` [HIGH] — `BoundedMLClosures` feeds unmasked default `abraham_V = 1.5` when `has_abraham == 0` (confounds `C2` vs. `ZoneSpecializedClosures` OOD ablations)** — [`heatdraft/closures/ml_closures.py`](heatdraft/closures/ml_closures.py#L149-L153)
- **`P-152` [HIGH] — `conditioned_zpc` unconstrained signs can invert physical monotonicity wrt `lambda`, `I`, and `pH` (even `scalar_zps` can kink across zone transitions)** — [`heatdraft/closures/zone_calibrator.py`](heatdraft/closures/zone_calibrator.py#L107-L114)
- **`P-153` [HIGH] — `MonotoneBandRemovalCalibrator` crashes for `n_bands != 5`, applies `7×` weaker per-zone `.mean()` reg, has `d_raw.sum()` clamp discontinuity, wrong slope comment (`0.10` not `>= 0.20`), and non-exact identity init** — [`heatdraft/closures/zone_calibrator.py`](heatdraft/closures/zone_calibrator.py#L228-L270)
- **`P-154` [HIGH] — `LiteratureClosures` hard `torch.clamp` causes dead zero-gradient saturation; `log_b_sd_scale` is base-10, unclamped, and leaks into porous NF affinity** — [`heatdraft/closures/empirical.py`](heatdraft/closures/empirical.py#L115)

### MEDIUM, LOW & MINUTE

- **`P-155` [MEDIUM] — Silent default imputation without missingness masks in `BoundedMLClosures` & `ZoneSpecializedClosures` (`zeta=-20`, `ca=55`, `rough=25`, `I=10`, `doc=0`)** — [`heatdraft/closures/ml_closures.py`](heatdraft/closures/ml_closures.py#L129-L139), [`heatdraft/closures/zone_closures.py`](heatdraft/closures/zone_closures.py#L186-L196)
- **`P-156` [MEDIUM] — `is_inorg` (`V_b < 55 & TPSA <= 1`) is a brittle dataset-adapter artifact misclassifying small apolar organics as inorganic ions** — [`heatdraft/closures/zone_closures.py`](heatdraft/closures/zone_closures.py#L318)
- **`P-157` [MEDIUM] — `Z6_PFAS` discards measured `zeta_mV` & `mem_class_oh`; `Z3_CO`/`Z4_CI` hardcode `k_ca = 0.25`** — [`heatdraft/closures/zone_closures.py`](heatdraft/closures/zone_closures.py#L360-L386)
- **`P-158` [MEDIUM] — `ZoneSpecializedClosures` epoch-0 state is NOT pure literature physics (`f_mat = 0.801`) & has dead parameters when `enable_dual_pathway_nf=False`** — [`heatdraft/closures/zone_closures.py`](heatdraft/closures/zone_closures.py#L89)
- **`P-159` [MEDIUM] — `BoundedMLClosures` violates epoch-0 zero-init claim (`fc2.weight ~ N(0, 0.01)`) and couples RO `d_log10_km` into porous `phi_pore_affinity`** — [`heatdraft/closures/ml_closures.py`](heatdraft/closures/ml_closures.py#L35-L57)
- **`P-160` [MEDIUM] — `ZonePermeanceCalibrator.forward` silently degrades `conditioned_zpc` to `scalar_zps` when `batch is None`** — [`heatdraft/closures/zone_calibrator.py`](heatdraft/closures/zone_calibrator.py#L107-L111)
- **`P-161` [MEDIUM] — `Z5_ZW` expert receives inorganic-ion feature vector `x_sol_elec` (missing `f_zw`, `mem_cls_oh`, and Abraham descriptors)** — [`heatdraft/closures/zone_closures.py`](heatdraft/closures/zone_closures.py#L322-L354)
- **`P-162` [MEDIUM] — `net_pore` takes unconstrained `p_bar` while Stage 3 separately applies `compacted_pore_radius` (allows `r_p` to *increase* with pressure)** — [`heatdraft/closures/ml_closures.py`](heatdraft/closures/ml_closures.py#L163), [`heatdraft/closures/zone_closures.py`](heatdraft/closures/zone_closures.py#L229)
- **`P-163` [LOW] — Double L2 regularization (`prior_regularization` + `AdamW` `weight_decay` on all parameters including biases & scalar anchors)** — [`heatdraft/closures/ml_closures.py`](heatdraft/closures/ml_closures.py#L114-L119)
- **`P-164` [LOW] — `LiteratureClosures` reports all-zero `ml_deltas` even when `trainable_global_scalars=True`; incomplete `ml_deltas` ledger & mixed base-10/base-e log scales** — [`heatdraft/closures/empirical.py`](heatdraft/closures/empirical.py#L199-L211), [`heatdraft/closures/zone_closures.py`](heatdraft/closures/zone_closures.py#L396-L406)
- **`P-165` [LOW] — Unclamped `abs_z` neural input in both `BoundedMLClosures` and `ZoneSpecializedClosures`** — [`heatdraft/closures/ml_closures.py`](heatdraft/closures/ml_closures.py#L145)
- **`P-166` [LOW] — Inconsistent `p_defect` clamps (`[1e-4, 0.10]` vs `[5e-4, 0.10]` vs `[4e-4, 0.045]`) and asymmetric `phi_pore_affinity` priors across closure classes** — [`heatdraft/closures/zone_closures.py`](heatdraft/closures/zone_closures.py#L243-L248)
- **`P-167` [LOW] — `compute_20pct_band_diagnostics` drops `yt < 0`; `fit_zone_calibrator`/`fit_monotone_band_calibrator` lack explicit seed control** — [`heatdraft/closures/zone_calibrator.py`](heatdraft/closures/zone_calibrator.py#L135-L211)
- **`P-168` [MINUTE] — Stale parameter range comments in `ClosureOutputs`** — [`heatdraft/closures/empirical.py`](heatdraft/closures/empirical.py#L31-L59)
- **`P-169` [MINUTE] — `h_small` floor mismatch (`6` vs `8`), hardcoded `torch.float32`, inactive-zone reg grad, and `100.001` vs `100.0001` upper bound** — [`heatdraft/closures/zone_calibrator.py`](heatdraft/closures/zone_calibrator.py#L175-L235)
- **`P-170` [MINUTE] — `base_alpha_im_shift` is static/global (frozen during Phase 2)** — [`heatdraft/closures/zone_closures.py`](heatdraft/closures/zone_closures.py#L72)

---

## 6. Training, Baselines & Evaluation Scripts (`heatdraft/training/`)

### CRITICAL

- **`P-171` [CRITICAL] — M6b conformal calibration `100%` in-sample data leakage (`trocs_fit`/`pfas_fit`/`ions_fit` dead variables)** — [`heatdraft/training/run_m6b_zone_removal_cal.py`](heatdraft/training/run_m6b_zone_removal_cal.py#L86-L118)
- **`P-172` [CRITICAL] — M6 & M7 conformal calibration breaks exchangeability (calibrated on Model A: 82% data / 1 seed; evaluated on Model B: 100% data / 3-seed ensemble)** — [`heatdraft/training/run_m6_zone_experiments.py`](heatdraft/training/run_m6_zone_experiments.py#L376-L411), [`heatdraft/training/run_m7_zonal_mix_iteration.py`](heatdraft/training/run_m7_zonal_mix_iteration.py#L225-L250)
- **`P-173` [CRITICAL] — False `"zero PFAS in training"` scientific claim in BOTH M4 (`133` PFAS rows in Nature, `7` overlapping 14-char InChIKeys) and M6 Suite B (`49` PFAS rows in Unified TrOCs, `3` overlapping InChIKeys)** — [`heatdraft/training/run_m4_final.py`](heatdraft/training/run_m4_final.py#L5-L6), [`heatdraft/training/run_m6_zone_experiments.py`](heatdraft/training/run_m6_zone_experiments.py#L19-L22)
- **`P-174` [CRITICAL] — `zone_trainer.py` Phase 3 early stopping compares incommensurable losses (unweighted `SmoothL1` vs. weighted `SmoothL1+MSE`, always accepting epoch 5)** — [`heatdraft/training/zone_trainer.py`](heatdraft/training/zone_trainer.py#L292-L320)
- **`P-175` [CRITICAL] — Systematic unfair handicaps on XGBoost, RF, MLP, and Hybrid falsify `"100% FAIR apples-to-apples"` claim** — [`heatdraft/training/ml_baselines.py`](heatdraft/training/ml_baselines.py#L25-L244), [`heatdraft/training/run_m8_5band_recovery.py`](heatdraft/training/run_m8_5band_recovery.py#L143-L165)
  - **Root Cause:** Withholds 10 physical columns used by physics (`log_d_55`, `log_d_74`, `delta_m_charge_mol_m3`, `delta_m_prior_m`, `doc_mg_l`, `feed_conc_mol_m3`, `meas_time_s`, `r_max_proj_m`, `cell_type`, `pfas_headgroup`); never filters `T3`/invalid rows (`48` TrOC + `43` PFAS); encodes polymer ordinally (`0..5`); omits log-transform before `StandardScaler` & clips zero-variance cols at `±6`; no MLP/Hybrid early stopping or LR schedule; gives HeatDraft `hidden_dim=24`, triple weighting, and early stopping in M8.
- **`P-176` [CRITICAL] — Broken ABI compatibility on saved `zone_model_v22.pt` (`10` tensor shape mismatches crash M6b & M6c immediately)** — [`heatdraft/training/run_m6b_zone_removal_cal.py`](heatdraft/training/run_m6b_zone_removal_cal.py#L95-L101), [`heatdraft/training/run_m6c_20pct_band_analysis.py`](heatdraft/training/run_m6c_20pct_band_analysis.py#L187-L193)

### HIGH

- **`P-177` [HIGH] — Post-hoc test-protocol cherry-picking in M6b & M6c (`use_staged = proto == "membrane_lomo"`)** — [`heatdraft/training/run_m6b_zone_removal_cal.py`](heatdraft/training/run_m6b_zone_removal_cal.py#L185-L186), [`heatdraft/training/run_m6c_20pct_band_analysis.py`](heatdraft/training/run_m6c_20pct_band_analysis.py#L263)
- **`P-178` [HIGH] — Unfair training-set size (`82%` vs. `100%`) and epoch-budget asymmetry handicapping `C2_global_ml_v20` vs. `C3–C5` in M6** — [`heatdraft/training/run_m6_zone_experiments.py`](heatdraft/training/run_m6_zone_experiments.py#L185-L227)
- **`P-179` [HIGH] — Phase 2 early stopping ignores `mse_blend` and `band_balance_gamma`, fighting M8's 5-band recovery objective** — [`heatdraft/training/zone_trainer.py`](heatdraft/training/zone_trainer.py#L252-L278)
- **`P-180` [HIGH] — Suite D commercial-membrane `r_p` & `p_defect` audit clones NF270's `ca=73.16`, `rough=9.0`, `zeta=-42.7` onto ALL `12` membranes** — [`heatdraft/training/run_m6_zone_experiments.py`](heatdraft/training/run_m6_zone_experiments.py#L516-L536), [`heatdraft/training/run_m7_zonal_mix_iteration.py`](heatdraft/training/run_m7_zonal_mix_iteration.py#L387-L415)
- **`P-181` [HIGH] — `calibrate_zone_conformal` uses wrong quantile formula and linear interpolation (violating finite-sample split conformal guarantee)** — [`heatdraft/training/zone_trainer.py`](heatdraft/training/zone_trainer.py#L362-L381)
- **`P-182` [HIGH] — Buggy `val_group_col` ternary in M7 LOMO CV validates on `inchikey` (seen membranes!) instead of `membrane_name`** — [`heatdraft/training/run_m7_zonal_mix_iteration.py`](heatdraft/training/run_m7_zonal_mix_iteration.py#L314)
- **`P-183` [HIGH] — Double data reduction in M4 final model: trained on only `69.7%` (`0.85 × 0.82`) of `Nature paper.xlsx`** — [`heatdraft/training/run_m4_final.py`](heatdraft/training/run_m4_final.py#L99-L108)
- **`P-184` [HIGH] — Inconsistent `zone_ids` used to stratify `by_zone` metrics across models within the same tables** — [`heatdraft/training/run_m6_zone_experiments.py`](heatdraft/training/run_m6_zone_experiments.py#L311-L319), [`heatdraft/training/run_m8_5band_recovery.py`](heatdraft/training/run_m8_5band_recovery.py#L172-L177)

### MEDIUM, LOW & MINUTE

- **`P-185` [MEDIUM] — `ZoneTrainer` `w_val_t` scales `gamma * 0.6` noisily on small 16% val fold, disables Phase 2 early stopping on sparse zones (`< 6` val rows), and splits by paper count not row count** — [`heatdraft/training/zone_trainer.py`](heatdraft/training/zone_trainer.py#L153-L283)
- **`P-186` [MEDIUM] — `ZoneTrainer` `staged=False` silently drops `epochs_p3` (mismatched epoch budgets vs. `staged=True`)** — [`heatdraft/training/zone_trainer.py`](heatdraft/training/zone_trainer.py#L186)
- **`P-187` [MEDIUM] — `train_ml_closures_fold` uses `learnable_sharpness=True`, skips epoch 0 & final cosine-annealed epochs, and early-stops on MAE while training SmoothL1** — [`heatdraft/training/run_m3_ml_closures.py`](heatdraft/training/run_m3_ml_closures.py#L57-L90)
- **`P-188` [MEDIUM] — `compute_gate_confidence_weights` systematically upweights ES&T TrOCs (`1.80×`) over Inorganic Ions (`1.30×`)** — [`heatdraft/training/zone_trainer.py`](heatdraft/training/zone_trainer.py#L40-L63)
- **`P-189` [MEDIUM] — M8 skips `membrane_lomo` CV, uses single seed (`42`), saves no checkpoint, runs ZERO physical monotonicity / `r_p` audits, and mixes 84% train + 16% val inside `"TRAIN_IN_SAMPLE"`** — [`heatdraft/training/run_m8_5band_recovery.py`](heatdraft/training/run_m8_5band_recovery.py#L122-L245)
- **`P-190` [MEDIUM] — M6b docstring advertises Part 2 ("Pure Organic-Trained Zero-Shot Transfer") that does not exist in code** — [`heatdraft/training/run_m6b_zone_removal_cal.py`](heatdraft/training/run_m6b_zone_removal_cal.py#L13)
- **`P-191` [MEDIUM] — M7 runs zero matched ML baselines on `df_mix_m7`, silently drops LOMO ensemble to 2 seeds + `per_zone=False`, and takes `zn_ref` solely from member `0`** — [`heatdraft/training/run_m7_zonal_mix_iteration.py`](heatdraft/training/run_m7_zonal_mix_iteration.py#L92-L110)
- **`P-192` [MEDIUM] — Suite D / M6b / M6c / M7 pH sweeps hold `zeta_mV = -42.7 mV` constant at pH 2–3 (below IEP) and never programmatically assert interior monotonicity** — [`heatdraft/training/run_m6_zone_experiments.py`](heatdraft/training/run_m6_zone_experiments.py#L492-L514)
- **`P-193` [MEDIUM] — M8 `macro_5band_mae` double-rounds pre-rounded band MAEs and gives 1-row Zenodo `20–40%` band full 20% weight without low-`n` warning** — [`heatdraft/training/run_m8_5band_recovery.py`](heatdraft/training/run_m8_5band_recovery.py#L73-L77)
- **`P-194` [MEDIUM] — `Single_salt` shares `9` NFKC papers with `Ions` (double representation) and reference splits lack NFKC normalization** — [`heatdraft/training/run_m7_zonal_mix_iteration.py`](heatdraft/training/run_m7_zonal_mix_iteration.py#L144-L154)
- **`P-195` [MEDIUM] — M4 conformal calibration doesn't filter `abstain`/non-finite targets and fits `class_priors_` without evaluating R0 fallback** — [`heatdraft/training/run_m4_final.py`](heatdraft/training/run_m4_final.py#L111-L147)
- **`P-196` [LOW] — Inconsistent Huber `beta` (`0.025`/`0.05`/`0.06`), `reg_weight`, `epochs`, `n_bootstrap` (`200`–`500`), and `seed` offsets across M2–M8** — `heatdraft/training/run_m*.py`
- **`P-197` [LOW] — `explain_single_row` crashes with `StopIteration` on zero-parameter pure-physics engines & reads raw `row_df["temperature_k"]`** — [`heatdraft/training/run_m4_final.py`](heatdraft/training/run_m4_final.py#L34)
- **`P-198` [LOW] — `run_m2_baseline.py` and `run_m3_ml_closures.py` never filter `abstain` or non-finite `rejection_frac` rows** — [`heatdraft/training/run_m2_baseline.py`](heatdraft/training/run_m2_baseline.py#L42-L52), [`heatdraft/training/run_m3_ml_closures.py`](heatdraft/training/run_m3_ml_closures.py#L63-L87)
- **`P-199` [LOW] — `Phase 1` early stopping initializes `best_p1_val = inf` instead of epoch-0 validation loss** — [`heatdraft/training/zone_trainer.py`](heatdraft/training/zone_trainer.py#L190-L191)
- **`P-200` [LOW] — `M4` saves bare `state_dict` without architecture config; `M3` silently loads potentially stale `runs/m2_pure_physics/metrics.json`** — [`heatdraft/training/run_m4_final.py`](heatdraft/training/run_m4_final.py#L152)
- **`P-201` [LOW] — `compute_5band_weights` clips `NaN` to bin `0`; missing `nf_rows` empty guards in M6b/M6c/M7; M8 `_print_row` crashes if `macro_5band_mae is None`** — [`heatdraft/training/zone_trainer.py`](heatdraft/training/zone_trainer.py#L85), [`heatdraft/training/run_m8_5band_recovery.py`](heatdraft/training/run_m8_5band_recovery.py#L95)
- **`P-202` [LOW] — `ml_baselines.py` silently coerces `NaN` categoricals & raises `KeyError` on missing cols; `run_m2_baseline` lacks grad clipping/LR schedule/`engine.train()`** — [`heatdraft/training/ml_baselines.py`](heatdraft/training/ml_baselines.py#L86-L88)
- **`P-203` [LOW] — Unused imports & dead variables across `run_m6`, `run_m6b`, `run_m7`** — [`heatdraft/training/run_m6_zone_experiments.py`](heatdraft/training/run_m6_zone_experiments.py#L51-L52)
- **`P-204` [MINUTE] — Hardcoded `"4,962 rows"` log string in M8 & redundant pure-physics engine re-instantiation per fold in `fit_predict_unconstrained_residual_hybrid`** — [`heatdraft/training/run_m8_5band_recovery.py`](heatdraft/training/run_m8_5band_recovery.py#L124)
- **`P-205` [MINUTE] — No empty-input guard in `_predict_ensemble` or `evaluate_zone_conformal`** — [`heatdraft/training/run_m7_zonal_mix_iteration.py`](heatdraft/training/run_m7_zonal_mix_iteration.py#L92-L110)
- **`P-206` [MINUTE] — M6c `forensic_struggle_audit` audits only calibrated 49-param spline `p_b5z` rather than raw physics errors** — [`heatdraft/training/run_m6c_20pct_band_analysis.py`](heatdraft/training/run_m6c_20pct_band_analysis.py#L247)
- **`P-207` [MINUTE] — M6/M6b/M6c/M7/M8 call `load_pfas_external_dataset()` relying on implicit defaults instead of explicit audit flags** — [`heatdraft/training/run_m6_zone_experiments.py`](heatdraft/training/run_m6_zone_experiments.py#L581)
- **`P-208` [MINUTE] — Zenodo 2025 described as `"100% unseen"` despite sharing `6/12` compounds with `Unified TrOCs`, `2/12` (`PFBS`, `PFOS`) with `PFAS`, and `3/3` commercial membranes** — [`heatdraft/training/run_m8_5band_recovery.py`](heatdraft/training/run_m8_5band_recovery.py#L120)

---

## 7. Strict Academic Gating Engine (`heatdraft/gating/`)

### CRITICAL

- **`P-209` [CRITICAL] — Unhandled `TypeError` crash (`NoneType.__format__`) in `gate_transient_sorption` when `meas_time_s` measured & `feed_conc` missing (reproduced)** — [`heatdraft/gating/conditions.py`](heatdraft/gating/conditions.py#L635-L667), [`heatdraft/gating/executor.py`](heatdraft/gating/executor.py#L410-L418)
- **`P-210` [CRITICAL] — Silent-default violation (`iep=3.8`, `zeta=-20 mV`) + false `epistemic_mode="EXACT_POINT"` when `iep`/`zeta_mV` missing (reproduced)** — [`heatdraft/gating/conditions.py`](heatdraft/gating/conditions.py#L304-L339), [`heatdraft/gating/executor.py`](heatdraft/gating/executor.py#L248-L259)
- **`P-211` [CRITICAL] — Unhandled `TypeError: float(None)` crash when `G4.3` returns `ABSTAIN` with `DATASHEET` flux & missing `pressure_pa` (reproduced)** — [`heatdraft/gating/executor.py`](heatdraft/gating/executor.py#L297-L300)

### HIGH

- **`P-212` [HIGH] — `Quantity` lacks `__post_init__` invariant enforcement (actively carries numeric priors while marked `MISSING`; accepts `bool`)** — [`heatdraft/gating/contracts.py`](heatdraft/gating/contracts.py#L30-L45)
- **`P-213` [HIGH] — Missing Stage 0 hard bounds on `12` variables & `T`/`r_p` range conflicts with `schema.py`** — [`heatdraft/gating/conditions.py`](heatdraft/gating/conditions.py#L24-L97)
- **`P-214` [HIGH] — Route threshold mismatch (`LAMBDA_PSD_HI = 1.45` vs. `1.20` in `router.py`) and mutually exclusive gates simultaneously `ACTIVE_EXACT`** — [`heatdraft/gating/conditions.py`](heatdraft/gating/conditions.py#L49)
- **`P-215` [HIGH] — False 0-width `INTERVAL_BOUNDED` for zwitterions with unmeasured `I` (reproduced)** — [`heatdraft/gating/conditions.py`](heatdraft/gating/conditions.py#L257-L283)
- **`P-216` [HIGH] — `G4.2` osmotic pressure, `G6.5` image force, and `G2.1` Davies `pKa` silently switched OFF across the `[1, 50] mM` admissible box** — [`heatdraft/gating/conditions.py`](heatdraft/gating/conditions.py#L441-L462)
- **`P-217` [HIGH] — Pervasive silent hardcoded defaults in `executor.py` (`A_25=1.5e-11` vs. `1.8e-11`, `delta_m=1.7e-7` vs. `1.0e-7`, `rp_0=0.35 nm`, etc.) violating zero-guessing contract** — [`heatdraft/gating/executor.py`](heatdraft/gating/executor.py#L151-L357)
- **`P-218` [HIGH] — Major physics omissions vs. `engine.py`: `phi_pore_affinity` missing, defect floor missing for `R1–R6`, discontinuous PSD jump at `lam = 0.50`** — [`heatdraft/gating/executor.py`](heatdraft/gating/executor.py#L335-L398)
- **`P-219` [HIGH] — Inline duplicated Sherwood, Picard, and transient sorption implementations violate single-source-of-truth & allow `R_final > 100%`** — [`heatdraft/gating/executor.py`](heatdraft/gating/executor.py#L272-L307)
- **`P-220` [HIGH] — `physical_state_from_canonical_row` has `np.float32(nan)` bug, `pfas_n_cf2=NaN` crash, and falsely tags imputed/derived columns as `MEASURED`** — [`heatdraft/gating/executor.py`](heatdraft/gating/executor.py#L556-L632)

### MEDIUM, LOW & MINUTE

- **`P-221` [MEDIUM] — `Quantity.measured/datasheet/derived` overwrite caller `source` with `"non_finite"` on `None`; `GateDecision.diagnostics` is mutable inside `frozen=True` dataclass** — [`heatdraft/gating/contracts.py`](heatdraft/gating/contracts.py#L56-L86)
- **`P-222` [MEDIUM] — `gate_pfas_micellisation` activates at `0.1 * CMC` (zero physics effect until `1.0 * CMC`), skips `n_cf2 >= 3`, and silently assumes monomeric when `c_f` missing** — [`heatdraft/gating/conditions.py`](heatdraft/gating/conditions.py#L160-L189)
- **`P-223` [MEDIUM] — Compacted vs. uncompacted `r_p` mismatch between `G3.5` and `G6.4`** — [`heatdraft/gating/conditions.py`](heatdraft/gating/conditions.py#L365-L384)
- **`P-224` [MEDIUM] — `gate_bulk_diffusivity` rejects `DERIVED_EXACT` ion diffusivities, runs NO Hayduk–Laudie guard despite reason string, and skips checking `V_b`/`MW`** — [`heatdraft/gating/conditions.py`](heatdraft/gating/conditions.py#L124-L139)
- **`P-225` [MEDIUM] — `gate_sherwood_mass_transfer` lacks `u > 2 m/s` / `u <= 0` guards, applies turbulent Dittus-Boelter in transitional `Re ∈ [2100, 4000)`, misroutes `dead_end`, and reports wrong `missing_inputs`** — [`heatdraft/gating/conditions.py`](heatdraft/gating/conditions.py#L388-L438)
- **`P-226` [MEDIUM] — `gate_speciation` omits `reported_charge` from `missing_inputs` and disagrees with `gate_davies_pka` when only `pka2` is present** — [`heatdraft/gating/conditions.py`](heatdraft/gating/conditions.py#L231-L254)
- **`P-227` [MEDIUM] — Additional hard-vs-smooth physics discontinuities vs. `engine.py` (`P <= 2 bar`, `Ca²⁺ < 0.05`, `r_p = 1.5 nm`, `I = 10 mM` double-gate, `J_w/k_mt <= 0.02`)** — [`heatdraft/gating/executor.py`](heatdraft/gating/executor.py#L233)
- **`P-228` [MEDIUM] — Corner-only `2^k` box propagation assumes monotonicity (midpoint can fall outside `[r_min, r_max]`), mismatches `intermediates` vs. `rejection_midpoint_pct`, and passes `xi = None` during high-salinity sweeps** — [`heatdraft/gating/executor.py`](heatdraft/gating/executor.py#L519-L553)
- **`P-229` [LOW] — `PhysicalState` is mutable, unvalidated on categoricals, and omits 8 canonical schema columns used by `engine.py`** — [`heatdraft/gating/contracts.py`](heatdraft/gating/contracts.py#L89-L147)
- **`P-230` [LOW] — `gate_temperature_hub` ignores `DATASHEET`/`DERIVED_EXACT` `T` and claims `298.15 K` while `executor.py` evaluates `295.65 K`** — [`heatdraft/gating/conditions.py`](heatdraft/gating/conditions.py#L103)
- **`P-231` [LOW] — `gate_divalent_bridging` conflates missing `Ca²⁺` with `0.0 mM`; `gate_film_cp` uses `1e-9` clamp vs. `1e-6` & forces `INTERVAL_BOUNDED` even when CP is negligible; `gate_transient_sorption` assumes steady state when `t` missing** — [`heatdraft/gating/conditions.py`](heatdraft/gating/conditions.py#L342-L362)
- **`P-232` [LOW] — Unguarded dict indexing `overrides["ionic_strength_mol_m3"]` & `overrides["k_mt_m_s"]` raises `KeyError` on partial overrides** — [`heatdraft/gating/executor.py`](heatdraft/gating/executor.py#L221)
- **`P-233` [MINUTE] — `physical_state_from_canonical_row` not re-exported in `heatdraft/gating/__init__.py`** — [`heatdraft/gating/__init__.py`](heatdraft/gating/__init__.py#L14-L31)
- **`P-234` [MINUTE] — Dead constants `RE_TURBULENT_MIN = 4000.0` & `LAMBDA_DD_MAX = 0.95` and magic literal `2.77778e-12` in `conditions.py`** — [`heatdraft/gating/conditions.py`](heatdraft/gating/conditions.py#L41)
- **`P-235` [MINUTE] — `6` unused imports in `executor.py`** — [`heatdraft/gating/executor.py`](heatdraft/gating/executor.py#L26)

---

## 8. Metrics & Conformal Calibration (`heatdraft/eval/metrics.py`, `conformal.py`)

### CRITICAL

- **`P-236` [CRITICAL] — Two conformal quantile math bugs in `conformal.py` (reproduced): `+1` order-statistic off-by-one (`method="higher"` instead of `inverted_cdf`) AND broken coverage when `ceil((n+1)(1-alpha)) > n`** — [`heatdraft/eval/conformal.py`](heatdraft/eval/conformal.py#L34-L39)

### HIGH

- **`P-237` [HIGH] — `metrics.py` 2D-vs-1D silent broadcasting hazard (`(N,1)` vs. `(N,)` -> `(N,N)`) & empty/all-`NaN` `RuntimeWarning`** — [`heatdraft/eval/metrics.py`](heatdraft/eval/metrics.py#L40-L53)
- **`P-238` [HIGH] — `metrics.py` silently drops `yt < 0.0` and `yt >= 100.0001` from rejection bands & stores invalid JSON `NaN` on empty bands** — [`heatdraft/eval/metrics.py`](heatdraft/eval/metrics.py#L23-L28)
- **`P-239` [HIGH] — `metrics.py` `R²` near-zero `ss_tot > 0` floating-point blow-up (`r2 = -1e27` on constant non-dyadic arrays)** — [`heatdraft/eval/metrics.py`](heatdraft/eval/metrics.py#L50-L52)
- **`P-240` [HIGH] — Wrong return type annotation on `constant_baseline_oof` (declares 2-tuple, returns 3-tuple)** — [`heatdraft/eval/metrics.py`](heatdraft/eval/metrics.py#L134)
- **`P-241` [HIGH] — `conformal.py` `fit()` does not filter `NaN`/`inf` (a single `NaN` poisons all `global_q_` and `route_q_`)** — [`heatdraft/eval/conformal.py`](heatdraft/eval/conformal.py#L48-L72)
- **`P-242` [HIGH] — `conformal.py` `predict_intervals` wraps negative route indices (`-1 -> R7`), crashes on `i >= 6`, and mixes unclipped vs. clipped `half_width` in the same array** — [`heatdraft/eval/conformal.py`](heatdraft/eval/conformal.py#L84-L94)

### MEDIUM, LOW & MINUTE

- **`P-243` [MEDIUM] — `constant_baseline_oof` doesn't filter `NaN` in training fold, accepts typo `stat="medain"` as `"mean"`, and crashes on empty `splits`** — [`heatdraft/eval/metrics.py`](heatdraft/eval/metrics.py#L130-L144)
- **`P-244` [MEDIUM] — Cluster bootstrap CI lacks `len(uniq) >= 2` check (deceptive 0-width CI), crashes on `None`/`NaN` groups, lacks length/`n_bootstrap >= 1` checks, and returns JSON `NaN`** — [`heatdraft/eval/metrics.py`](heatdraft/eval/metrics.py#L67-L86)
- **`P-245` [MEDIUM] — `make_cv_splits` lacks `nunique >= n_splits` / `NaN` group checks and hardcodes `membrane_lomo >= 20` rows** — [`heatdraft/eval/metrics.py`](heatdraft/eval/metrics.py#L100-L127)
- **`P-246` [MEDIUM] — `conformal.py` `evaluate()` ignores R0 `abstain`/`membrane_classes` and warns/returns `NaN` on empty inputs** — [`heatdraft/eval/conformal.py`](heatdraft/eval/conformal.py#L96-L119)
- **`P-247` [MEDIUM] — `conformal.py` class-prior fallback uses `np.percentile` (under-covers finite samples) and ignores molecule/paper clustering** — [`heatdraft/eval/conformal.py`](heatdraft/eval/conformal.py#L41-L71)
- **`P-248` [LOW] — `conformal.py` unvalidated `min_route_n`, inconsistent unfitted vs. empty fallback (`20.0` vs. `25.0`), and 6-route-only design forcing duplicated 7-zone conformal code** — [`heatdraft/eval/conformal.py`](heatdraft/eval/conformal.py#L24-L37)
- **`P-249` [MINUTE] — Unused import `dataclass` in `metrics.py:L16`** — [`heatdraft/eval/metrics.py`](heatdraft/eval/metrics.py#L16)

---

## 9. CLI, Packaging, Caching & Reproducibility (`cli.py`, `pyproject.toml`, `runs/`, `.gitignore`)

### CRITICAL

- **`P-250` [CRITICAL] — Guaranteed `StopIteration` crash in `cli.py` when default checkpoint is missing** — [`heatdraft/cli.py`](heatdraft/cli.py#L72-L76), [`heatdraft/training/run_m4_final.py`](heatdraft/training/run_m4_final.py#L34)
- **`P-251` [CRITICAL] — `cli.py` is `100%` incompatible with all v2.1 / v2.2 / v2.3 checkpoints (`zone_model_v22.pt`, `zone_model_v22_calibrated.pt`, `heatdraft_v23_ensemble.pt`)** — [`heatdraft/cli.py`](heatdraft/cli.py#L64-L71)
- **`P-252` [CRITICAL] — `5 / 9` saved `runs/**/metrics.json` files on disk are INVALID RFC 8259 JSON (contain bare `NaN` tokens, crashing `jq`, JS `JSON.parse`, and strict parsers)** — Verified live on `runs/m6_zone_experiments/{metrics.json, metrics_m6b_zone_cal.json, metrics_m6c_20pct_bands.json}`, `runs/m7_zonal_mix_v23/metrics.json`, `runs/m8_5band_recovery/metrics.json`

### HIGH

- **`P-253` [HIGH] — `pyproject.toml` omits required dependencies `scikit-learn` and `xgboost`, has no `[project.scripts]` CLI entry point, and no `[project.optional-dependencies]`** — [`pyproject.toml`](pyproject.toml#L10-L17)
- **`P-254` [HIGH] — `cli.py` is hardcoded exclusively to `Nature paper.xlsx` and lacks the `predict` subcommand advertised in `build_html_report.py:L1502`** — [`heatdraft/cli.py`](heatdraft/cli.py#L20-L31)
- **`P-255` [HIGH] — `runs/` is `100%` gitignored in `.gitignore:L46` — fresh clones cannot regenerate `reports/*.html` without re-running M2–M8 (and M6b/M6c crash on ABI mismatch)** — [`.gitignore`](.gitignore#L46)
- **`P-256` [HIGH] — Zero disk/Parquet caching for parsed canonical corpora (`load_unified_troc_corpus` re-parses `Nature paper.xlsx` + RDKit TWICE per call, adding ~20–30s startup lag on every script)** — [`heatdraft/data/loaders.py`](heatdraft/data/loaders.py), [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py#L95-L272)
- **`P-257` [HIGH] — Primary training workbook `data/Nature paper.xlsx` has NO SHA-256 manifest, NO license/provenance entry in `datasets/external/README.md`, and `datasets/external/README.md:L20` still references legacy v1 `benchmark_pfas_external.py`** — [`datasets/external/README.md`](datasets/external/README.md#L20)

### MEDIUM, LOW & MINUTE

- **`P-258` [MEDIUM] — `cli.py` has no `--row` bounds validation (raw `IndexError` / silent negative wrap-around) and omits `abstained`, `rejection_midpoint_pct`, `intermediates`, and gate diagnostics from `gated` JSON** — [`heatdraft/cli.py`](heatdraft/cli.py#L34-L63)
- **`P-259` [MEDIUM] — Split data directories (`data/Nature paper.xlsx` vs. `datasets/external/` vs. `datasets/open_corpus/` vs. `datasets/radjenovic_2008_watres.csv`) with no unified manifest** — Repo root
- **`P-260` [LOW] — `cli.py` default `--checkpoint` is CWD-relative (triggers `StopIteration` from non-root CWDs) and emits invalid JSON `NaN`** — [`heatdraft/cli.py`](heatdraft/cli.py#L26)
- **`P-261` [LOW] — Stale package version `"2.0.0-dev"` in `pyproject.toml` and `heatdraft/__init__.py` despite v2.3 milestones** — [`pyproject.toml`](pyproject.toml#L7), [`heatdraft/__init__.py`](heatdraft/__init__.py#L5)
- **`P-262` [MINUTE] — Every subpackage `__init__.py` (`closures/`, `data/`, `eval/`, `physics/`, `routing/`, `training/`) is a 1-line docstring with zero public re-exports** — `heatdraft/*/__init__.py`
- **`P-263` [MINUTE] — `cli.py:L1` docstring advertises `"run benchmarks"` though no benchmark subcommand exists** — [`heatdraft/cli.py`](heatdraft/cli.py#L1)

---

## 10. HTML Reports, Documentation & Workspace Hygiene (`build_html_report.py`, `*.md`, `docs/`)

### HIGH

- **`P-264` [HIGH] — `build_html_report.py` `ML_CLOSURES_SPEC` gets EVERY SINGLE ONE of the 8 closure input lists and physical bounds wrong vs. `ml_closures.py`** — [`heatdraft/eval/build_html_report.py`](heatdraft/eval/build_html_report.py#L376-L441)
- **`P-265` [HIGH] — Misleading `"100% Strict Monotonicity Preserved"` claim in HTML reports conceals verified interior pH reversals across M6b, M6c, and M7 (`53.76 -> 50.53 -> 56.61`, `77.01 -> 76.68`)** — [`heatdraft/eval/build_html_report.py`](heatdraft/eval/build_html_report.py#L1885)
- **`P-266` [HIGH] — `build_html_report.py` hardcodes stale/wrong KPIs (`15.90` LOMO vs. live `15.69`; `29/29` tests vs. live `34/34`; `145` tables vs. live `183`)** — [`heatdraft/eval/build_html_report.py`](heatdraft/eval/build_html_report.py#L1041-L1073)
- **`P-267` [HIGH] — `EQUATIONS_SPEC` in `build_html_report.py` AND `EQUATION_SEQUENCE.md` contradict actual code on `7+` equations (including internal `EQUATION_SEQUENCE.md` contradiction `L80` `eps* ∈ [6, 60]` vs. `L153` `eps* ∈ [6, 78.0]`, wrong defect formula, wrong `R1` `0.8` vs. `1.05`, unimplemented van 't Hoff, non-existent `HeatDraftEngine.forward`)** — [`EQUATION_SEQUENCE.md`](EQUATION_SEQUENCE.md#L50-L189), [`heatdraft/eval/build_html_report.py`](heatdraft/eval/build_html_report.py#L350-L352)
- **`P-268` [HIGH] — `README.md` & `ROADMAP.md` previously reported `145` tables (actual `183`), `"zero-shot"` M4/M6 claims, `"strict apples-to-apples"` M8 baselines, and an in-sample `M6b/M7 (+ZPS)` row inside the M8 Zenodo scorecard (flagged/annotated in this audit)** — [`README.md`](README.md), [`ROADMAP.md`](ROADMAP.md)
- **`P-269` [HIGH] — `docs/` (`34` files, `5.4 MB`) mixes 20 obsolete v1 technical docs (`Hybrid_Rejection_Model.md`, `Coupled_Physics_Hybrid_V3.md`, `HeatDraft_Master_Technical_Report.md`) with v2 docs without deprecation headers, plus `124.7 MB` workspace duplication across `heatdraft-next-phase/` (`73.3 MB`), `legacy/` (`46.0 MB`), and `archive/`** — Repo root

### MEDIUM, LOW & MINUTE

- **`P-270` [MEDIUM] — Wrong conformal provenance (`"Nature OOF"` vs. single 15% split) & non-existent `predict` CLI command in `build_html_report.py`** — [`heatdraft/eval/build_html_report.py`](heatdraft/eval/build_html_report.py#L1383)
- **`P-271` [MEDIUM] — Stale / misattributed / static-prose M6c & M8 numbers in `build_html_report.py` (`7.1` not in `m6c` JSON; `0–20%` `n=6` cited as `0–40%` `n=7`; `48.2->20.1` & `32.2->17.2` hardcoded as static prose instead of read from JSON)** — [`heatdraft/eval/build_html_report.py`](heatdraft/eval/build_html_report.py#L2161-L2281)
- **`P-272` [MEDIUM] — Stale Master Report milestone framing (calls M6 `"Next Milestone"`), wrong Roadmap headers `(M0–M6)`, and inaccurate `R²`/`bias` prose ranges** — [`heatdraft/eval/build_html_report.py`](heatdraft/eval/build_html_report.py#L1227-L1236)
- **`P-273` [MEDIUM] — Large hardcoded metric blocks in `build_html_report.py` (`_build_gating_table_html`, `4,441` omitting `1,585` Ions rows, `734` vs. `744` PFAS split size)** — [`heatdraft/eval/build_html_report.py`](heatdraft/eval/build_html_report.py#L835-L859)
- **`P-274` [MEDIUM] — Broken Portal card numbering (`1., 2., 3., 4., 3., 4., 5.`)** — [`heatdraft/eval/build_html_report.py`](heatdraft/eval/build_html_report.py#L1089-L1123)
- **`P-275` [MEDIUM] — `_svg_bar_chart` clips 5th legend label (`x=877/880 px`), silently truncates bars `> y_max`, and emits invalid SVG `y="nan"` on `NaN`** — [`heatdraft/eval/build_html_report.py`](heatdraft/eval/build_html_report.py#L72-L101)
- **`P-276` [MEDIUM] — Multiple crash & formatting bugs in `build_html_report.py` on missing/`None`/`NaN`/empty JSON fields (`KeyError`, `IndexError`, `"—%"`, bogus zero deltas)** — [`heatdraft/eval/build_html_report.py`](heatdraft/eval/build_html_report.py#L918)
- **`P-277` [MEDIUM] — Rendered `reports/M6_Zone_Wise_Q1_Benchmark_Report.html` contains live unrendered Markdown backticks inside HTML `<p>` (`L1804`)** — [`heatdraft/eval/build_html_report.py`](heatdraft/eval/build_html_report.py#L1804)
- **`P-278` [LOW] — Broken conditional nav/portal links when `m6` or `m6c` JSON is absent** — [`heatdraft/eval/build_html_report.py`](heatdraft/eval/build_html_report.py#L660-L669)
- **`P-279` [LOW] — Stale docstring (`"6 reports"` vs. 8), wrong `REGIMES_SPEC` type annotation, hardcoded `Branch: v2-revamp`, dead self-assignments `m6b_section = m6b_section` / `m6c_body = m6c_body`, and discarded return paths** — [`heatdraft/eval/build_html_report.py`](heatdraft/eval/build_html_report.py#L6-L13)
- **`P-280` [LOW] — Untracked workspace clutter (`docs/`, `output/pdf/`) polluting `git status`; `output/` missing from `.gitignore`** — [`.gitignore`](.gitignore)
- **`P-281` [LOW] — `archive/` sits outside `legacy/` holding leftover v1 files (`train_small_set.py`, `hybrid_training_results_scrubbed.json`, `legacy_deck_build/`)** — Repo root
- **`P-282` [LOW] — `build_html_report.py` is a monolithic `2,330`-line single file mixing HTML/CSS/SVG templates, hardcoded specs, and JSON parsing** — [`heatdraft/eval/build_html_report.py`](heatdraft/eval/build_html_report.py)
- **`P-283` [MINUTE] — Raw unescaped `&` inside MathJax `\begin{cases}...\end{cases}` injected into HTML without `&amp;`** — [`heatdraft/eval/build_html_report.py`](heatdraft/eval/build_html_report.py#L175)

---

## 11. Test Suite Coverage & Validity (`tests/*.py` — All 7 Files)

### CRITICAL

- **`P-284` [CRITICAL] — `0%` test coverage on `heatdraft/cli.py` (missed both `StopIteration` crash and `100%` v2.2/v2.3 checkpoint incompatibility)** — [`tests/`](tests/), [`heatdraft/cli.py`](heatdraft/cli.py)

### HIGH

- **`P-285` [HIGH] — `0%` test coverage on `heatdraft/eval/metrics.py` and `heatdraft/data/open_loaders.py` (missed `98.8 pp` Anion corruption, `2×` radius bug, `115×` divalent bug, `1e6×` Zenodo conc bug, `LFC1` overwrite, and `metrics.py` broadcasting/return bugs)** — [`heatdraft/eval/metrics.py`](heatdraft/eval/metrics.py), [`heatdraft/data/open_loaders.py`](heatdraft/data/open_loaders.py)
- **`P-286` [HIGH] — `tests/test_conformal.py` (`2` shallow tests) misses both finite-sample conformal quantile math bugs (`P-236`) and all edge cases** — [`tests/test_conformal.py`](tests/test_conformal.py#L1-L42)
- **`P-287` [HIGH] — `tests/test_equation_gating.py` (`7` tests) misses all `3` reproduced gating crashes, silent `EXACT_POINT`, `physical_state_from_canonical_row`, and `15+` gate branches** — [`tests/test_equation_gating.py`](tests/test_equation_gating.py#L1-L166)
- **`P-288` [HIGH] — `tests/test_physics_engine.py` leaves `22` physics/router functions untested, mutates global `sys.path`, silently skips parity checks, and asserts `len(grads) > 0` instead of checking all parameters** — [`tests/test_physics_engine.py`](tests/test_physics_engine.py#L1-L209)

### MEDIUM, LOW & MINUTE

- **`P-289` [MEDIUM] — `0%` test coverage on `build_html_report.py`, `zone_trainer.py`, and `ml_baselines.py`** — [`tests/`](tests/)
- **`P-290` [MEDIUM] — `tests/test_ml_closures.py` is unseeded/flaky (`atol=2e-2`), tests only 5 solute columns for `#1A` invariance, skips `#1B` membrane-invariance, and checks only 4 of 16 bounds** — [`tests/test_ml_closures.py`](tests/test_ml_closures.py#L1-L79)
- **`P-291` [MEDIUM] — `tests/test_zone_closures.py` test `..._and_monotonicity` NEVER tests monotonicity; skips `conditioned_zpc`, `MonotoneBandRemovalCalibrator.forward()`, Abraham dropout, and 7 of 11 sub-networks** — [`tests/test_zone_closures.py`](tests/test_zone_closures.py#L1-L125)
- **`P-292` [MEDIUM] — `tests/test_data_pipeline.py` tests only `2/11` SMILES repairs, `2/44+` membranes, and zero negative/error cases for `validate_canonical_frame` or `harmonize_diffusivity_si`** — [`tests/test_data_pipeline.py`](tests/test_data_pipeline.py#L1-L107)
- **`P-293` [LOW] — `tests/test_scaffold.py` checks only `3/20` SI constants and never verifies `SequentialMembraneEngine` raises `RuntimeError` when `NO_ADDITIVE_RESIDUAL = False`** — [`tests/test_scaffold.py`](tests/test_scaffold.py#L1-L35)
- **`P-294` [MINUTE] — Unused imports in `test_equation_gating.py`, `test_data_pipeline.py`, and 4 unused imported physics functions in `test_physics_engine.py`** — [`tests/test_equation_gating.py`](tests/test_equation_gating.py#L3-L5), [`tests/test_data_pipeline.py`](tests/test_data_pipeline.py#L3-L12), [`tests/test_physics_engine.py`](tests/test_physics_engine.py#L13-L19)

---

## Prioritized Fix Waves (Recommended Execution Order Before Any Manuscript Drafting)

1. **Wave 1 — Data, Chemistry, Speciation & Registry Integrity (Fixes `P-013`, `P-015`, `P-016`, `P-059`–`P-146`):**
   - Fix acid/base/ampholyte/diacid speciation classification & Davies `z_acid`; fix `2×` ChemAxon radius halving on `3,661` rows; fix `harmonize_diffusivity_si` `3.0×` discontinuity & LeBas `-15.0` 6-ring constant; fix salt-strip-before-MW check (`51` rows); fix `rej > 1.5` Anion corruption (`+98.8 pp`), `divalent_cation` (`3–115×`), Zenodo `1e6×` conc & `Desal-5 DK`/`DL`/`ESPA` registry aliases (`127` rows); deduplicate identical membranes for clean LOMO; switch all cross-corpus deduplication/splits to 14-char InChIKey + NFKC references; stop `r_hyd/r_bare` from entering rod `asphericity`.
2. **Wave 2 — Physics Engine, Router & Gating Unification (Fixes `P-001`–`P-009`, `P-014`, `P-017`–`P-058`, `P-209`–`P-235`):**
   - Wire real measured `crossflow_u_m_s` & turbulent Dittus-Boelter into `engine.py`; mask inactive router logits with `-20` (zero softmax leakage); unify `SequentialMembraneEngine` and `GatedSequentialSimulator` onto a single physics kernel and fix all 3 gating crashes + `EXACT_POINT` violation; fix `X_d_ci` clamp leakage & `Z2` `lambda` leakage in `zone_closures.py`; upgrade `psd_hindered_pore_passage` to `r⁴` volumetric weighting + per-pore `eps_p(r_i)`; add coupled single-salt counter-ion transport & `r_p(A, R_NaCl)` coupon anchoring.
3. **Wave 3 — Honest Benchmarks, Valid Conformal & Clean Training (`P-149`, `P-171`–`P-208`, `P-236`–`P-249`):**
   - Fix `conformal.py` (`inverted_cdf` + `inf/100` finite-sample guard); eliminate all in-sample conformal & in-sample calibrator fitting (use strict OOF / held-out split); filter `~is_pfas` genuinely for any "zero-PFAS" test; give `ml_baselines.py` 100% identical features, log-scaling, one-hot polymer encoding, T3 filtering, and early stopping; fix Phase 2/3 early-stopping loss commensurability & M7 LOMO `val_group_col`; fix Suite D membrane property cloning.
4. **Wave 4 — Reproducibility, CLI, Strict JSON, Docs & Tests (`P-250`–`P-294`):**
   - Support versioned checkpoints in `cli.py` + fix `StopIteration`; add `scikit-learn`/`xgboost` & CLI script to `pyproject.toml`; sanitize `NaN -> null` in all JSON writers; add Parquet dataset cache; rebuild `build_html_report.py` from strict JSON with accurate `ML_CLOSURES_SPEC` & true interior monotonicity checks; expand `tests/` to cover `cli.py`, `metrics.py`, `open_loaders.py`, exact conformal math, and all gating edge cases.

---

## Complete Audited File Inventory (`51 / 51` Python Files + Docs & Disk Artifacts)

- **`heatdraft/`**: `__init__.py`, `constants.py`, `cli.py`, `engine.py`
- **`heatdraft/physics/`**: `__init__.py`, `fluid_solute.py`, `speciation.py`, `membrane_state.py`, `hydrodynamics.py`, `transport.py`
- **`heatdraft/routing/`**: `__init__.py`, `router.py`
- **`heatdraft/data/`**: `__init__.py`, `schema.py`, `chemistry.py`, `membrane_registry.py`, `loaders.py`, `open_loaders.py`, `fetch_open_datasets.py`
- **`heatdraft/closures/`**: `__init__.py`, `empirical.py`, `ml_closures.py`, `zone_closures.py`, `zone_calibrator.py`
- **`heatdraft/training/`**: `__init__.py`, `ml_baselines.py`, `zone_trainer.py`, `run_m2_baseline.py`, `run_m3_ml_closures.py`, `run_m4_final.py`, `run_m6_zone_experiments.py`, `run_m6b_zone_removal_cal.py`, `run_m6c_20pct_band_analysis.py`, `run_m7_zonal_mix_iteration.py`, `run_m8_5band_recovery.py`
- **`heatdraft/gating/`**: `__init__.py`, `contracts.py`, `conditions.py`, `executor.py`
- **`heatdraft/eval/`**: `__init__.py`, `metrics.py`, `conformal.py`, `evaluate_new_datasets.py`, `build_html_report.py`
- **`tests/`**: `test_scaffold.py`, `test_data_pipeline.py`, `test_physics_engine.py`, `test_ml_closures.py`, `test_conformal.py`, `test_equation_gating.py`, `test_zone_closures.py`
- **Root, Docs, Data & Disk Artifacts**: `pyproject.toml`, `.gitignore`, `README.md`, `ROADMAP.md`, `EQUATION_SEQUENCE.md`, `datasets/external/README.md`, `datasets/open_corpus/CATALOG.md`, `docs/`, `reports/*.html`, `runs/**/metrics*.json`, `runs/**/*.pt`
