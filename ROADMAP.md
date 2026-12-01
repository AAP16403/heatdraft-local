# HeatDraft v2 — Living Roadmap

**Goal:** Build a true sequential, condition-routed first-principles NF/RO transport engine in PyTorch where ML strictly fine-tunes *only* named, physically bounded empirical constitutive closures via end-to-end physics gradients (`NO_ADDITIVE_RESIDUAL = True`).

**Single Source of Truth for Equations:** [`EQUATION_SEQUENCE.md`](EQUATION_SEQUENCE.md)
**Exhaustive Problem Audit (`294` Issues):** [`PROBLEMS_AUDIT.md`](PROBLEMS_AUDIT.md)
**HTML Report Suite:** [`reports/index.html`](reports/index.html)
**Legacy Reference (read-only):** `legacy/` (git tag `v1-legacy-archive`), `docs/`, `heatdraft-next-phase/`

---

## Status Tracker

| Milestone | Status | Honest Summary / Disk-Verified Results |
|---|---|---|
| **M0 — Equation Sequence, Archive & Scaffold** | ✅ Done | `EQUATION_SEQUENCE.md` frozen; v1 tagged `v1-legacy-archive` & moved to `legacy/`; clean `heatdraft/` + `tests/` scaffold + frozen PFAS SHA-256 manifest |
| **M1 — Clean Data & Membrane Registry** | ⚠️ Audited (Critical Bugs) | Loaded Nature (`1,501`) + PFAS (`2,210`), repaired 11 SMILES; **2026-11-30 audit found `2×` halved projection radii, `3.0×` diffusivity discontinuity (`76` sub-atomic `<0.12 nm` rows), wrong LeBas 6-ring `-6.0` vs `-15.0`, salt-strip-before-MW (`51` rows), `PFBSAm` partial-charge inversion, and duplicate LOMO membranes (`PROBLEMS_AUDIT.md` §4)** |
| **M2 — Pure Sequential Physics Engine (No ML)** | ⚠️ Audited (Critical Bugs) | Stages 1–8 + Router built; **audit found `137/1,501` Nature speciation errors (`9.1%`), Davies `z_acid=0` sign bug, ignored `crossflow_u_m_s`, `27.5%` router inactive-route softmax leakage, `r²` vs `r⁴` PSD weighting, Stage 0 bypass, and `17.95 pp` max divergence vs `GatedSequentialSimulator` (§2–3)** |
| **M3 — Global Bounded ML Closures (`v2.0`)** | ⚠️ Audited | `6` `_ClosureHead` closures; **audit found unmasked `abraham_V=1.5` on OOD, `learnable_sharpness=True` mismatch, and `82%` vs `100%` unfair split vs zone models (§5–6)** |
| **M4 — Frozen PFAS Eval, Conformal & CLI** | ⚠️ Audited (Critical Bugs) | **Audit invalidated `"zero PFAS in training"` claim (`133` PFAS rows in Nature, `7` 14-char InChIKeys overlapping Tomsovic), found `+1` order-statistic bug in `conformal.py`, `StopIteration` CLI crash on missing checkpoint, and `100%` CLI incompatibility with v2.2/v2.3 checkpoints (§6, §8–9)** |
| **M5 — Open Corpus + Strict Academic Gating** | ⚠️ Audited (Critical Bugs) | Downloaded `21` open-corpus dirs (`183` cataloged tables, `227.2 MB`; only `3` ingested); **audit found `+98.8 pp` `NO3-` label corruption (`rej > 1.5`), `3–115×` divalent cation inflation, `10⁶×` Zenodo conc error, `127` dropped registry rows (`30%` Zenodo `Desal-5 DK`, `79` `DL` ions), `74`-row 14-char InChIKey leakage in "unseen" ES&T, and `3` reproduced gating crashes + false `EXACT_POINT` (§4, §7)** |
| **M6 — Zone-Wise Physics + ML Baselines (`v2.1/v2.2`)** | ⚠️ Audited (Critical Bugs) | Built 7-zone closures & ML baselines; **audit found `49` PFAS rows in Suite B "zero-PFAS" training, `Z2` `lambda` & `Z3` `X_d_ci` cross-zone leakage, broken `zone_model_v22.pt` ABI, conformal Model A→B mismatch, NF270 surface cloning in Suite D, and `10` missing physics columns + unfiltered T3 rows in `ml_baselines.py` (§5–6)** |
| **M6b/M6c — Post-Physics Calibration & 5-Band Forensics** | ⚠️ Audited (Critical Bugs) | Added `ZPS`/`ZPC`/5-band splines; **audit found `100%` in-sample M6b conformal leakage (`trocs_fit` dead vars), in-sample calibrator fitting everywhere, protocol cherry-picking (`use_staged = proto == "membrane_lomo"`), hidden interior pH non-monotonicity reversals, and invalid JSON `NaN` tokens (§5–6, §9–10)** |
| **M7 — Ion Partial Dehydration + Single-Salt Mix (`v2.3`)** | ⚠️ Audited (Critical Bugs) | Added `r_bare` + `644` `Single_salt` rows; **audit found `r_hyd/r_bare` passed as rod `asphericity` shrinking `Mg²⁺` by `-29%`, buggy LOMO `val_group_col` (`inchikey` not `membrane_name`), `9` shared NFKC papers with Ions, `150 bar` HPRO schema clash, and no matched ML baselines (§2, §4, §6)** |
| **M8 — 5-Band Low-Removal Recovery** | ⚠️ Audited (Critical Bugs) | Uncapped `f_mat`/`eps*`/`#1A` & re-ran baselines on `4,962` rows; **audit found Phase 2/3 incommensurable early-stopping losses, asymmetric `hidden_dim=24`/weighting vs `ml_baselines.py`, no LOMO/monotonicity/checkpoint checks, and upstream data/speciation corruptions contaminating all metrics (§5–6)** |
| **Pre-M9 — Forensic Audit Remediation (Waves 1–4)** | ✅ **Code Complete** *(Re-run pending)* | All code-level fixes across Waves 1–4 completed and verified by **`129 / 129` `pytest` tests (`0` warnings)** ([`PROBLEMS_AUDIT.md`](PROBLEMS_AUDIT.md)): clean data/chemistry/speciation/registry, unified `engine.py` + `gating/` physics, leak-free OOF calibrators & exact split conformal, fair `ml_baselines.py`, ABI-safe checkpoints, strict JSON, CLI, packaging, and synced `build_html_report.py` + `EQUATION_SEQUENCE.md`. **Next step:** re-run M2–M8 training benchmarks to refresh `runs/` JSONs & checkpoints on the clean codebase |
| **M9 — Fundamental Physics & Q1-Grade Modeling** | ⬜ Next (after clean M2–M8 re-run) | After refreshing clean Wave 1–4 baselines: (1) coupled multicomponent salt transport & negative rejection (`P-001`); (2) coupon-anchored $r_p(A, R_{\text{NaCl}})$ (`P-002`); (3) Stern anion adsorption & pore-swelling physics (`P-003`, `P-004`); (4) mechanistic neutral pore partitioning in `Z2` + DOC fouling / module recovery (`P-005`–`P-012`) |

---

## Non-Negotiable Ground Rules
1. **No additive residual** — `NO_ADDITIVE_RESIDUAL = True` enforced at runtime.
2. **Strict apples-to-apples comparisons** — every baseline (`Pure Physics`, `XGBoost`, `Random Forest`, `MLP`, `Unconstrained Hybrid`) MUST receive the exact same training rows, features, and folds.
3. **Report all 5 equal 20% removal bands** (`0–20%`, `20–40%`, `40–60%`, `60–80%`, `80–100%`) plus **Macro-5-Band MAE**, overall MAE, and $R^2$ — never hide `0–40%` failures behind an `80–100%`-dominated average.
4. **Zero silent guessing of missing inputs** — `heatdraft/gating/` propagates physical intervals whenever required inputs (`I`, `u`, `T`) are unmeasured.
5. **Brutal honesty** — state losses and instabilities plainly without softening; do not submit or claim Q1 readiness until the `0–40%` and Molecule CV / PFAS stability gaps are genuinely resolved.

---

## Milestone Log
- **2026-11-29 (M0–M5):** Revamped v1 cleanly from scratch on `v2-revamp`; fixed legacy ED-1/ED-2/ED-6/N11/N18/two-interface Donnan bugs; downloaded 20 open membrane repositories (`227.2 MB`); built strict gate-first academic execution (`heatdraft/gating/`).
- **2026-11-29 (M6–M6c):** Built 7-zone physics closures (`zone_closures.py`), fair ML baselines (`ml_baselines.py`), post-physics monotonic removal calibrators (`zone_calibrator.py`: `ZPS`, `ZPC`, 5-band `20%` spline), and forensic 5-band error audit (`run_m6c_20pct_band_analysis.py`).
- **2026-11-29 (M7):** Added real bare ionic radii (`r_bare`), Born hydration intensity, `644` ref-disjoint `Single_salt` rows, tight `#5C` defect bounds (`max 4.5%`), validated per-zone early stopping, and 3-seed physics ensemble.
- **2026-11-30 (M8):** Live physics diagnostic exposed `f_mat=0.45` artificial ceiling, `+62%` `z2_rsol` inflation from 5-band imbalance, `eps_star=60` cap, and wide-pore PFAS Donnan over-exclusion at $I=0.05\text{ mM}$. Fixed all four and ran M8 benchmark (`runs/m8_5band_recovery/metrics.json`).
- **2026-11-30 (Exhaustive Forensic Audit):** Audited all `51/51` Python files, all `7` corpora, all `9` run JSONs, all `4` checkpoints, all `8` HTML reports, and underlying membrane physics ([`PROBLEMS_AUDIT.md`](PROBLEMS_AUDIT.md)). Documented **`294` distinct deduplicated problems** (`43` CRITICAL, `96` HIGH, `88` MEDIUM, `41` LOW, `26` MINUTE) across 11 dimensions and gated M9 behind a 4-Wave Integrity Remediation plan.
