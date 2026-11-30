# HeatDraft v2 — Living Roadmap

**Goal:** Build a true sequential, condition-routed first-principles NF/RO transport engine in PyTorch where ML strictly fine-tunes *only* named, physically bounded empirical constitutive closures via end-to-end physics gradients (`NO_ADDITIVE_RESIDUAL = True`).

**Single Source of Truth for Equations:** [`EQUATION_SEQUENCE.md`](EQUATION_SEQUENCE.md)
**HTML Report Suite:** [`reports/index.html`](reports/index.html)
**Legacy Reference (read-only):** `legacy/` (git tag `v1-legacy-archive`), `docs/`, `heatdraft-next-phase/`

---

## Status Tracker

| Milestone | Status | Honest Summary / Disk-Verified Results |
|---|---|---|
| **M0 — Equation Sequence, Archive & Scaffold** | ✅ Done | `EQUATION_SEQUENCE.md` frozen; v1 tagged `v1-legacy-archive` & moved to `legacy/`; clean `heatdraft/` + `tests/` scaffold + frozen PFAS SHA-256 manifest |
| **M1 — Clean Data & Membrane Registry** | ✅ Done | 1,501 Nature rows + 2,210 uncensored PFAS rows loaded into canonical SI schema; 11 corrupted SMILES compounds (~67 rows) repaired; diffusivity unit split harmonized; 44/44 Nature membranes in registry |
| **M2 — Pure Sequential Physics Engine (No ML)** | ✅ Done | Stages 1–8 + Router (`R0–R7`) verified `<1e-6` against `next_phase/` SI formulas & MATLAB 1D `bvp4c` ENP. Two-interface Donnan fix cut untuned textbook MAE to `17.07` (Mol), `15.86` (LOMO), `17.07` (Ref), beating constant median (`18.89` / `17.43` / `19.34`) with zero fitting |
| **M3 — Global Bounded ML Closures (`v2.0`)** | ✅ Done | 6 disentangled `_ClosureHead` bounded ML closures (`NO_ADDITIVE_RESIDUAL=True`). OOF: Mol `16.37` ($R^2=+0.109$), LOMO `14.52` ($R^2=+0.156$), Ref `17.03` ($R^2=+0.092$) |
| **M4 — Frozen PFAS Eval, Conformal & CLI** | ✅ Done | Zero-shot on 2,167 frozen PFAS rows (`43` R0-abstained): `8.28` pp MAE ($R^2=+0.005$, vs `8.84` oracle median and `10.58` legacy v1); 80% conformal coverage `94.9%` (`±30.5 pp`); live CLI trace |
| **M5 — Open Corpus + Strict Academic Gating** | ✅ Done | Downloaded 20 open-access membrane sources (`145` tables, `227.2 MB`, `463,586` raw rows); cited IEPs (24 mems) & PWPs (37 mems); strict gate-first executor (`heatdraft/gating/`, zero silent guessing; proved missing `I` & `u` cause `±37.5` / `±27.0 pp` spread on Nature NF rows vs `2.66 pp` on PFAS); audited 4,441 rows |
| **M6 — Zone-Wise Physics + Head-to-Head ML Baselines (`v2.1/v2.2`)** | ✅ Done | Built 7-zone `ZoneSpecializedClosures` + parallel NF matrix SD leakage + asymmetric co-ion/counter-ion Donnan (`β_ci`) + Abraham-dropout + XGBoost/RF/MLP/Unconstrained-Hybrid baselines. LOMO dropped to `13.71` ($R^2=+0.292$, beating XGB `14.62`, RF `15.37`, MLP `15.96`); NF dual-pathway ablation proved `−2.39 pp` gain (`18.31 → 15.92`); learned vs literature $r_p$ Spearman $\rho=0.996$ |
| **M6b/M6c — Post-Physics Monotonic Removal Calibration & 5-Band Forensics** | ✅ Done | Added strictly monotonic `ZPS`, `ZPC`, and 5-band (`20%`-wide) spline calibrators (`34/34` tests). Molecule CV reached `16.01` ($R^2=+0.204$). Forensic 5-band audit pinpointed 3 concrete `0–40%` root causes: monovalent ion dehydration (`NO3-`, `Na+`, `Li+`), small neutral `Z2` leakage (`f_mat=0.45` artificial cap + band imbalance), and 7 pH-10 hydrolysis outliers in Zenodo 2025 |
| **M7 — Ion Partial Dehydration + Ref-Disjoint Single-Salt Mix (`v2.3`)** | ✅ Done | Wired bare ionic radius (`r_bare`) + Born hydration intensity + 644 ref-disjoint `Single_salt` rows + tight defect cap (`4.5%`) + validated per-zone early stopping + 3-seed physics ensemble. Paper-disjoint CV hit `16.34` ($R^2=+0.202$); LOMO $R^2=+0.297$; Ions hit `13.75` ($R^2=+0.496$), though M7 initially compared against M6 XGBoost (fixed in M8) |
| **M8 — Fair Apples-to-Apples 5-Band Low-Removal Recovery** | ✅ Done | Removed `f_mat=0.45` artificial ceiling, uncapped `eps_star` to bulk water `78.0`, widened `#1A` pore bounds to `2.5 nm`, added strict train-only 5-band weighting (`γ ∈ {0.0, 0.50, 0.75}`), and re-ran ALL ML baselines on the exact same `4,962`-row corpus with `r_bare`. **Wins:** Unseen-Ref Ions `13.03` MAE / `Macro5 20.62` / $R^2=+0.576$ at `γ=0.50` (beating Fair XGBoost `17.91` / `+0.405`, Fair RF `21.22`, Fair Hybrid `17.65`); Unseen-Ref PFAS `7.33` / $R^2=+0.198$ at `γ=0.75` (beating Fair XGB `9.31`). **Remaining failures:** Ions↔PFAS `γ` instability under wide `#1A`; Nature Molecule CV still `16.01–16.27` vs Fair XGB `11.48`; `0–40%` OOF still `28–33 pp` |
| **M9 — Decouple Low-Removal Accuracy from `80–100%` & Ions↔PFAS Coupling** | ⬜ Next | Fix the remaining two structural issues exposed by M8 before drafting any manuscript: (1) coupon-specific permeability-derived $r_p(A, R_{\text{NaCl}})$ instead of wide global `#1A` swing so Ions and PFAS don't fight over `#1A`; (2) true membrane-solute neutral leakage physics in `Z2` that predicts `0–40%` accurately WITHOUT needing aggressive band reweighting that degrades `80–100%` |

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
- **2026-11-30 (M8):** Live physics diagnostic exposed `f_mat=0.45` artificial ceiling, `+62%` `z2_rsol` inflation from 5-band imbalance, `eps_star=60` cap, and wide-pore PFAS Donnan over-exclusion at $I=0.05\text{ mM}$. Fixed all four and ran fair apples-to-apples M8 benchmark on identical `4,962` rows (`runs/m8_5band_recovery/metrics.json`). Confirmed strong fair win on Unseen-Ref Ions (`13.03` / $R^2=+0.576$ vs Fair XGB `17.91` / `+0.405`), broke training `0–20%` ceiling (`48.2 → 20.1 pp`), and documented remaining `0–40%` OOF gap and Ions↔PFAS `γ` trade-off as M9 targets.
