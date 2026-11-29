# HeatDraft v2 — Living Roadmap

**Goal:** Build a true sequential, condition-routed first-principles NF/RO transport engine in PyTorch where ML strictly fine-tunes *only* the 6 empirical constitutive closures via end-to-end physics gradients (zero additive residual shortcuts).

**Single Source of Truth for Equations:** [`EQUATION_SEQUENCE.md`](EQUATION_SEQUENCE.md)
**Legacy Reference (read-only):** `legacy/` (git tag `v1-legacy-archive`), `docs/`, `heatdraft-next-phase/`

---

## Status Tracker

| Milestone | Status | Summary / Measured Results |
|---|---|---|
| **M0 — Equation Sequence, Archive & Scaffold** | ✅ Done | `EQUATION_SEQUENCE.md` frozen; v1 tagged `v1-legacy-archive` & moved to `legacy/`; clean `heatdraft/` + `tests/` scaffold + frozen PFAS manifest (`4/4` tests pass) |
| **M1 — Clean Data & Membrane Registry** | ✅ Done | 1,501 Nature rows + 2,210 uncensored PFAS rows loaded into identical SI canonical schema (`9/9` tests pass); 0 bad InChIKeys, 0 unit errors, 44/44 Nature membranes in registry |
| **M2 — Pure Sequential Physics Engine (No ML)** | ✅ Done | All 8 sequential stages + Router (`R1`:90, `R2`:486, `R3`:644, `R5`:65, `R6`:133, `R7`:83) verified against `next_phase/` SI formulas (`17/17` tests). Calibrated 7-scalar Pure Physics OOF MAE: **18.33** (Mol, vs 18.89 med), **18.48** (LOMO), **18.92** (Ref); 0–20% bias cut from +79.5 to +31.8 pp |
| **M3 — ML Fine-Tuning of Empirical Closures** | ✅ Done | Disentangled `_ClosureHead` bounded ML closures (`22/22` tests). OOF: Mol **16.37** MAE ($R^2$ **+0.109** vs 0.028 pure / -0.229 med; 15.85 at 120 ep), LOMO **14.52** MAE ($R^2$ **+0.156** vs 15.90 pure / 17.43 med), Ref **17.03** MAE ($R^2$ **+0.092** vs 19.34 med) |
| **M4 — Frozen PFAS Eval, Uncertainty & Inspector** | ✅ Done | One-shot zero-shot eval on 2,167 frozen Tomsovic PFAS rows (`43` honestly abstained by `R0`): **8.28 pp MAE** ($R^2=+0.005$, `90.3%` ≤20pp) — beats **Oracle PFAS median** (`8.84`), Nature median (`9.16`), Pure Physics (`9.09`), and legacy v1 (`10.58`, $R^2=-0.54$). Conformal 80% empirical coverage: **94.9%**; full Stage 1→8 CLI trace live |
| **M5 — Open Corpus + Strict Academic Equation Gating** | ✅ Done | Downloaded 20 open-access membrane sources (`145` tables, `227 MB`); upgraded registry with cited IEPs (`es2c08384`) & PWPs (`es3c08523`); built strict gate-first `heatdraft/gating/` engine (zero silent guessing, physics-propagated intervals, `29/29` tests pass); audited 4,441 rows (`2,231` deduplicated TrOCs + `2,210` PFAS) |
| **M6 — Gate-Conditioned Multi-Corpus Closure Training** | ⬜ Next | Train each of the 6 empirical closures strictly on rows where its physical gate is `ACTIVE_EXACT` (Unified TrOCs + ES&T Ions + unseen-ref PFAS train split), evaluated on frozen unseen-ref PFAS + `Zenodo 17732831` |

---

## Non-Negotiable Ground Rules
1. **No additive residual** — ML acts *only* through the 6 named, bounded empirical closures in `EQUATION_SEQUENCE.md`.
2. **All fitting inside training folds** — calibration, membrane priors, pore re-fits, router slopes, ML closures, and conformal quantiles.
3. **Always compare against two baselines** — (a) Pure Physics (ML off) and (b) Constant Median/Mean baseline, reported overall + per rejection band (`0–20`, `20–50`, `50–80`, `80–100`).
4. **Frozen external test set** — locked in M0 and untouched until M4.
5. **Update this file** at the end of every milestone with actual measured metrics and decisions.

---

## Milestone Log
- **2026-11-29 (M0):** Frozen Stage 0 → 9 equation sequence (`EQUATION_SEQUENCE.md`), tagged legacy repo `v1-legacy-archive`, branched `v2-revamp`, archived old v1 folders into `legacy/`.
- **2026-11-29 (M1):** Built canonical SI schema & loaders unifying 1,501 Nature rows + 2,210 uncensored PFAS rows (0 bad InChIKeys, 0 unit anomalies, 44/44 Nature membranes in curated registry, all 47 columns wired).
- **2026-11-29 (M2):** Implemented differentiable PyTorch sequential physics Stages 1→8 + condition router (`R0–R7`), verified exact parity against `next_phase/` SI equations & MATLAB 1D `bvp4c` ENP. Fixing single-interface counter-ion Donnan blow-up to physical two-interface Donnan dropped untuned textbook pure physics MAE from `19.79` → **`16.91`** (LOMO **`15.69`**), beating constant median (`18.89` / `17.43`) with zero fitted parameters.
- **2026-11-29 (M3):** Implemented 6 physically disentangled, tanh-bounded `_ClosureHead` ML empirical closures (`NO_ADDITIVE_RESIDUAL = True`). Beat pure physics & constant median on Molecule (`16.37` / `15.85`, $R^2$ +0.109/+0.172) and Unseen-Membrane LOMO (**`14.52`**, $R^2$ +0.156).
- **2026-11-29 (M4):** One-shot zero-shot external PFAS evaluation (2,167 scored, 43 `R0`-abstained): **`8.28` pp MAE** ($R^2 = +0.005$, `90.3%` within ±20 pp) — beats Oracle PFAS median (`8.84`), Nature median (`9.16`), Pure Physics (`9.09`), and old v1 (`10.58`, $R^2 = -0.54$). Per-route conformal coverage `94.9%`.

---

## Next Phase Opportunities (M5 — Optional Deepening)
1. **Reduce `0–20%` leaky-neutral bias** (currently ~`+36–38 pp` on Nature): add N33 fold-safe per-membrane neutral pore-radius re-fit + parallel solution–diffusion path inside NF membranes.
2. **Incorporate real experimental cell geometry (`cell_type`)** for the 58 Nature references so Stage 4 Sherwood routing switches accurately between stirred cell / cross-flow / spiral-wound instead of using the unknown-cell fallback.
3. **Interactive web trace dashboard** replacing `legacy/app/` — visualizing the live Stage 1→8 equation ledger, active route weights, conformal band, and ML closure deltas per prediction.
