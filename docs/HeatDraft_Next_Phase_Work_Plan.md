# HeatDraft: Next-Phase Work Plan

### The next targets, and exactly how to reach them — task by task, with the file to change, the code, the test, and the pass/fail criterion

> **What this is.** An operational manual for the next ~12 weeks. It turns the gap audit ([HeatDraft_Gap_Audit_and_Improvement_Roadmap.md](HeatDraft_Gap_Audit_and_Improvement_Roadmap.md)) into a work procedure you can follow day by day.
>
> **How to read it.** Part A sets the targets and ground rules. Parts B–G are the phases, in order. Each task has the same six fields: **Why · Where · Change · Test · Done when · Commit**. Part H is the promotion gate, Part I the schedule, Part J the contingencies.
>
> **Verified code.** Every code block marked ✅ was run in this session. The reusable modules are in [docs/next_phase_code/](next_phase_code/):
> - `transport_equations.py`: standard NF/RO equations, with a passing test file.
> - `eval_tools.py`: metrics, bands, baselines, cluster bootstrap, conformal intervals, worst-feature OOD.
>
> Copy them into `src/` and `scripts/` when you reach the phase that needs them.

---

## Contents

- [Part A — Targets, ground rules and set-up](#part-a--targets-ground-rules-and-set-up)
- [Part B — Phase 0: Correctness and hygiene (week 1)](#part-b--phase-0-correctness-and-hygiene-week-1)
- [Part C — Phase 1: Honest re-baseline (week 2)](#part-c--phase-1-honest-re-baseline-week-2)
- [Part D — Phase 2: Use the data you already have + standard equations (weeks 3–4)](#part-d--phase-2-use-the-data-you-already-have--standard-equations-weeks-34)
- [Part E — Phase 3: Condition-based routing (weeks 5–7)](#part-e--phase-3-condition-based-routing-weeks-57)
- [Part F — Phase 4: Gates and honest uncertainty (weeks 7–8)](#part-f--phase-4-gates-and-honest-uncertainty-weeks-78)
- [Part G — Phase 5: Data acquisition (weeks 3–12, in parallel)](#part-g--phase-5-data-acquisition-weeks-312-in-parallel)
- [Part H — The promotion gate](#part-h--the-promotion-gate)
- [Part I — Schedule, weekly routine and thesis writing](#part-i--schedule-weekly-routine-and-thesis-writing)
- [Part J — Decision points, contingencies and risks](#part-j--decision-points-contingencies-and-risks)
- [Part K — Checklists](#part-k--checklists)

---

# Part A — Targets, ground rules and set-up

## A.1 Where we are today (the starting line)

| Quantity | Today | Source |
|---|---:|---|
| V3 test MAE (369 rows, 36 unseen molecules, single split) | 12.29 pp | `results/coupled_gated_hybrid_results.json` |
| V3 molecule-cluster 95 % CI for MAE | [10.3, 15.0] | ✅ recomputed |
| V3 bias, 0–20 % band / 80–100 % band | +39.5 / −7.6 pp | ✅ recomputed |
| V3 vs legacy on the 42 rows unseen by both | 18.97 vs 22.21 | ✅ recomputed |
| 80 % conformal half-width on V3 residuals (demo) | ≈ 25 pp | ✅ recomputed |
| PFAS: legacy hybrid vs constant median | 10.58 vs 8.86 | ✅ recomputed |
| Membrane-disjoint / paper-disjoint validation | not measured | — |
| Handbook equations live in the rejection path | 16 exact + ~21 simplified | gap audit Part B |
| Workbook columns used by V3 | ~15 of 47 | gap audit C.10 |

## A.2 The targets (what "success" means at the end of this plan)

| # | Target | Metric and how it is measured | Phase 2 checkpoint | Final (Phase 5) |
|---|---|---|---:|---:|
| T1 | Overall accuracy | Mean MAE over 5-fold GroupKFold by molecule (CV-A) | ≤ 11.5 | ≤ 10.0 |
| T2 | Leaky-chemical bias | Bias in the 0–20 % band, CV-A | ≤ +25 | ≤ +12 |
| T3 | NF accuracy | MAE on NF rows, CV-A | ≤ 13.5 | ≤ 11.5 |
| T4 | New-membrane generalisation | Leave-one-membrane-out MAE, top 16 membranes (CV-C) | measured | ≤ 13.0 |
| T5 | New-paper generalisation | Leave-one-reference-out MAE (CV-D) | measured | ≤ 13.5 |
| T6 | PFAS usefulness | MAE on the Tomsovic unseen-reference subset vs constant median | measured (V3) | below the median |
| T7 | Honest uncertainty | Empirical coverage of the nominal 80 % interval, per route | measured | 75–85 % |
| T8 | Explainability invariant | Gate-circulation test + no additive residual path | passes | passes |
| T9 | Physics coverage | Rejection-relevant equations live (exact) | +12 | +22 |

> These are planning targets, not predictions. **Re-set them after Phase 1**, once the fair baseline exists. If Phase 1 changes the picture (for example, CV-A MAE comes out at 14 rather than 12.3), scale the targets proportionally and record the change in the experiment log.

## A.3 Ground rules (non-negotiable)

1. **Freeze a final test set on day 1 and never look at it until Part H.** Use the Tomsovic unseen-reference/unseen-molecule subset plus any newly extracted reference. Write its row IDs to `data/frozen_test_ids.csv` and commit.
2. **All fitting happens inside training folds.** That includes physics calibration, the membrane registry, priors (`parameter_priors.json`), router slopes, modifier heads, pore re-fits and conformal quantiles.
3. **One change per experiment.** Add one equation or one gate, then re-evaluate. Otherwise you cannot say what helped.
4. **Always report four things together:** overall metrics, band table, baselines (constant mean/median), and cluster-bootstrap CI.
5. **Never restore an additive residual** to improve a headline number (Master report §23.10).
6. **Version every artefact.** Nothing is overwritten. Each run goes to `results/runs/<YYYYMMDD>_<short-name>/`.
7. **Physics changes are behind a revision switch**, so the old behaviour stays reproducible for the thesis.

## A.4 Set-up (do this once, ~1 hour)

**Step 1 — Branch and tag the starting point.**

```bash
git checkout main
git tag baseline-2026-09
git checkout -b phase0-correctness
```

**Step 2 — Directory convention.**

```
results/runs/20261001_phase0_skk_fix/
    manifest.json        # what was run, code version, data hash, seeds
    metrics.json         # overall + bands + baselines + CI
    predictions.csv      # per-row, with fold id and route
    notes.md             # what you expected, what happened, decision
```

**Step 3 — A run manifest helper.** Add it to `scripts/run_manifest.py` and call it at the start of every training script:

```python
import hashlib, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def start_run(name: str, config: dict) -> Path:
    run_dir = ROOT / "results" / "runs" / f"{time.strftime('%Y%m%d')}_{name}"
    run_dir.mkdir(parents=True, exist_ok=False)            # refuse to overwrite
    data = (ROOT / "data" / "Nature paper.xlsx").read_bytes()
    manifest = {
        "name": name,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                     text=True, cwd=ROOT).stdout.strip(),
        "git_dirty": bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                         text=True, cwd=ROOT).stdout.strip()),
        "data_sha256": hashlib.sha256(data).hexdigest(),
        "python": sys.version,
        "config": config,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return run_dir
```

**Step 4 — An experiment log.** Keep `docs/experiment_log.md` and add one entry per run:

```markdown
## 2026-10-02 · phase2_add_film_theory
- Hypothesis: adding the R_obs CP correction lowers 80-100 band over-prediction on RO.
- Change: transport_equations.observed_rejection in pore path (commit abc123).
- Result (CV-A): MAE 12.1 → 11.8 [CI of diff −0.6, −0.1]; 0–20 bias +38 → +37; 80–100 MAE 8.7 → 8.2.
- Decision: KEEP. Next: Dechadilok–Deen hindrance.
```

---

# Part B — Phase 0: Correctness and hygiene (week 1)

**Goal.** Fix everything that is simply wrong, before measuring anything. **Exit test:** all README commands run from a clean checkout; new unit tests pass; the calibration file is verifiably loaded.

## P0.1 — Add a physics revision switch (do this first)

- **Why.** P0.2–P0.5 change legacy-engine outputs. You need to reproduce the old numbers for the thesis and compare old against new.
- **Where.** `src/simulate_removal.py`, in the constructor signature (line 185) and body.
- **Change.**

```python
def __init__(self, ..., parameter_reference_provider=None, physics_revision=1):
    ...
    if physics_revision not in (1, 2):
        raise ValueError("physics_revision must be 1 (historical) or 2 (corrected)")
    self.physics_revision = physics_revision
```

- **Test.** `OmniMembraneSimulator(physics_revision=1)` reproduces `results/failure_rows.csv` physics predictions to 1e-9.
- **Commit.** `feat(physics): add physics_revision switch (1=historical, 2=corrected)`

## P0.2 — Fix the Spiegler–Kedem exponent (audit ED-1)

- **Where.** [simulate_removal.py:1177](../src/simulate_removal.py).
- **Change.**

```python
if self.physics_revision >= 2:
    exponent = -(1.0 - sigma) * J_w / P_s_dynamic      # Spiegler–Kedem–Katchalsky
else:
    exponent = -J_w * sigma / P_s_dynamic              # historical (incorrect) form
```

- **Test** (add to `scripts/test_physics_revision.py`). ✅ The reference value was verified with `transport_equations.skk_rejection(0.95, 1, 1) = 0.481`.

```python
from transport_equations import skk_rejection
def test_skk_reference_value():
    assert abs(skk_rejection(0.95, 1.0, 1.0) - 0.481) < 0.002
```

- **Done when.** The test passes and revision 2 runs end to end on 10 rows without errors.

## P0.3 — Apply the observed-rejection (CP) correction (ED-2)

- **Where.** Right after `R_obs = R_pore` ([simulate_removal.py:1183](../src/simulate_removal.py)). `J_w` and `k_mt` are both in scope inside the slice loop.
- **Change.**

```python
R_obs = R_pore
if self.physics_revision >= 2 and J_w > 1e-12:
    cp_modulus = math.exp(min(J_w / k_mt, self.empirical["concentration_polarization_exp_cap"]))
    R_obs = R_pore / (R_pore + (1.0 - R_pore) * cp_modulus) if R_pore > 0 else 0.0
```

> Use **e^{+J/k}**. The handbook's printed minus sign is wrong (ED-14). ✅ `observed_rejection(0.9, 2e-5, 2e-5) = 0.768 < 0.9`, as CP requires.

- **Done when.** A unit test confirms R_obs < R_pore whenever J_w > 0.

## P0.4 — Debye length and Donnan from background ionic strength (ED-6)

- **Where.** [simulate_removal.py:978](../src/simulate_removal.py).
- **Change.**

```python
if self.physics_revision >= 2:
    background_mM = ionic_strength_mM if ionic_strength_mM else self.p.get("default_ionic_strength_mM", 10.0)
    I_mol_m3 = max(background_mM, 1e-6)          # mM == mol/m3
else:
    I_mol_m3 = max(C_feed, 1e-6)                  # historical: trace solute (wrong)
```

- **Done when.** With I = 10 mM, `debye_length_m` ≈ 3.04e-9 (✅ `debye_length_nm(10) = 3.040`).

## P0.5 — Stop deriving ionic strength from the pollutant (DG-3)

- **Where.** [parameter_resolution.py:199-206](../src/parameter_resolution.py).
- **Change.** Replace the `derived_from_feed_concentration` branch:

```python
if name == "ionic_strength_mM":
    derived = ResolvedParameter(
        10.0, 1.0, 50.0,                       # typical synthetic/natural water range
        "background_prior", 0.30, True, spec.units,
    )
```

- **Test.** Update `scripts/test_parameter_resolution.py`: the resolved source is `background_prior`, and the value no longer changes with `C_feed`.

## P0.6 — Signed charge into the solubility function (ED-10)

- **Where.** [simulate_removal.py:1252](../src/simulate_removal.py).
- **Change.** Pass `z` instead of `z_eff` when `physics_revision >= 2`:

```python
S_eff = self.effective_solubility(WS_mg_L, pH_local, pka_local, z if self.physics_revision >= 2 else z_eff)
```

## P0.7 — Load the calibration file, loudly (SW-1)

- **Where.** [simulate_removal.py:399-410](../src/simulate_removal.py).
- **Change.**

```python
@staticmethod
def _load_calibration(path=None):
    import json, warnings
    from pathlib import Path
    path = Path(path) if path else Path(__file__).resolve().parents[1] / "models" / "calibrated_params.json"
    if not path.exists():
        warnings.warn(f"Calibration file not found at {path}; using UNCALIBRATED defaults.", RuntimeWarning)
        return None
    data = json.loads(path.read_text())
    return data.get("params", data) if isinstance(data, dict) else None
```

- **Test.** `OmniMembraneSimulator().p["reject_gain"]` equals the value in `models/calibrated_params.json`, not 1.0.

## P0.8 — Fix broken script paths (SW-2, SW-3)

| File | Line | Replace | With |
|---|---:|---|---|
| `scripts/benchmark_pfas_external.py` | 30 | `ROOT = Path(__file__).resolve().parent` | `ROOT = Path(__file__).resolve().parents[1]` |
| same | 38-39 | `ROOT / "pfas_external_*.{csv,json}"` | `ROOT / "results" / "pfas_external_*"` |
| same | 231 | `ROOT / "Nature paper.xlsx"` | `ROOT / "data" / "Nature paper.xlsx"` |
| same | 307 | `ROOT / "hybrid_residual_model.joblib"` | `ROOT / "models" / "hybrid_residual_model.joblib"` |
| `scripts/calibrate.py` | 74 | `'Nature paper.xlsx'` | `'data/Nature paper.xlsx'` |
| same | 209-211 | `"calibrated_params.json"` | `"models/calibrated_params.json"` (write to a run dir first; copy when accepted) |
| `scripts/failure_analysis.py` | 17 | `'Nature paper.xlsx'` | `'data/Nature paper.xlsx'` |

**Test.** A smoke script, `scripts/test_paths.py`, imports each script's constants and asserts every referenced input file exists.

## P0.9 — Server paths and honest labels (SW-4)

```python
from pathlib import Path
BASE = Path(__file__).resolve().parents[1]
app = Flask(__name__, static_folder=str(BASE / "app"))
hybrid_predictor = HybridRejectionPredictor.load(BASE / "models" / "hybrid_residual_model.joblib")

@app.route('/')
def index():
    return send_from_directory(BASE / "app", "index.html")
```

- Rename the `confidence` field to `input_support` (values `high/medium/low`), and add a note that it is not a probability. Replace it with the conformal interval in Phase 4.
- Remove the neural fallback block, which depends on artefacts that do not exist.

## P0.10 — Chemical identity registry (DG-4)

- **Why.** The MW check misses PFOS rows missing one F, and wrong Hydrocortisone structures.
- **Where.** New script `scripts/build_identity_registry.py`, output `data/identity_registry.csv`.
- **Procedure.**
  1. For each unique (name, CAS), query PubChem by CAS **once** and cache the JSON under `datasets/external/pubchem_cache/`. This needs network access; run it once and commit the cache.
  2. Store `pubchem_cid, canonical_smiles, inchikey`.
  3. For every workbook row, compare the first 14 characters of the row's InChIKey (the skeleton block) with the registry.
  4. Mismatch → quarantine with reason `IDENTITY_INCHIKEY_MISMATCH`.

```python
from rdkit import Chem
def skeleton_key(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToInchiKey(mol).split("-")[0] if mol else None

frame["row_key"] = frame["SMILES"].map(skeleton_key)
frame = frame.merge(registry[["CAS", "inchikey"]], on="CAS", how="left")
frame["identity_ok"] = frame["row_key"] == frame["inchikey"].str.split("-").str[0]
```

- Also group train/test splits by **skeleton key**, not canonical SMILES, so stereo and salt variants stay together.
- **Done when.** About 67 rows are flagged, including all 14 short PFOS rows, and the old 59 are a subset.

## P0.11 — Diffusion-coefficient units (DG-5)

- **Why.** Two populations about 10³–10⁴× apart share one label.
- **Rule.**
  - Typical small-organic D in water is 3–10 × 10⁻⁶ cm²/s. Values below 1e-7 are almost certainly m²/s, so multiply them by 1e4 to get cm²/s.
  - Then cross-check with Hayduk–Laudie. ✅ `hayduk_laudie_cm2_s(150) = 7.9e-6`.

```python
from transport_equations import hayduk_laudie_cm2_s
D = frame["Diffusion coefficient (cm2·s-1)"].astype(float)
D_cm2 = np.where(D < 1e-7, D * 1e4, D)                               # harmonise units
V_mol = frame["V"].astype(float) * 100.0                             # McGowan V (per 100) → cm³/mol
ratio = D_cm2 / np.array([hayduk_laudie_cm2_s(v) for v in V_mol])
frame["D_clean_cm2_s"] = np.where((ratio > 1/3) & (ratio < 3), D_cm2, np.nan)   # guard
```

- **Done when.** The cleaned column has one population, and ≥ 85 % of rows pass the 3× guard. Record the count.

## P0.12 — Repository hygiene (SW-10)

```bash
git rm -r --cached tmp/
git commit -m "chore: stop tracking tmp/ (contained a browser profile)"
```

The browser profile included login data and cookies. Removing it from *history* needs `git filter-repo`, which rewrites history. Decide deliberately, and back up first.

## Phase 0 exit checklist

- [ ] All new tests pass: `python -m pytest scripts -q` (or run each `test_*.py`)
- [ ] `physics_revision=1` reproduces historical numbers exactly
- [ ] Calibration verified loaded
- [ ] README commands run from a fresh clone
- [ ] Identity registry built; the quarantine list is saved in the run dir
- [ ] D column cleaned
- [ ] Merge `phase0-correctness` into `main`; tag `phase0-done`

---

# Part C — Phase 1: Honest re-baseline (week 2)

**Goal.** One fair table comparing every model on the same folds, with baselines and CIs. **Every later decision is judged against this table.**

## P1.1 — The evaluation harness

- **Where.** Copy `docs/next_phase_code/eval_tools.py` → `scripts/eval_tools.py`, then create `scripts/evaluate_models.py`.
- **What it does.**
  1. Load eligible rows (after the P0.10 identity registry).
  2. Build folds:
     - **CV-A:** `GroupKFold(5)` on skeleton InChIKey, repeated with 3 shuffles
     - **CV-C:** leave-one-membrane-out for the top 16 membranes
     - **CV-D:** leave-one-reference-out
  3. For each fold, fit each model on the training part only, predict the held-out part, and save `predictions.csv` with columns `row_id, fold, model, prediction, actual, membrane, molecule, reference, band`.
  4. Compute everything with `eval_tools`.

```python
from sklearn.model_selection import GroupKFold
from eval_tools import metric_table, band_table, baselines, cluster_bootstrap

def cv_a_folds(groups, n_splits=5, repeats=3, seed=0):
    rng = np.random.default_rng(seed)
    for r in range(repeats):
        perm = {g: rng.random() for g in np.unique(groups)}      # shuffle group order
        order = np.argsort([perm[g] for g in groups])
        for k, (tr, te) in enumerate(GroupKFold(n_splits).split(order, groups=groups[order])):
            yield f"r{r}k{k}", order[tr], order[te]
```

- **Cost control.** Physics calibration with 120 Optuna trials per fold is slow. For CV use **40 trials, warm-started** from the global best (`study.enqueue_trial(best_params)`). Record that as a known approximation.

## P1.2 — Fair legacy baseline

- **Why.** The legacy hybrid trained on 251 of the V3 test rows (EV-1).
- **How.** Refactor `scripts/train_hybrid_residual.py` so its data loading and model fitting are functions: `fit_legacy_hybrid(train_rows) -> predictor`. Call it inside the harness on each training fold, with:
  - the calibrated engine (P0.7)
  - **no** coarse scrubber (use the P0.10 identity quarantine instead)
- **Done when.** Legacy and V3 are compared on identical held-out rows. The old 10.55 figure is retired from the headline.

## P1.3 — Run V3 on the PFAS corpus

- **Where.** `scripts/benchmark_pfas_external.py` (after P0.8).
- **Change.** Add a `--model coupled` option that loads `CoupledPhysicsHybrid.load(ROOT/"models"/"coupled_gated_hybrid.joblib")`. Map each Tomsovic row to V3 inputs:
  - `pore_radius_nm` ← the existing permeance-percentile proxy
  - `ionic_strength_mM` ← the Tomsovic ionic-strength column (V3 accepts it)
  - `pH`, `membrane_type`
  - `solute_charge_is_effective=False` plus `pka`
- **Report** V3, legacy, physics-only, constant median and class-mean baselines, overall and by band, with a **reference-cluster** CI.

## P1.4 — Constant and class baselines everywhere

`eval_tools.baselines(y_train, y_test, class_train, class_test)` gives three baselines: constant mean, constant median, and a membrane-class (NF/RO) mean. ✅ tested.

## P1.5 — The Phase 1 report (template)

Put it in `results/runs/<date>_phase1_rebaseline/notes.md` and summarise it in the experiment log:

```markdown
| Model | CV-A MAE [95% cluster CI] | 0–20 bias | 80–100 MAE | CV-C MAE | CV-D MAE | PFAS MAE |
|---|---|---|---|---|---|---|
| Constant median | | | | | | |
| Class mean (NF/RO) | | | | | | |
| Legacy hybrid (fair, calibrated) | | | | | | |
| Gated physics V2 | | | | | | |
| Gated residual V2 | | | | | | |
| Coupled V3 | | | | | | |
```

✅ For reference, the cluster bootstrap on today's single split gives V3 [10.26, 14.96], V3 − base [−1.89, +0.32] (so the physics-to-V3 gain is not yet significant at molecule level), and V3 − legacy (contaminated) [−0.09, +3.23].

## Phase 1 decision point

| Outcome | Action |
|---|---|
| V3 ≤ fair legacy on CV-A (CI of diff includes or is below 0) | Proceed with V3 as the base architecture |
| V3 clearly worse than fair legacy (CI of diff entirely > +1 pp) | Proceed anyway (the architecture is kept for explainability), but add a Phase 2 task: port the legacy features V3 lacks (LSER, WS) first |
| Any model fails to beat the constant median on PFAS | Expected; Phase 3 route R6 and Phase 5 data are the response |

Re-set the targets in A.2 using these numbers.

---

# Part D — Phase 2: Use the data you already have + standard equations (weeks 3–4)

**Goal.** Replace V3's heuristics with standard equations, one at a time, using only data already on disk. **Branch:** `phase2-equations`. **Rule:** one equation per experiment, evaluated on CV-A (and CV-C when the equation is membrane-related).

## P2.1 — Install the equation module

```bash
copy docs\next_phase_code\transport_equations.py src\transport_equations.py
copy docs\next_phase_code\test_transport_equations.py scripts\test_transport_equations.py
python scripts\test_transport_equations.py      # must print ALL OK
```

✅ Verified values the tests check:

| Function | Input | Output |
|---|---|---|
| `stokes_einstein` | r = 0.4 nm | 6.13 × 10⁻¹⁰ m²/s |
| `debye_length_nm` | 10 mM | 3.04 nm |
| `skk_rejection` | σ = 0.95, J/P_s = 1 | 0.481 |
| `observed_rejection` | R = 0.9, J/k = 1 | 0.768 |
| `donnan_partition` | z = −1, X = −50, c = 10 | 0.193 (co-ion); counter-ion 5.19 |
| `dechadilok_deen` | λ = 0.3 | Φ = 0.49, K_d = 0.415, K_c = 1.316 |
| `site_speciation` | glycine at pH 7 | z_mean ≈ 0, **z_site_sq ≈ 2.0**, f_zw ≈ 1.0 |
| `site_speciation` | ibuprofen at pH 7 | z_mean ≈ −0.99 |
| `dspm_neutral_rejection` | λ = 0.6, 5 bar, 8 LMH/bar | 0.476 |

## P2.2 — Wire the unused workbook columns into V3 (DG-6)

- **Where.**
  - `_conditions()` in [scripts/train_independent_gated_hybrid.py:97-123](../scripts/train_independent_gated_hybrid.py)
  - `GatedTransportSimulator.simulate()` in [src/gated_hybrid_simulator.py](../src/gated_hybrid_simulator.py)
- **Change in `_conditions()`:**

```python
"stokes_radius_nm": _num(row.get("Compound stokes radius rs (nm)")),
"membrane_charge_density_molm3": _num(row.get("MB volume charge density, δm (mol·m-3)")),
"abraham": [_num(row.get(k)) for k in ("E", "S", "A", "B", "V")],
"pka2": _num(row.get("pKa2")),
"mwco_da": _num(row.get("MB MWCO (Da)")),
"max_projection_nm": None if _num(row.get("Max projection (Å)")) is None else _num(row.get("Max projection (Å)")) * 0.1,
"diffusion_cm2_s": _num(row.get("D_clean_cm2_s")),          # from P0.11
"water_solubility_mg_l": _num(row.get("WS (mg/L)")),
```

- **Change in `simulate()`.** Read each new input with its own confidence, and fall back to the current behaviour when it is missing. For example, the Donnan charge:

```python
X_d = _finite(inputs.get("membrane_charge_density_molm3"))
if X_d is not None:
    rho = p["donnan_scale"] * abs(X_d) / (2.0 * max(ionic_strength, EPS))   # measured-derived δm
    donnan_input_conf = ionic_confidence * charge_state_confidence * 0.8
else:
    rho = p["donnan_scale"] * 0.37 * abs(zeta) / (2.0 * max(ionic_strength, EPS))   # old heuristic
```

- **Schema change.** New inputs change `HYBRID_FEATURES` and the payload schema. Bump `version` to `"coupled-gated-v4"`, keep the V3 code path loadable, and retrain.
- **Done when.** V4 trains, and **for each column group added, one ablation run** shows its CV-A effect (keep it or drop it).

## P2.3 — Equation replacements, in this order (one experiment each)

| Order | Replace (V3 line) | With | Data used | Expected effect |
|---:|---|---|---|---|
| 1 | Sphere from MW/1.20 (`:190-194`) | Workbook Stokes radius; min projection when available (N8) | 100 % | More consistent λ |
| 2 | Workbook r_p | **Per-membrane re-fit r_p (N33, P2.4)** | neutral rows | Removes the λ > 1 artefact on 77.5 % of rows |
| 3 | Sigmoid steric entry (`:328-330`) | Ferry Φ + Dechadilok–Deen K_c, K_d (N5, N6) | λ | Correct hindrance in 0.4 < λ < 0.95 |
| 4 | `pressure_drive = P/(P+3)` (`:375`) | J_w = A·ΔP with class-prior A (NF 8, RO 3 LMH/bar), then SKK with the correct exponent (N1, N22) | pressure | Flux dependence becomes physical |
| 5 | `cp_penalty` sigmoid (`:376-378`) | Film theory R_obs (N3), with k from a class-prior Sherwood | J_w | Correct CP direction |
| 6 | Zeta heuristic in Donnan (`:345`) | δm (N9) | 100 % | Removes the free 0.37 |
| 7 | Single-pKa charge (`:208-216`) | `site_speciation` (N18/N19): z_mean → Donnan, z_site_sq → Born/dehydration | pKa1, pKa2 | Zwitterions stop looking neutral |
| 8 | Dielectric heuristic (`:356`) | Born with z_site_sq and a pore permittivity (N15) | z, r | Physical charge² scaling |
| 9 | `sd_raw` heuristic (`:392-396`) | B = D_m·K_m/δ with LSER log K_m (N22–N24) | Abraham 100 % | Better small-neutral RO leakage |
| 10 | Diffusivity absent | Cleaned workbook D, else Hayduk–Laudie (N25/N34) | 90 % | Proper Péclet numbers |

**The per-experiment procedure (repeat for each row of the table):**
1. Implement the replacement behind a flag in `DEFAULT_PARAMETERS` or a `physics_revision` for the gated engine.
2. Add a unit test for the new function (reference value) **and** a circulation test (changing its input changes the output).
3. Recalibrate the physics (Optuna, training folds only, 40–120 trials).
4. Run CV-A, and CV-C if the change is membrane-related.
5. Log it. **Keep** if the CV-A MAE diff CI upper bound is below +0.3 **and** no band worsens by more than 1 pp. Otherwise **revert** and note why.

## P2.4 — Per-membrane pore re-fit (N33), the most important single fix

- **Why.** The workbook r_p (from MWCO) and r_s (from MW) are on inconsistent bases.
- **Procedure** (training folds only):
  1. For each membrane with ≥ 8 neutral training rows (|z| < 0.05), fit r_p by minimising MAE of `dspm_neutral_rejection(r_s/r_p, J_w, D, Δx/ε)`. Here Δx/ε comes from Hagen–Poiseuille with the class-prior permeability.
  2. Membranes with fewer rows get the **median ratio** (re-fit / workbook) of their class, applied to the workbook value.
  3. Store the result in the membrane registry with `source: "neutral_refit_fold_k"`.

✅ Verified feasibility (illustration only: fitted on **all** neutral rows, not folds):

```python
from scipy.optimize import minimize_scalar
from transport_equations import dspm_neutral_rejection, stokes_einstein, dx_over_eps_from_lp, LMH_TO_M_S
LP = {"NF": 8.0, "RO": 3.0}                                     # LMH/bar, placeholder class priors
def refit_pore(rows, cls):
    rs = rows["Compound stokes radius rs (nm)"].values * 1e-9
    P = rows["Pressure (kPa)"].values / 100.0
    y = rows["Removal rate (%)"].values / 100
    lp = LP[cls] * LMH_TO_M_S / 1e5                                  # m s-1 Pa-1
    def loss(rp_nm):
        rp = rp_nm * 1e-9; dx = dx_over_eps_from_lp(rp, lp)
        pred = [dspm_neutral_rejection(r / rp, lp * p * 1e5, stokes_einstein(r), dx) for r, p in zip(rs, P)]
        return np.mean(np.abs(np.array(pred) - y))
    res = minimize_scalar(loss, bounds=(0.15, 1.5), method="bounded")
    return res.x, res.fun * 100
```

| Membrane | n neutral | Workbook r_p | Re-fit r_p | MAE (steric DSPM only) |
|---|---:|---:|---:|---:|
| BW30 (RO) | 32 | 0.218 | 0.423 | 5.5 |
| LFC1 (RO) | 15 | 0.218 | 0.404 | 0.4 |
| SW30XLE (RO) | 21 | 0.218 | 0.296 | 2.1 |
| XLE (RO) | 85 | 0.213 | 0.273 | 12.7 |
| NF90 | 118 | 0.239 | 0.468 | 13.8 |
| NF200 | 19 | 0.401 | 0.608 | 8.4 |
| NF270 | 96 | 0.430 | 0.749 | **23.8** |
| TS80 | 50 | 0.320 | 0.577 | **24.4** |
| LE440 (RO) | 35 | 0.218 | 0.469 | 19.9 |
| UTC70 (RO) | 16 | 0.171 | 0.481 | 18.4 |

**How to read this.**
- On a consistent size basis, the fitted pore radii are 1.3–2.2× the workbook values. That matches V3 constantly pushing `pore_scale` up.
- Where size exclusion alone still leaves 18–24 pp error (NF270, TS80, LE440, UTC70), the missing physics is the **polymer and hydrophobic paths**. That is exactly what routes R1/R4 target in Phase 3.

## P2.5 — Iterated modifier targets (fixes the V3 training weakness)

- **Where.** `derive_modifier_targets` in [scripts/train_coupled_gated_hybrid.py:47-87](../scripts/train_coupled_gated_hybrid.py).
- **Change.** Replace the single linearised step with 5 damped Gauss–Newton (Levenberg–Marquardt) iterations per row, re-evaluating the sensitivities each time and capping the cumulative change at the allowance:

```python
def derive_modifier_targets_lm(simulator, row, base_value, allowance, iters=5, prior=36.0, damping=1.0):
    delta = np.zeros(len(COUPLED_PARAMETERS))
    for _ in range(iters):
        overrides = {n: float(np.clip(simulator.parameters[n] * math.exp(d), *PARAMETER_BOUNDS[n]))
                     for n, d in zip(COUPLED_PARAMETERS, delta)}
        current = simulator.simulate(row["smiles"], **{**row["conditions"],
                                     "equation_parameter_overrides": overrides}).physics_prediction
        s = local_sensitivities(simulator, row, overrides)          # as in the current code, around `overrides`
        e = row["actual"] - current
        A2s = allowance ** 2 * s
        step = e * A2s / (float(s @ A2s) + prior * damping)
        delta = np.clip(delta + step, -allowance * 2, allowance * 2)
        if abs(e) < 1.0 or np.linalg.norm(s) < 1e-6:
            break
    return delta
```

- **Done when.** The high-band (80–100) MAE of V4 is within 0.5 pp of base physics, while the low bands improve (the Master report §23.9 acceptance idea).

## Phase 2 exit criteria

- [ ] T1 ≤ 11.5, T2 ≤ +25, T3 ≤ 13.5 on CV-A (or the re-set values)
- [ ] CV-C and CV-D measured and logged
- [ ] Each kept equation has a unit test and a circulation test
- [ ] Merge; tag `phase2-done`

---

# Part E — Phase 3: Condition-based routing (weeks 5–7)

**Goal.** Different physics for different regimes, blended softly. **Branch:** `phase3-routing`.

## P3.1 — The router module (`src/router.py`)

```python
import math
import numpy as np

def _s(x):
    return 1.0 / (1.0 + math.exp(-max(min(x, 50), -50)))

ROUTES = ["R1_dense_sd", "R2_steric_nf", "R3_charged", "R4_sorption",
          "R5_zwitterion", "R6_pfas", "R7_structure_limited"]

def routing_variables(state):
    """All from resolved inputs; see gap audit G.2."""
    return {
        "lam": state["r_s_nm"] / state["r_p_refit_nm"],
        "xi": state["debye_nm"] / state["r_p_refit_nm"],
        "z_abs": abs(state["z_mean"]),
        "f_zw": state["f_zwitterion"],
        "logd": state["logd"],
        "tau": state["time_min"] / max(state["t_breakthrough_min"], 1e-6) if state["time_min"] else 10.0,
        "is_ro": 1.0 if state["membrane_class"] == "RO" else 0.0,
        "is_pfas": 1.0 if state["is_pfas"] else 0.0,
    }

def route_logits(v, beta):
    """Centres are physical and fixed; only slopes beta (per route) are fitted."""
    neutral = _s((0.1 - v["z_abs"]) / 0.05)
    return {
        "R1_dense_sd":   beta["R1"] * (v["is_ro"] + neutral + _s((0.8 - v["lam"]) / 0.1)),
        "R2_steric_nf":  beta["R2"] * ((1 - v["is_ro"]) + neutral + _s((2.5 - v["logd"]) / 0.3)),
        "R3_charged":    beta["R3"] * (2 * _s((v["z_abs"] - 0.1) / 0.05) + _s((v["xi"] - 0.1) / 0.05)),
        "R4_sorption":   beta["R4"] * (_s((v["logd"] - 2.0) / 0.3) + _s((5 - v["tau"]) / 1.0) + neutral),
        "R5_zwitterion": beta["R5"] * 3 * _s((v["f_zw"] - 0.5) / 0.1),
        "R6_pfas":       beta["R6"] * 3 * v["is_pfas"],
        "R7_structure_limited": beta["R7"] * 3 * _s((v["lam"] - 1.2) / 0.05),
    }

def route_weights(v, beta, T=0.5):
    logits = route_logits(v, beta)
    m = max(logits.values())
    ex = {k: math.exp((x - m) / T) for k, x in logits.items()}
    tot = sum(ex.values())
    return {k: e / tot for k, e in ex.items()}
```

## P3.2 — Experts: what each route computes

Each expert is a function `passage = expert(state, theta_k)` built from `transport_equations`:

| Route | Passage computed as | θ_k (fitted per route) |
|---|---|---|
| R1 dense SD | `J/(J + B)` with B from LSER log K_m and D_m; film CP | LSER coefficients (6), D₀ |
| R2 steric NF | `1 − dspm_neutral_rejection(λ, J, D, Δx/ε)` with re-fit r_p; optional PSD | PSD σ* per class, Δx/ε scale |
| R3 charged | Steric × Donnan(δm, I) × Born(z_site_sq) partition into SKK with the hindered P_s | ε_pore, donnan scale |
| R4 sorption | R1 or R2 passage × a time-dependent adsorption transient | log K_mw slope/intercept, q_max scale |
| R5 zwitterion | Steric × Born(z_site_sq) × dehydration; **no** Donnan co-ion rule | hydration factor |
| R6 PFAS | R3 with head-group charge and chain-length size; micelle guard | head-group ε* |
| R7 structure-limited | defect fraction only | f_def per class |

Final passage: `P = Σ w_k P_k`. Blending passages is mass-conservative, because parallel fluxes add. **Never blend rejections.**

## P3.3 — Training procedure

1. **Initialise:** β = 1 for all routes, T = 0.5. θ_k starts from literature or Phase-2 values.
2. **Alternate:** fit θ_k by Optuna on training folds, with each row weighted by its w_k. Then fit β and T by minimising validation MAE with θ fixed. Repeat 2–3 rounds.
3. **Per-route ML modifier heads.** One small Extra-Trees model per route, trained on rows where w_k > 0.3, predicting bounded log-modifiers of θ_k only.

## P3.4 — Tests you must add

| Test | What it checks |
|---|---|
| `test_route_weights_sum_to_one` | Σw = 1 for random inputs |
| `test_router_smooth` | a 1 % change in any routing variable moves no weight by more than 0.3 |
| `test_zwitterion_routes_to_R5` | glycine at pH 7 → w_R5 > 0.5 |
| `test_charged_acid_routes_to_R3` | ibuprofen at pH 7 on NF → w_R3 > 0.5 |
| `test_large_solute_routes_to_R7` | λ = 1.5 → w_R7 > 0.5 |
| `test_passage_blend_bounds` | 0 ≤ P ≤ 1 always |
| `test_gate_circulation` | every expert with w > 0.02 changes the output when its θ is perturbed |

## Phase 3 exit criteria

- [ ] Each route's CV-A MAE on its own rows (w_k > 0.5) ≤ the Phase-2 single-graph MAE on those rows
- [ ] Tryptophan and glutamine bias within ±10 pp
- [ ] Small-neutral NF rows (Ethanol, Benzoic acid, …) bias reduced by ≥ 30 %
- [ ] Merge; tag `phase3-done`

---

# Part F — Phase 4: Gates and honest uncertainty (weeks 7–8)

**Goal.** Confidence you can defend, with intervals that really cover. **Branch:** `phase4-uncertainty`.

## P4.1 — Provenance-based input confidence (G-prov)

Replace the hard-coded confidences in `simulate()` (0.20, 0.25, 0.30, 0.45, 0.58, 0.62, 0.65, 0.85, 0.90, 0.95) with `ResolvedParameter.confidence` from `ParameterResolver`. Route every V4 input through `resolve()`, with `policy="infer"` and the priors built **per fold**.

## P4.2 — Expected value instead of "fade to no exclusion" (G-unc, fixes GP-1)

- **Now:** `applied = 1 − w(1 − φ)`. Low confidence pushes toward no exclusion.
- **New:** keep the mechanism at full weight, and propagate input uncertainty by Monte Carlo over the resolved intervals (the resolver's `sample()` already exists):

```python
samples = resolver.sample(resolved, samples=64, seed=resolver.deterministic_seed(context))
preds = np.array([predict_point({**inputs, **s}) for s in samples])
point = float(np.mean(preds)); lo, hi = np.percentile(preds, [10, 90])
```

**The masking test** (add to the tests):

```python
def test_masking_does_not_shift_expected_value():
    full = model.predict(smiles, **inputs_full)
    masked = model.predict(smiles, **{**inputs_full, "contact_angle_deg": None})
    assert abs(masked["prediction"] - full["prediction"]) < 3.0            # no systematic shift
    assert masked["interval_width"] >= full["interval_width"]              # but wider interval
```

## P4.3 — Worst-feature OOD (G-ood-max)

✅ `eval_tools.worst_feature_ood(x, lower, upper, critical_idx)` returns (max over critical features, mean over all). Use the **max** in the coupling gate, with the critical features being λ, r_p, pH, |z|, logD, pressure and δm:

```python
ood_max, ood_mean = worst_feature_ood(vector, lower, upper, CRITICAL_IDX)
domain_gate = math.exp(-2.0 * max(ood_max, ood_mean))
```

## P4.4 — Clash gate fitted, not fixed

Replace the constant 0.65 with `exp(−k·clash)`. Choose k on validation by grid over [0, 0.5, 1, 2, 4, 8] under the constraint *conflict-row validation MAE must not exceed base physics*. Pick the smallest k that satisfies it.

## P4.5 — Monotone sign guard (G-sign)

Physics says rejection must not *fall* when pore_scale *falls*, and so on. With scikit-learn ≥ 1.4, `HistGradientBoostingRegressor(monotonic_cst=...)` and the tree models support monotone constraints for single-output regression. So train **one model per modifier** instead of one multi-output Extra-Trees, and constrain the physically signed features (for example λ ↑ ⇒ pore_scale modifier must not ↑).

## P4.6 — Route × tier conformal intervals (makes "confidence" a probability)

✅ Verified with `eval_tools.mondrian_conformal`. On a demo half-split of today's holdout, the 80 % interval gives **86 % empirical coverage with a mean width of about 50 pp** (half-width ≈ 25). That is honest and currently wide; narrowing it is the real measure of progress.

```python
table, pooled = mondrian_conformal(cal_y, cal_pred, cal_strata, alpha=0.2)   # strata = route|tier
cov, width = coverage(test_y, test_pred, test_strata, table, pooled)
```

**Procedure.**
1. Split each training fold into fit and calibration parts (grouped by molecule).
2. Compute the quantiles on the calibration part.
3. Report coverage and width on the held-out fold.
4. Store the quantile table in the model payload.

## P4.7 — Abstention (G-abstain)

Return `{"prediction": None, "interval": [lo, hi], "reason": ...}` when any of these hold:
- the interval width is above 40 pp
- ood_max > 1
- the identity check fails

Report the **abstention rate** alongside the MAE on answered rows. A model that abstains on 30 % is not comparable to one that answers everything unless both numbers are shown.

## P4.8 — Server output

Replace the gate-based `confidence` with `interval_80 = [lo, hi]`, plus `route_weights` and `abstained`. Update `app/app.js` to show the range.

## Phase 4 exit criteria

- [ ] T7: coverage 75–85 % per route on CV-C
- [ ] Masking test passes
- [ ] Conflict rows never worsen under coupling
- [ ] Merge; tag `phase4-done`

---

# Part G — Phase 5: Data acquisition (weeks 3–12, in parallel)

**Goal.** Supply the conditions the physics needs. **This runs alongside Phases 2–4, about 1 day per week.**

## G.1 — Per-reference conditions (the biggest unlock)

**Output file:** `data/reference_conditions.csv`, one row per (reference, experiment series):

| Column | Type | Example | Notes |
|---|---|---|---|
| reference | str | exact string from the workbook `Reference` | join key |
| series_id | str | `R12-S2` | when one paper has several set-ups |
| membranes | str | `NF270;NF90` | |
| cell_type | enum | `stirred` / `crossflow_flat` / `spiral` | needed for routing G.4 |
| temperature_c | float | 20 | |
| background_electrolyte | str | `NaCl 10 mM + NaHCO3 1 mM` | free text, as written |
| ionic_strength_mM | float | 11.0 | computed from the above |
| ca_mM, mg_mM | float | 1.0 | |
| doc_mg_l | float | 0 | |
| flux_lmh | float | 20 | or the pure-water permeability below |
| pwp_lmh_bar | float | 12.5 | |
| crossflow_m_s | float | 0.3 | |
| stirring_rpm | float | 400 | stirred cells |
| recovery_pct | float | 5 | |
| sampling_time_min | float | 1440 | check against the workbook's 10-min placeholders |
| fouled | bool | false | e.g. the silica-fouling paper |
| page_ref | str | `p.4, Table 1` | where you found it |
| extractor | str | initials | |
| confidence | enum | `stated` / `inferred` / `missing` | |

**Procedure.**
1. **Rank references by row count.** The top 20 cover about 80 % of rows.
   ```python
   df["Reference"].value_counts().head(20)
   ```
2. **Read each paper's methods section**, fill one row per series, and note the page.
3. **Double-enter 10 %** of the references (a second pass, a week later). Disagreement above 10 % on any numeric field → re-check that paper.
4. **Merge onto the workbook by reference** (and membrane where needed). Every merged value gets provenance `source: "paper_methods"` with confidence 0.9 if stated, 0.6 if inferred.
5. **Recompute the complete-case count.** Target: ≥ 40 % of rows with ionic strength + temperature + (flux or permeability).

## G.2 — Membrane passport (`models/membrane_registry.json`)

Schema: see the gap audit Part J. Fill order:
1. The **16 membranes** covering 81 % of rows: NF270, NF90, XLE, TS80, NF200, BW30, NTR7450, LFC1, ESPA, UTC60, UTC70, Desal-HL, …
2. **Per field:** material; active-layer thickness; pure-water permeability (from the data sheet, then literature); MWCO; DSPM-fitted r_p and Δx/ε (literature *or* the P2.4 re-fit); zeta vs pH curve and IEP; pore spread σ*; contact angle with method.
3. **Every value needs a source string and a confidence.** Do not fill a field without a source; leave it empty and let the resolver infer it.

## G.3 — Descriptors

- **pKa set per structure.** Record every ionisable group with its type (acid/base), so `site_speciation` can use it. The sources are EPA CompTox/OPERA or ChemAxon. Save to `data/pka_sites.csv` with columns `inchikey, pka, site_type, source`.
- **Dipole moment and molar volume** (xtb or DFT), for neutral-polar dielectric effects.

## G.4 — Train with the Tomsovic PFAS corpus

1. **Split** its references into *overlapping* (7 shared with the workbook) and *unseen*. The unseen-reference, unseen-molecule rows are the **frozen external test** (A.3 rule 1). The rest can join training.
2. **Map its columns:**

   | Tomsovic column | Model input |
   |---|---|
   | ionic strength | `ionic_strength_mM` |
   | mono/divalent cations | `ca_mM`, … |
   | DOC | `doc_mg_l` |
   | pure-water permeance | `pwp_lmh_bar` (feeds N1/N14 directly) |
   | temperature | `temperature_c` |
   | dipole | dipole |
   | system type | `cell_type` |

3. **Censored rows** (">X %"): train with a censored loss.
   ```python
   def censored_abs_loss(pred, y, right_censored):
       return np.where(right_censored, np.maximum(0.0, y - pred), np.abs(pred - y))
   ```

## G.5 — Ask for the Jeong et al. AFFF dataset

Email the authors of Zenodo 10.5281/zenodo.13978802 asking for `AFFF_data_final_20240308.xlsx`. It has IEP and ionic strength columns. Log the request date.

---

# Part H — The promotion gate

Implement as `scripts/promotion_gate.py`. It reads two runs' `predictions.csv` (candidate C, incumbent B) on identical folds and prints PASS/FAIL per criterion:

```python
import numpy as np, pandas as pd
from eval_tools import metric_table, band_table, cluster_bootstrap, coverage

def promotion_gate(pred: pd.DataFrame, cand: str, inc: str, ext: pd.DataFrame | None = None):
    """pred columns: actual, molecule, band, route, <cand>, <inc>, <cand>_lo, <cand>_hi"""
    y = pred["actual"].values
    res = {}
    boot = cluster_bootstrap(y, {cand: pred[cand], inc: pred[inc]}, pred["molecule"], B=5000)
    lo, hi = boot[inc]["diff_vs_" + cand]             # CI of (inc - cand)
    res["P1_non_inferior"] = -lo < 0.5                  # CI of (cand - inc) is (-hi, -lo); its upper end < +0.5
    bc, bi = band_table(y, pred[cand]), band_table(y, pred[inc])
    ok_bands = all(c.mae <= i.mae + 1.0 for c, i in zip(bc.itertuples(), bi.itertuples()) if c.n >= 30)
    res["P2_band_aware"] = ok_bands and bc.mae.mean() < bi.mae.mean()
    res["P3_band_bias"] = bool((bc.bias.abs() <= 15).all())
    if ext is not None:
        base = np.full(len(ext), ext["train_class_mean"])
        res["P4_beats_baseline"] = (np.mean(np.abs(ext[cand] - ext["actual"]))
                                    < np.mean(np.abs(base - ext["actual"])))
        res["P7_external_size"] = (len(ext) >= 200 and ext["membrane"].nunique() >= 5
                                   and ext["reference"].nunique() >= 3)
    inside = (pred["actual"] >= pred[f"{cand}_lo"]) & (pred["actual"] <= pred[f"{cand}_hi"])
    per_route = inside.groupby(pred["route"]).mean()
    res["P5_calibrated"] = bool(((per_route >= 0.75) & (per_route <= 0.85)).all())
    res["P6_invariants"] = run_invariant_tests()        # gate circulation + no additive path
    return res
```

**Rules.**
- Run it once on CV-A and CV-C, and **once only** on the frozen external set at the very end.
- All seven criteria must pass. If one fails, **do not** re-weight or relax criteria after seeing the result. Fix the model and rerun on CV, and use the frozen set only when CV passes.

---

# Part I — Schedule, weekly routine and thesis writing

## I.1 Timeline

```mermaid
gantt
  dateFormat  YYYY-MM-DD
  title HeatDraft next phase
  section Core
  Phase 0 correctness        :p0, 2026-09-28, 7d
  Phase 1 re-baseline        :p1, after p0, 7d
  Phase 2 equations          :p2, after p1, 14d
  Phase 3 routing            :p3, after p2, 21d
  Phase 4 uncertainty        :p4, after p3, 10d
  Promotion evaluation       :p6, after p4, 4d
  section Data (parallel)
  Reference conditions       :d1, after p0, 42d
  Membrane passports         :d2, after p1, 35d
  PFAS corpus integration    :d3, after p2, 21d
  section Writing
  Methods chapter updates    :w1, after p1, 60d
```

## I.2 Weekly routine

| Day | Activity |
|---|---|
| Monday | Pick the week's 2–4 tasks from the current phase; write the hypotheses in the experiment log |
| Tue–Thu | Implement → test → run → log (one change per run) |
| Wednesday afternoon | Data extraction (Part G), about 3 hours |
| Friday | Update the results table; write 1–2 thesis paragraphs on what changed and why; push; tag if a phase closed |

## I.3 What to write in the thesis, and when

| When | Section | Content |
|---|---|---|
| After Phase 0 | Methods: *Physics corrections* | The SKK exponent, CP correction and ionic-strength fixes, with the revision switch and before/after numbers |
| After Phase 1 | Results: *Fair baseline* | The re-baseline table, contamination explained, constant baselines |
| After Phase 2 | Methods + Results: *Standard transport equations* | Each equation added, its ablation, and the pore re-fit table |
| After Phase 3 | Methods: *Condition-based routing*; Results: per-route performance | |
| After Phase 4 | Methods: *Uncertainty quantification*; Results: coverage, abstention | |
| End | Discussion; Limitations | Compare with the original limitations list (Master §22): which are resolved, which remain |

---

# Part J — Decision points, contingencies and risks

## J.1 Decision tree

```
Phase 1 result
 ├─ V3 ≈ or better than fair legacy ──► continue plan as written
 └─ V3 clearly worse
      └─ Add LSER + WS inputs first (P2.2), re-run Phase 1 comparison before other equations

Each Phase 2 equation
 ├─ improves CV-A, no band worse by >1 pp ──► keep
 ├─ neutral (CI of diff spans 0) ──► keep ONLY if it removes a heuristic (simpler, more physical); log it
 └─ worse ──► revert; record why (often a data problem → Part G task)

Phase 3 routing
 ├─ routed ≤ single graph on every route ──► keep
 └─ one route worse ──► set that route's β → 0 (falls back to the single graph); investigate its data

Phase 4 coverage
 ├─ 75–85 % ──► done
 ├─ < 75 % ──► strata too coarse or calibration too small → merge strata, enlarge the calibration split
 └─ > 85 % with huge width ──► intervals honest but useless → work on accuracy, not the conformal step
```

## J.2 Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Physics fixes make the aggregate MAE worse at first | High | Medium | Expected: the old parameters were tuned around bugs. Always recalibrate after a fix; judge on CV |
| CV with Optuna is too slow | High | Medium | 40 warm-started trials; cache simulator descriptors; parallelise folds (`joblib.Parallel`) |
| Methods sections lack the needed conditions | Medium | High | Record `missing` explicitly; the resolver keeps a prior; routing falls back to R2/R3 without ionic strength |
| Too few rows per route for per-route ML heads | Medium | Medium | Share one head across routes with a route one-hot, or drop the head (physics only) for small routes |
| The frozen external set is too small | Medium | High | Add newly extracted references to it *before* looking at any predictions |
| Temptation to tune on the frozen set | — | Critical | Rule A.3-1. Record the date of the only evaluation in the log |
| PubChem or network unavailable | Low | Low | The cache is committed once; the identity check runs offline afterwards |

---

# Part K — Checklists

## K.1 Before every experiment

- [ ] Hypothesis written in the log
- [ ] Exactly one change since the last run
- [ ] `start_run(name, config)` called (manifest written)
- [ ] Training folds only, for every fitted quantity

## K.2 After every experiment

- [ ] Overall + band + baselines + cluster CI saved
- [ ] Keep/revert decision logged with its reason
- [ ] Tests still pass
- [ ] Committed with a message naming the audit ID (ED-1, N5, …)

## K.3 Definition of done (end of plan)

- [ ] Targets T1–T9 met, or explicitly re-set with written justification
- [ ] Promotion gate P1–P7 passed on CV-A and CV-C, then on the frozen set (once)
- [ ] Server returns intervals, route weights and abstention
- [ ] README, Master report §20–23 and the story deck updated with the new numbers
- [ ] Claims-correction register (gap audit Part L) applied
- [ ] Experiment log complete; every thesis number traceable to a run directory

## K.4 Command cheat-sheet

```powershell
$env:PYTHONPATH='F:\heatdraft local\src;F:\heatdraft local\scripts'
python scripts\test_transport_equations.py                 # equation module
python scripts\evaluate_models.py --cv A --models all      # Phase 1+ harness (to be written, P1.1)
python scripts\train_coupled_gated_hybrid.py               # current V3
python scripts\benchmark_pfas_external.py --model coupled  # after P0.8 + P1.3
python scripts\promotion_gate.py --cand v5 --inc legacy_fair --cv A
git tag phaseN-done; git push --tags
```
