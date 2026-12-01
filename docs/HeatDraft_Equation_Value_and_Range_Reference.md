# HeatDraft: Equation, Value and Range Reference

### Every equation the engines evaluate, in the exact order they evaluate it — the value plugged in today, where that value comes from, its valid range, why that range, and what a more rigorous version would use instead

> **Scope.** This document answers one question, mechanism by mechanism: *for every equation in the code, what number goes in, where did that number come from, what range is it allowed to take, why that range, and what could replace it?* It does not re-derive the science from first principles (see [Membrane_Equations_Comprehensive_Flows.md](Membrane_Equations_Comprehensive_Flows.md) and `docs/references/Membrane_Equations_Comprehensive.txt` for that) and it does not re-walk the code line by line (see [HeatDraft_Study_Guide.md](HeatDraft_Study_Guide.md) Parts 7–11 for that). It sits between them: a sequential ledger you can read top to bottom.
>
> **Two engines exist in this repository.** They are documented in the order the project moved through them:
>
> 1. **Legacy** — `OmniMembraneSimulator` ([src/simulate_removal.py](../src/simulate_removal.py)) + `HybridRejectionPredictor` ([src/hybrid_rejection.py](../src/hybrid_rejection.py)). This is what `/api/predict` in the Flask backend actually serves today.
> 2. **Gated / coupled (V3)** — `GatedTransportSimulator` ([src/gated_hybrid_simulator.py](../src/gated_hybrid_simulator.py)) + `CoupledPhysicsHybrid`. Rebuilt from scratch to fix the "saturation catastrophe" (see [HeatDraft_Study_Guide.md](HeatDraft_Study_Guide.md) §1, §13). Statistically the better architecture, not yet wired into the live API.
>
> Part B below walks the **gated engine** equation-by-equation, because it is the accepted architecture and the one future work builds on. Part C condenses the **legacy engine** the same way, because it is what a user hitting the app actually gets a number from. Part D is fixed constants. Part E is the numeric-solver and operating-envelope bounds shared by the codebase. Part F is the consolidated "what more can we use" roadmap.

---

## Contents

- [Part A — How to read this document](#part-a--how-to-read-this-document)
- [Part B — Gated engine (`GatedTransportSimulator`), equation by equation](#part-b--gated-engine-gatedtransportsimulator-equation-by-equation)
- [Part C — Legacy engine (`OmniMembraneSimulator`), parameter by parameter](#part-c--legacy-engine-omnimembranesimulator-parameter-by-parameter)
- [Part D — Fixed physical constants](#part-d--fixed-physical-constants)
- [Part E — Operating-envelope and empirical-correlation bounds](#part-e--operating-envelope-and-empirical-correlation-bounds)
- [Part F — What more can we use (consolidated roadmap)](#part-f--what-more-can-we-use-consolidated-roadmap)
- [Part G — Companion documents](#part-g--companion-documents)

---

## Part A — How to read this document

Every equation is tagged with where its numbers come from:

| Tag | Meaning |
|---|---|
| **[FIX]** | Universal physical constant (CODATA), never fitted |
| **[LIT]** | Literature or engineering default — a textbook/handbook value, not fitted to HeatDraft's own data |
| **[FIT]** | A learnable parameter, optimised against the Nature-paper training rows (differential evolution + L-BFGS for the legacy engine; Optuna TPE for the gated engine's V2 physics calibration) |
| **[DATA]** | Read directly from a dataset column, per row (e.g. pressure, pH, zeta potential) |
| **[RDKit]** | Computed per SMILES by RDKit at run time (MW, LogP, TPSA, HBD/HBA, ring counts, …) |
| **[ML]** | Produced at inference time by a trained gradient-boosted/Extra-Trees model, not a fixed number |

"Value now" gives the shipped default and, where the repo records one, the fitted value. "Range" gives the enforced bounds (the constructor/`simulate()` call raises `ValueError` outside them — see [Empirical_Conditions.md](Empirical_Conditions.md)). "Why this range" is the physical or numerical reasoning; where the repository itself gives no documented derivation, that is stated plainly rather than invented. "What more" cross-references the **N-numbered** replacement equations catalogued in [HeatDraft_Gap_Audit_and_Improvement_Roadmap.md](HeatDraft_Gap_Audit_and_Improvement_Roadmap.md) Part F, which lists exactly what data each replacement needs and whether that data already exists in the workbook.

---

## Part B — Gated engine (`GatedTransportSimulator`), equation by equation

Source: [src/gated_hybrid_simulator.py](../src/gated_hybrid_simulator.py). This engine evaluates every mechanism independently (steric, Donnan, dielectric, dehydration, solution-diffusion, hydrophobic bypass, defect leakage), then **adds** the resulting passages rather than multiplying rejections — the specific fix for the saturation catastrophe found in the legacy engine (one near-zero factor no longer forces ~100% rejection). Stages are listed in the order `simulate()` computes them.

### B.0 — Molecular descriptors (lines 171–195)

| | Equation | Value now | Source | Range | Why this range | What more |
|---|---|---|---|---|---|---|
| B.0.1 | RDKit descriptors: MW, LogP (Crippen), TPSA, HBD, HBA, ring count, aromatic-ring count, rotatable-bond count | computed per SMILES | **[RDKit]** | n/a — deterministic from structure | — | — |
| B.0.2 | Volume-equivalent radius: $V_m = MW/1.20$ cm³/mol (floor 5.0), $r_s = (3V_m/(4\pi N_A))^{1/3}\times10^7$ nm | solute density **1.20 g/cm³** | **[LIT]** — typical organic-solute density; hardcoded, not per-solute | not bounded separately (feeds into `stokes_radius_nm` (0.01–50 nm) in the legacy `OPERATING_BOUNDS`, reused here informally) | 1.20 g/cm³ sits between water (1.00) and typical crystalline organics (1.3–1.5); it is a single assumed density for every solute, which is the acknowledged simplification | Use McGowan characteristic volume $V$ (Abraham LSER input, **100% present** in the workbook) instead of an assumed density — N23/N24 |

### B.1 — Effective charge and speciation (lines 208–216, 256–269)

| | Equation | Value now | Source | Range | Why this range | What more |
|---|---|---|---|---|---|---|
| B.1.1 | If the dataset charge is already effective: use it as-is. Otherwise speciate by a single pKa: $z_{eff}=z_{nom}/(1+10^{\,\mathrm{sign}(z)\cdot(pKa-pH)})$ | per row | **[DATA]** (`solute_charge`, `pka`, `pH`) | pKa bound (−20, 30); pH bound (0, 14) in `OPERATING_BOUNDS` | pKa range is generous enough to cover superacids/superbases without being unbounded; pH spans the full aqueous scale | Multiprotic speciation using **both** `pKa1` (85.5% filled) and the mostly-unused `pKa2` (30.1% filled) — N18/N19; zwitterion handling via $z_{rms}$ not $\bar z$ |
| B.1.2 | Charge-state confidence: $0.95-0.20\,e^{-\lvert pH-pKa\rvert/1.5}$ if effective-input, else fixed **0.70** | **[LIT]** heuristic | — | 0–1 by construction (confidence, not a physical quantity) | Confidence should fall the closer pH sits to pKa (speciation is most uncertain there); the 1.5 pH-unit decay length and the 0.70/0.95 anchors are engineering choices, not measured | Replace with a real speciation-uncertainty propagation once multiprotic activity-corrected pKa (N20/N21) is available |

### B.2 — Contact angle, hydrophobicity, LogD (lines 271–292)

| | Equation | Value now | Source | Range | Why this range | What more |
|---|---|---|---|---|---|---|
| B.2.1 | Contact angle: use dataset value, clipped to (0°, 120°); else default **55°**, confidence 0.25 | **[DATA]** or **[LIT]** fallback | (0°, 120°) clip | 120° upper clip excludes superhydrophobic surfaces (Cassie–Baxter regime), which are not modelled here; 55° is a neutral mid-range polymer-membrane default | Membrane-specific contact angle from a **membrane registry** instead of one global fallback |
| B.2.2 | Membrane hydrophobicity: $\sigma\!((\theta-55)/10)$ | **[LIT]** heuristic sigmoid, centred on the same 55° default | 0–1 by construction | Centring the sigmoid on the fallback angle means "unknown membrane" maps to hydrophobicity ≈ 0.5 (maximally uninformative) | — |
| B.2.3 | LogD: measured value **[DATA]**, else interpolated between logD at pH 5.5 and pH 7.4 (conf. 0.85), else LogP **[RDKit]** (conf. 0.45) | fallback chain | — | The interpolation fraction is clipped to (5.5, 7.4) pH units — outside measured anchors it does not extrapolate | Use Abraham LSER descriptors (E, S, A, B, V — **100% present**, currently unused by this engine) for a partition coefficient instead of LogD/LogP proxies — N23 |

### B.3 — Pore geometry lineage: raw → scaled → compacted → swollen (lines 294–310)

| | Equation | Value now | Source | Range | Why this range | What more |
|---|---|---|---|---|---|---|
| B.3.1 | Scale: $r_{p,scaled} = r_{p,raw}\cdot$ `pore_scale` | default **1.20**, bounds (0.75, 2.50) | **[FIT]** (Optuna, V2 calibration) | see above | The workbook's nominal pore radius (from an MWCO power law) is systematically biased vs. the size basis used for solutes (see Gap Audit §B.6/N33); the multiplier is bounded to a ±(25–150)% correction rather than left free, so calibration cannot silently invent an arbitrary pore | N33 — re-fit $r_p$ per membrane directly from neutral-solute rejection on a size-consistent basis, replacing this single global multiplier |
| B.3.2 | Pressure compaction (Hookean): `compaction = clip(pressure_bar·1e5 / 20e6, 0, 0.20)` | assumed modulus **20 MPa** | **[LIT]** | compaction capped at **20%** | A single linear-elastic modulus stands in for actual polymer compaction behaviour; the 20% cap keeps the pore from ever compacting to zero under the engine's own pressure range (up to ~200 bar) | Membrane-specific compaction modulus from a registry, or drop the effect where compaction data exists per membrane |
| B.3.3 | Swelling gate: plastic_app $=\sigma\!((logD-1.2)/0.35)\cdot e^{-\lvert z\rvert}$; swelling magnitude $=w\cdot$ polymer_affinity $\cdot\min\!(0.35\max(logD-1,0)\,e^{-MW/180},\,0.45)$ | **[LIT]** heuristic (thresholds 1.2, 0.35, 0.35, 180, cap 0.45) | — | Swelling is capped at **45%** pore enlargement — large enough to matter for genuinely plasticising solutes, small enough that it cannot alone explain a rejection collapse | Flory–Huggins $\chi$ from actual solubility parameters (already present in the legacy engine's `swell_a/swell_b`, itself a simplification of the full Flory–Rehner equation in the handbook) |

### B.4 — Steric exclusion with a smooth entry (lines 312–330)

| | Equation | Value now | Source | Range | Why this range | What more |
|---|---|---|---|---|---|---|
| B.4.1 | Cross-section: measured `min_projection_nm/2` (conf. 0.90) else `radius_nm / min(1+0.06·rotatable_bonds, 1.35)` (conf. 0.58) | **[DATA]** or **[RDKit]**-derived fallback | flexibility divisor capped at 1.35 | Caps how much conformational flexibility can shrink the effective cross-section (35% at most) — an engineering ceiling, not a measured torsional-freedom model | `Min/Max projection (Å)` is **100% filled** in the workbook — B.4.1's fallback branch should rarely fire; auditing why it fires anyway is itself a data-hygiene task |
| B.4.2 | Smooth entry: $\sigma\!((1-\lambda)/s)^{n}$, $\lambda=$ cross-section/effective pore | $s=$ `steric_softness` = **0.16**, bounds (0.04, 0.60); $n=$ `steric_exponent` = **2.0**, bounds (1.0, 4.0) | **[FIT]** | softness: narrow enough to keep a real transition, wide enough to avoid the legacy engine's hard cliff at λ=1 that caused saturation; exponent bracketed around the classical Ferry/SHP value of exactly 2 | This is a smoothed stand-in for the **Ferry** steric-partition law $\Phi_s=(1-\lambda)^2$ plus **Dechadilok–Deen (2006)** hindrance $K_d,K_c$ (full polynomial in λ, valid to λ→1 without an ad hoc sigmoid) — N5/N6. A first implementation already exists in [docs/next_phase_code/transport_equations.py](next_phase_code/transport_equations.py) |
| B.4.3 | Gate: applicability $0.70+0.30\cdot$regime_confidence; domain $=e^{-\max(\lambda-2.5,0)}$ | **[LIT]** heuristic | — | Domain confidence only starts decaying once λ exceeds 2.5 (solute more than double the pore radius) — steric exclusion is trusted fully well past the nominal λ=1 cutoff, then fades rather than hard-stopping | — |

### B.5 — Donnan (charge) exclusion (lines 332–350)

| | Equation | Value now | Source | Range | Why this range | What more |
|---|---|---|---|---|---|---|
| B.5.1 | Debye length: $\kappa^{-1}[\mathrm{nm}] = 9.62/\sqrt{I_{mM}}$ | ionic strength: dataset value or **10 mM prior** (conf. 0.30) | **[DATA]** / **[LIT]** prior | — | 9.62 is the correct closed-form Debye length in water at 25°C for a 1:1 electrolyte with $I$ in mM (equivalent to $\kappa^{-1}=0.304/\sqrt{I_{[\mathrm M]}}$ nm) — this term is *not* a heuristic, it is standard electrolyte theory; only the **10 mM fallback** when ionic strength is unmeasured is a heuristic | Background ionic strength is **absent from the workbook** entirely; every row without it uses the same 10 mM prior regardless of chemistry — N17 needs a background-composition column |
| B.5.2 | Charge-density proxy: $\rho = $`donnan_scale`$\cdot0.37\cdot\lvert\zeta\rvert/(2I)$ | `donnan_scale` default **0.75**, bounds (0.05, 2.0); fixed factor **0.37** | **[FIT]** (scale) / **[LIT]** (0.37 factor) | scale floor 0.05 keeps some Donnan response whenever a solute is charged; ceiling 2.0 allows compensating for zeta potential under-representing true fixed-charge density | ζ→charge-density is a free-parameter heuristic with no pH dependence. The workbook's own `MB volume charge density, δm (mol·m⁻³)` column is **100% filled and currently unused** — N9 replaces this whole line with the measured value directly |
| B.5.3 | Donnan partition: $\Phi_D=(\sqrt{\rho^2+1}-\rho)^{\lvert z\rvert}$ for co-ions, 1 otherwise | — | **[LIT]** (standard ideal-Donnan closed form) | — | This is the textbook trace-ion Donnan-equilibrium result, so no separate bound is enforced beyond ρ≥0 and 0≤z | Counter-ion **enrichment** ($\Phi_D^{-1}$) is never modelled — cationic solutes on negatively-charged membranes get no counter-ion boost — N12. pH-dependent fixed charge via an amphoteric-site model — N11 |

### B.6 — Dielectric (Born) and dehydration exclusion (lines 352–369)

| | Equation | Value now | Source | Range | Why this range | What more |
|---|---|---|---|---|---|---|
| B.6.1 | Dielectric passage: $\exp\!(-s\cdot(z^2+0.35\cdot TPSA/MW)/r_s)$ | `dielectric_scale` default **0.55**, bounds (0, 2.0) | **[FIT]** | 0 fully disables the mechanism (informative floor); 2.0 caps how punishing the exponential penalty can get before it dominates every other passage term | This replaces the physically derived **Born solvation-energy** term $\Delta W_B=(z^2e^2)/(8\pi\varepsilon_0 r_s)\cdot(1/\varepsilon_p-1/\varepsilon_b)$ used in the legacy engine (with a fitted confined-pore permittivity, see C.5 below) — N15 restores that closed form here, with Bowen's permittivity-vs-confinement profile |
| B.6.2 | Dehydration passage: $\exp\!(-d\cdot H\cdot\max(\lambda-0.55,0))$, $H=\text{HBD}+\text{HBA}+2\lvert z\rvert$ | `dehydration_scale` default **0.55**, bounds (0, 2.0) | **[FIT]** | Same reasoning as B.6.1 — floor disables, ceiling bounds the exponential's aggressiveness | No literature closed form is substituted for this one in the Gap Audit; it remains the most ad hoc of the four exclusion mechanisms |

### B.7 — Pore-path passage (driving force, CP, wetting) (lines 371–387)

| | Equation | Value now | Source | Range | Why this range | What more |
|---|---|---|---|---|---|---|
| B.7.1 | Pressure "drive" stand-in: `pressure_drive = P/(P+3)` | fixed shape, **3 bar** knee | **[LIT]** heuristic | not a fitted parameter | Used as a dilution divisor for three separate passage channels (pore, SD, hydrophobic) instead of a real water-flux equation; the 3 bar knee is an engineering choice with no membrane-permeability basis | **N1** — replace with $J_w=A(\Delta P-\sigma\Delta\pi)$ using a per-membrane pure-water permeability $A$ (NF270 ≈ 11–15, NF90 ≈ 6–8, ESPA ≈ 5, BW30 ≈ 3 LMH/bar from datasheet priors) |
| B.7.2 | CP penalty: $1-$`cp_scale`$\cdot\sigma(C_{feed}-1)$ | `cp_scale` default **0.25**, bounds (0, 1.0) | **[FIT]** | Capped at 1.0 so this term cannot ever reverse sign (turn CP into a passage *bonus*); driven by feed **concentration**, not flux | **N3** — real film-theory CP, $c_m/c_b=\exp(J_w/k)$ with $k$ from a Sherwood correlation, once $J_w$ (N1) and a crossflow/cell-type column (N4) exist |
| B.7.3 | Wetting factor: $1-$`contact_wetting_scale`$\cdot$hydrophobicity$\cdot$confidence | `contact_wetting_scale` default **0.25**, bounds (0, 0.60) | **[FIT]** | Bounded below 1 so pore wetting can never be fully blocked by this term alone — physically, pressure-driven flow still wets even a moderately hydrophobic pore | — |
| B.7.4 | Pore-path gate domain = `steric_domain` (B.4.3) | — | — | — | — |

### B.8 — Parallel channels: solution–diffusion and hydrophobic bypass (lines 388–421)

| | Equation | Value now | Source | Range | Why this range | What more |
|---|---|---|---|---|---|---|
| B.8.1 | Solution–diffusion passage: `sd_scale`$\cdot\exp($`sd_logd_slope`$\cdot\mathrm{clip}(logD,-3,5))\cdot\exp(-(r_s/$`sd_size_nm`$)^2)\,/\,$pressure_drive | scale **0.020** (1e-4, 0.30); slope **0.55** (0, 1.5); size **0.43 nm** (0.20, 1.20) | **[FIT]** | slope bounded ≥0 (hydrophobicity should not *reduce* dense-layer partition); size range spans small-ion to mid-size organic solute; scale range spans near-zero to a fairly permissive ceiling | **N22–N25** — replace the whole heuristic with $R_{int}=J_w/(J_w+B)$, $B=D_mK_m/\delta_m$, $K_m$ from an **Abraham LSER** fit ($\log K_m=c+eE+sS+aA+bB+vV$ — all five descriptors are 100% present) and $D_m$ from free-volume theory or Hayduk–Laudie |
| B.8.2 | Hydrophobic bypass passage: same functional form, plus an aromatic-ring penalty $\exp(-$`hydro_aromatic_penalty`$\cdot n_{arom})$ and a contact-partition multiplier | scale **0.010** (1e-5, 0.30); slope **0.80** (0, 2.0); size **0.50 nm** (0.20, 1.20); aromatic penalty **0.35** (0, 2.0) | **[FIT]** | Steeper allowed LogD sensitivity than the SD channel (2.0 vs 1.5 ceiling) because this channel specifically targets strongly hydrophobic ("greasy") small solutes; the aromatic penalty encodes that rigid planar rings resist dissolving into/diffusing through a flexible polymer more than an equivalent flexible chain | Same N22–N25 family; also feeds into the PFAS-specific chain-length/head-group physics (N29/N30) once a dedicated PFAS route exists |
| B.8.3 | Defect/leak passage: constant `defect_ro`=**0.005** (0, 0.08) or `defect_nf`=**0.025** (0, 0.20) | **[FIT]** | NF ceiling (0.20) set higher than RO's (0.08): looser NF membranes are more prone to macroscopic pinhole/defect leakage in practice than dense RO films | A **per-membrane** defect prior from a registry, rather than one constant per regime — flagged directly under Route **R7 (structure-limited)** in the Gap Audit's routing proposal |

### B.9 — High-rejection consensus and mechanism-clash gates (lines 423–472)

| | Equation | Value now | Source | Range | Why this range | What more |
|---|---|---|---|---|---|---|
| B.9.1 | Exclusion score: weighted sum of the four exclusion mechanisms' applied strength, weights **[0.38, 0.27, 0.14, 0.21]** for steric/Donnan/dielectric/dehydration | **[LIT]** fixed importance weights | weights sum to 1 | Steric gets the largest weight (0.38) because size exclusion is the most physically direct and best-evidenced mechanism; dielectric gets the smallest (0.14) because it is the least-grounded heuristic (B.6.1) | Learn these weights (or replace the whole consensus gate with the physically centred soft-router logits proposed in Gap Audit Part G.5) rather than fixing them by hand |
| B.9.2 | Consensus attenuation: $\exp(-$`high_rejection_scale`$\cdot w\cdot$score$)$ | scale **0.75**, bounds (0, 2.5); threshold **0.48**, bounds (0.20, 0.80) | **[FIT]** | Threshold is bounded strictly inside (0,1) — the score is a convex combination of terms in [0,1], so a threshold at either extreme would make the gate permanently on or off; scale ceiling 2.5 caps how close pore passage can be driven to zero, a **softer** version of exactly the saturation problem this gate exists to manage without reintroducing it | Gap Audit Part H proposes replacing this whole hand-tuned consensus mechanism with fitted, physically-centred soft-routing logits (Part G.5) |
| B.9.3 | Clash score: $\sigma\!((\text{score}-0.35)/0.08)\cdot\sigma\!((\text{alt.\ passage}-0.025)/0.015)$; `clash_penalty` discounts the consensus gate by up to **0.65**, bounds (0, 1.0) | **[FIT]** (penalty) / **[LIT]** (thresholds 0.35, 0.08, 0.025, 0.015) | — | Flags rows where strong steric/Donnan/dielectric exclusion coexists with a non-trivial alternative-path passage — a physically self-contradictory state; penalty capped at 1.0 so a clash can fully cancel but never invert the consensus attenuation | Fit the clash gate rather than hand-set its thresholds — Gap Audit P4.4 |

### B.10 — Summation: parallel passages add (line 518)

| | Equation | Value now | Source | Range | Why this range | What more |
|---|---|---|---|---|---|---|
| B.10.1 | `total_passage = clip01(pore_applied + sd_applied + hydro_applied + defect_applied)` | — | — | clipped to [0, 1] only **after** summation | This is the single architectural change that fixes the legacy engine's saturation catastrophe: no individual mechanism's near-zero passage can force total rejection to ~100%, because passages from independent physical routes are additive fluxes, not multiplicative probabilities | Extend to a full weighted mixture-of-experts over **regime routes** (R0–R7 in Gap Audit Part G) rather than always summing the same four channels for every row |

### B.11 — Time-dependent sorption (lines 520–536)

| | Equation | Value now | Source | Range | Why this range | What more |
|---|---|---|---|---|---|---|
| B.11.1 | Saturation: $1-e^{-t/\tau}$, early-adsorption discount $=w\cdot(1-\text{sat})\cdot$**0.35** | $\tau=$`breakthrough_minutes` default **90 min**, bounds (5, 1000) | **[FIT]** | Lower bound (5 min) reflects the fastest plausible stirred-cell equilibration; upper bound (1000 min ≈ 16.7 h) spans slow, high-affinity sorption reported in batch/dead-end literature studies; the **0.35** maximum-discount factor and the exponential form itself are fixed heuristics, not fitted | **N26–N28** — a real membrane mass-balance with Langmuir uptake ($q=q_{max}K_Lc/(1+K_Lc)$, $K_L$ from a LogD-based correlation) and an explicit breakthrough-time estimate $t_{bt}\approx q_{max}m_{mem}/(J_wA_mc_f)$, using the workbook's **100%-filled** `Measurement time (min)` column |

### B.12 — Membrane-registry logit offset (lines 538–573)

| | Equation | Value now | Source | Range | Why this range | What more |
|---|---|---|---|---|---|---|
| B.12.1 | $\text{logit}(p) \leftarrow \text{logit}(p) + w\cdot\text{offset}$, offset clipped to **(−2.5, 2.5)** | learned **per membrane, on training rows only** | **[FIT]**, membrane-specific | ±2.5 logit units ≈ a passage-odds multiplier of roughly $e^{2.5}\approx12\times$ in either direction — wide enough to absorb a real membrane-specific bias, bounded so one exact-membrane offset cannot single-handedly override the physics | Shrinkage already applied ($n/(n+18)$, min 4 training rows) mitigates overfitting per membrane; extending this to a full **membrane passport** (permeability, IEP, MWCO, roughness) as proposed in the Next-Phase plan (`models/membrane_registry.json`) would let unseen membranes inherit a class-level prior instead of zero correction |

### B.13 — Output and status

`physics = 100·(1 − total_passage)`. Status flags: `invalid_input` (SMILES/MW identity guard fired), `structure_limited` (≥2 saturation flags — steric partition below 1e-4 or prediction above 99.5%), `mechanism_conflict` (clash gate weight ≥ 0.25), else `ok`. These thresholds (1e-4, 99.5%, 0.25) are fixed diagnostic cutoffs, not fitted.

### B.14 — ML coupling on top (V3, `CoupledPhysicsHybrid`)

| | Equation | Value now | Source | Range | Why this range | What more |
|---|---|---|---|---|---|---|
| B.14.1 | Multiplicative log-scale parameter modifiers: $\theta_j \leftarrow \theta_j\cdot e^{\Delta_j}$ for **13 named parameters** (pore_scale, pore_diffusion_scale, donnan_scale, dielectric_scale, dehydration_scale, sd_scale, hydro_scale, defect_nf, defect_ro, cp_scale, contact_wetting_scale, contact_partition_scale, high_rejection_scale) | $\Delta_j$ predicted by an Extra-Trees model from the 38-feature vector | **[ML]** at inference; trained on **[FIT]**-derived targets | Each `overrides[name]` is re-clipped to that parameter's own `PARAMETER_BOUNDS` (Part B tables above) before the physics reruns | Log-scale guarantees a multiplicative, sign-preserving change of any magnitude — a Δ of +0.3 always means ×1.35 regardless of the parameter's own scale — and re-clipping guarantees the ML can never push a physical dial outside the range this whole document argues for | Training targets come from a **single linearised (Tikhonov/ridge) step** per row (Study Guide §11.4); where the steric sigmoid is already saturated the local sensitivity is ≈0 so the model cannot learn a fix — Gap Audit H.4 proposes iterated Levenberg–Marquardt or a differentiable (JAX/PyTorch) simulator instead |

---

## Part C — Legacy engine (`OmniMembraneSimulator`), parameter by parameter

Source: [src/simulate_removal.py](../src/simulate_removal.py), full equation sheet in [Engine_Equations_Calibrated.md](Engine_Equations_Calibrated.md) (PARTs 0–15, same execution order the code evaluates them in). This is the engine actually reachable through `/api/predict`. This section adds the **source / why / what-more** columns that the existing equation sheet does not carry; it does not repeat the equations themselves.

### C.1 — The 24 (of 28) originally-documented learnable parameters

Fitted values are from `models/calibrated_params.json` (molecule-disjoint fit, validation MAE 16.7%), reproduced from [Engine_Equations_Calibrated.md](Engine_Equations_Calibrated.md) Part 0.

| Parameter | What it multiplies | Default → Fitted | Bounds | Source | Why this range |
|---|---|---|---|---|---|
| `pore_scale` | effective steric pore radius | 1.00 → 0.838 | (0.70, 2.60) | **[FIT]** | Same reasoning as B.3.1 — nominal MWCO-derived pore radius carries real uncertainty; bounded to a sub-unity-to-2.6× correction rather than left free |
| `steric_exp` | $(1-\lambda)^{exp}$ in the orientation-averaged partition | 2.00 → 1.402 | (1.00, 3.00) | **[FIT]** | Centred on the classical SHP/Ferry exponent of exactly 2; range brackets published hindrance-model variants |
| `align_gain` | shear-alignment strength (Jeffery-orbit) | 1.60 → 0.373 | (0.00, 4.00) | **[FIT]** | 0 = fully random orientation (no shear alignment); no theoretical ceiling, so bounded generously above the expected operating range |
| `hydration_k` | hydration-shell growth per (HBD+HBA) | 0.06 → 0.0005 | (0.00, 0.20) | **[FIT]** | 0 disables the hydration shell; 0.20 caps the per-H-bond-site radius increment to a physically modest fraction of the bare Stokes radius |
| `eps_pore` | confined-pore dielectric constant | 42.0 → 30.6 | (10.0, 80.0) | **[FIT]** | **80 = bulk water's dielectric constant** (the physical ceiling — a pore cannot be *more* polar than bulk water); **10** reflects reported dielectric saturation of water under nanometre confinement / near charged interfaces, where permittivity is known to drop well below bulk |
| `dipole_amp` | neutral-polar effective-valence amplitude | 0.90 → 0.693 | (0.00, 2.00) | **[FIT]** | Bounds the tanh-mapped "effective valence" a formally neutral but polar solute can be assigned to roughly two formal-charge units |
| `dipole_slope` | tanh slope on polar-surface density | 1.50 → 0.915 | (0.30, 4.00) | **[FIT]** | Shape parameter for the same saturating curve; floor avoids a near-flat (uninformative) response, ceiling avoids an near-step response |
| `donnan_scale` | multiplier on Donnan charge ratio ρ | 1.00 → 2.801 | (0.10, 3.00) | **[FIT]** | Floor keeps some Donnan response present whenever a solute is charged; ceiling (3×) allows compensating for zeta potential under-representing true fixed-charge density — the fitted value (2.80) sits near this ceiling, itself evidence that the ζ→charge heuristic under-estimates real membrane charge (see N9/N10 below) |
| `tortuosity` | pore diffusion path length factor | 2.50 → 1.473 | (1.00, 6.00) | **[FIT]** | 1 = a perfectly straight pore (the physical floor); up to 6 for a highly tortuous effective path, consistent with reported RO/NF/UF tortuosity factors |
| `dm_factor` | solution-diffusion base permeability | 0.02 → 0.185 | (0.001, 0.20) | **[FIT]** | Wide multiplicative range (200×) because this single factor must absorb the many orders-of-magnitude variation in how freely different solutes diffuse through the dense polymer layer |
| `km_base` | SD partition prefactor | 0.002 → 0.0211 | (1e-4, 0.02) | **[FIT]** | Kept small and strictly positive — a partition coefficient prefactor cannot be negative or dominate the transport equation |
| `km_logp` | LogP slope in SD partition | 0.50 → 1.516 | (0.00, 1.50) | **[FIT]** | Non-negative floor: greater hydrophobicity should not *reduce* partition into the (hydrophobic) polymer matrix |
| `hbond_k` | H-bond friction in the SD pathway | 0.20 → 0.0849 | (0.00, 0.60) | **[FIT]** | 0 disables H-bond drag on diffusion through the dense layer; ceiling keeps the exponential penalty from dominating |
| `reject_gain` | global logit gain / soft leakage calibration | 1.00 → 0.440 | (0.30, 1.50) | **[FIT]** | Centred on 1.0 (no correction); bounded to a factor of ~3 either side so this single global knob cannot rewrite the whole rejection curve — its fitted value (0.44) lifts passage substantially, which is exactly the systematic over-rejection correction documented in [Empirical_Conditions.md](Empirical_Conditions.md) |
| `aspect_gain` | shape anisotropy → ellipsoid aspect ratio | 4.00 (fit not separately recorded in this doc's source table) | (1.00, 8.00) | **[FIT]** | 1 = perfect sphere (floor); 8 = a strongly elongated ellipsoid, bracketing typical small-molecule asphericity |
| `creep_k` | Langmuir loading → surface-creep probability | 0.20 | (0.02, 1.00) | **[FIT]** | Strictly positive (creep cannot reverse with loading); ceiling keeps the creep-driven alignment softening bounded to at most fully removing the shear-alignment term |
| `entangle_gap` | polymer-matrix SD size cutoff (nm) | 0.28 | (0.20, 0.50) | **[FIT]** | Brackets typical free-volume element sizes in dense polymer films |
| `entangle_exp` | steepness of the SD size cutoff | 8.00 | (2.00, 12.0) | **[FIT]** | Controls how sharply the entanglement cutoff transitions; bounded to avoid both an uninformatively gentle slope and a numerically unstable step |
| `swell_a`, `swell_b` | Flory–Huggins χ baseline / LogP curvature | 0.50 / 0.10 | (0.20, 0.80) / (0.00, 0.40) | **[FIT]** | A simplified 2-parameter stand-in for the full Flory–Huggins χ (handbook: $\chi\approx V_s(\delta_p-\delta_s)^2/RT$); bounds keep swelling within the code's own clamp of (0.5, 1.0) on the resulting resistance multiplier |
| `zeta_charge_scale` | \|ζ (mV)\| → fixed charge density (mol/m³) | 0.37 | (0.05, 2.00) | **[FIT]** | Same role as the gated engine's `donnan_scale`×0.37 constant (B.5.2) — here the 0.37 itself is fitted rather than fixed |
| `hydro_gain`, `hydro_logp`, `hydro_size` | hydrophobic-bypass strength / LogP sensitivity / size scale | 0.00 (off by default) / 1.00 / 0.50 nm | (0.00, 5.00) / (0.30, 3.00) / (0.30, 0.80) | **[FIT]** | `hydro_gain` floor of exactly 0 lets calibration switch the whole bypass channel off if the data does not support it — it is a genuinely optional mechanism, not a forced one |

### C.2 — Fixed structural equations (not learnable)

The Renkin diffusive-hindrance polynomial ($K_d = 1-2.104\lambda+2.09\lambda^3-0.95\lambda^5$) and the Bungay–Brenner/SHP convective-hindrance form ($K_c$) are **[LIT]** — implemented with their published numerical coefficients, not fitted. The Spiegler–Kedem–Katchalsky rejection equations ($F$, $R_{real}$, $R_{obs}$) are likewise **[LIT]** closed forms, not calibrated. These are the parts of the legacy engine with the strongest literature grounding; see [Engine_Equations_Calibrated.md](Engine_Equations_Calibrated.md) Parts 5 and 12 for the exact forms.

### C.3 — What more for the legacy engine specifically

The legacy engine multiplies partition factors (steric × dielectric × Donnan) into a single reflection coefficient before the SKK equations. Because it is multiplicative, **any one factor collapsing toward zero forces `R_real → 1`** regardless of what the other mechanisms say — this is the documented "saturation catastrophe" the gated engine (Part B) was built to fix. The single highest-value change here is not a new equation but the **architectural** one already adopted in the gated engine (additive parallel passages, Part B.10). Equation-level upgrades N1–N34 (Gap Audit Part F) apply to both engines' underlying mechanisms; see Part F below for the consolidated list.

---

## Part D — Fixed physical constants

These never change between calibration runs; they are universal, not fitted. Source: `gated_hybrid_simulator.py` header and `simulate_removal.py` (RDKit/NumPy constants and the module-level constants).

| Constant | Symbol | Value | Units | Why fixed |
|---|---|---|---|---|
| Gas constant | $R$ | 8.314462618 | J·mol⁻¹·K⁻¹ | CODATA exact-defined value |
| Faraday constant | $F$ | 96485.33212 | C·mol⁻¹ | CODATA exact-defined value |
| Boltzmann constant | $k_B$ | 1.380649×10⁻²³ | J·K⁻¹ | CODATA exact-defined value |
| Avogadro constant | $N_A$ | 6.02214076×10²³ | mol⁻¹ | CODATA exact-defined value |
| Elementary charge | $e$ | 1.602176634×10⁻¹⁹ | C | CODATA exact-defined value |
| Vacuum permittivity | $\varepsilon_0$ | 8.8541878128×10⁻¹² | F·m⁻¹ | CODATA measured constant |

None of these are "ranges" to justify — they are not fitted and never should be. Their only appearance in this document's logic is as the **ceiling** for related fitted quantities (e.g. `eps_pore` ≤ bulk water's 80, itself derived from $\varepsilon_0$-referenced measurements).

---

## Part E — Operating-envelope and empirical-correlation bounds

Two distinct kinds of "range" exist below `PARAMETER_BOUNDS`/fitted-coefficient bounds: **operating conditions** (what pressure, pH, temperature… a row is allowed to report) and **empirical correlation coefficients** (numerical assumptions like the Sherwood-correlation constants, kept separate so they can be audited independently of the fitted transport parameters — see [Empirical_Conditions.md](Empirical_Conditions.md)).

### E.1 — Operating conditions (`OPERATING_BOUNDS`, legacy engine constructor)

| Quantity | Range | Why this range |
|---|---|---|
| Temperature | 273.15–373.15 K | The liquid range of water at 1 atm (0–100 °C) — the engine has no provision for ice or steam |
| pH | 0–14 | The full aqueous pH scale |
| Feed pressure | 0.1–200 bar | Spans low-pressure lab dead-end cells up to well past high-pressure seawater RO (typically 55–80 bar), with margin for concentrate-stage or research conditions |
| Pore radius | 0.05–10 nm | Spans dense RO (~0.3–0.4 nm) through loose NF/tight UF (~10 nm) — the same validator intentionally serves adjacent process classes even though calibration targets RO/NF |
| Membrane zeta potential | −500 to 500 mV | Generously brackets the realistic ±100 mV range reported for polymeric membranes, with margin for measurement outliers |
| Solute charge | −10 to 10 | Covers any realistic small-molecule or oligomeric formal charge |
| pKa | −20 to 30 | Covers superacid/superbase extremes without being literally unbounded |
| Stokes radius | 0.01–50 nm | Small ion to large macromolecule/colloid |
| Diffusion coefficient | 1e-14–1e-7 m²/s | Brackets aqueous small-molecule diffusivities (~1e-9 m²/s) with wide margin either side for very large or very small species |
| Contact angle | 0°–180° | The full physical range of a sessile-drop contact angle |
| Membrane thickness | 1 nm – 1 mm | Spans a dense active layer through a thick support/backing structure |

### E.2 — Empirical correlation coefficients (`EMPIRICAL_DEFAULTS` / `EMPIRICAL_BOUNDS`, legacy engine)

| Group | Representative value → bounds | Why this range |
|---|---|---|
| Water density | 997 kg/m³ → (950, 1200) | Pure water up to concentrated brine/RO concentrate (seawater ≈1025 kg/m³, reject streams can approach 1100–1150 kg/m³) |
| Bulk dielectric | 80.0 → (2.0, 100.0) | Theoretical span from a nonpolar solvent (~2) to bulk water (80) with margin; this is also the physical **ceiling** referenced by `eps_pore` in Part C.1 |
| Reference viscosity | 0.00089 Pa·s → (1e-4, 2e-2) | Brackets water's viscosity across 0–100 °C (≈1.8e-3 to ≈2.8e-4 Pa·s) with generous headroom for viscous/fouled feeds |
| Reynolds transition | 2100 → (1800, 4000) | Brackets the classical laminar–turbulent transition in pipe/channel flow (nominally Re≈2100), down to 1800 for disturbed/spacer-filled channels and up to 4000 for a clean fully-turbulent onset |
| Sherwood laminar coefficient | 1.85 → (0.5, 5.0) | Centred on the **Lévêque** correlation's published coefficient (1.85) |
| Sherwood turbulent coefficient | 0.023 → (0.005, 0.1) | Centred on the **Dittus–Boelter** correlation's published coefficient (0.023) |
| Friction (laminar) coefficient | 96 → (48, 100) | Brackets Hagen–Poiseuille's circular-pipe value (64) up to the parallel-plate-channel value (96, the geometry this engine actually assumes), with margin either side for duct-shape correction |
| Numerical solver controls (module steps, Picard iterations/relaxation/tolerance) | e.g. `module_steps` 10 → (3, 100); `picard_tolerance` 1e-9 → (1e-12, 1e-6) | **Not physical quantities.** These bound numerical stability and tractable runtime, not chemistry — the "why" here is convergence and cost, not a measured range |

---

## Part F — What more can we use (consolidated roadmap)

This project's own audit ([HeatDraft_Gap_Audit_and_Improvement_Roadmap.md](HeatDraft_Gap_Audit_and_Improvement_Roadmap.md) Part F) already catalogues **34 specific replacement/addition equations (N1–N34)**, each with the exact code line it replaces, the inputs it needs, and whether the workbook already has that input. The table below groups them by what they need, cross-referenced against the individual mechanisms in Part B/C above.

| Group | N-numbers | Ready today with existing workbook data? | What it fixes |
|---|---|---|---|
| Water flux & driving force | N1–N4 | Partial — needs a membrane-permeability registry prior | Replaces the `pressure_drive = P/(P+3)` stand-in (B.7.1) used as a dilution divisor for three separate passage channels |
| Steric / hindered transport | N5–N8 | **Yes** (needs the N33 pore re-fit first) | Replaces the smoothed sigmoid steric entry (B.4.2) with Ferry + Dechadilok–Deen hindrance valid all the way to λ→1; a starter implementation already exists in [docs/next_phase_code/transport_equations.py](next_phase_code/transport_equations.py) |
| Electrostatics | N9–N17 | Mostly **yes** — `MB volume charge density, δm` is 100% filled and currently unused | Replaces the ζ→charge-density heuristic (B.5.2 / C.1 `zeta_charge_scale`) with the measured membrane charge directly, adds counter-ion enrichment (never modelled today) and pH-dependent fixed charge |
| Speciation & activity | N18–N21 | **Yes** for N18/N19 (pKa2 already 30.1% filled, unused) | Fixes zwitterion collapse to near-zero net charge (B.1.1), which currently switches off electrostatics for amphoteric solutes entirely |
| Solution–diffusion & hydrophobic partition | N22–N25 | **Yes** — Abraham E/S/A/B/V descriptors are 100% present and currently unused by both engines | Replaces the LogD-only exponential heuristics (B.8.1/B.8.2, C.1 `km_logp`/`hydro_logp`) with an LSER-based partition coefficient |
| Adsorption / time dependence | N26–N28 | **Yes** — `Measurement time (min)` is 100% filled | Replaces the fixed 0.35-factor sorption discount (B.11.1) with an explicit membrane mass-balance and breakthrough-time estimate |
| PFAS / surfactant-specific | N29–N31 | Partial — SMILES-derivable chain length is free; Ca²⁺ background composition is absent | Currently PFAS is treated as a generic solute with no chain-length or micellisation physics at all |
| Temperature | N32 | No — temperature is **absent from the workbook**; the legacy `TCF` term is computed but never actually used in the rejection path | Both engines are effectively temperature-blind in practice |
| Data-consistency prerequisites | N33–N34 | **Yes**, and arguably the single highest-leverage fix | 77.5% of workbook rows have a solute-to-pore size ratio λ>1 on the *raw* columns because $r_s$ (an MW power law) and $r_p$ (an MWCO power law) are on inconsistent bases — nearly every downstream steric/Donnan/dielectric calculation inherits this |

Beyond individual equations, the audit's **Part G (condition-based routing)** and **Part H (gating redesign)** propose the next architectural step past Part B/C here: instead of one global equation graph with 22–28 shared parameters serving every row, route each row through a small regime-specific expert (dense RO, steric NF, charged NF/DSPM-DE, hydrophobic-sorption, zwitterion, PFAS surfactant, structure-limited) so that, e.g., `pore_diffusion_scale` no longer has to simultaneously serve dense RO and loose charged NF — currently the single largest source of the coupled model's learned parameter movement (mean |Δlog θ| = 0.341, more than any other parameter combined).

---

## Part G — Companion documents

| Document | What it covers that this one does not |
|---|---|
| [Engine_Equations_Calibrated.md](Engine_Equations_Calibrated.md) | The legacy engine's full equation sheet, PART 0–15, in code order, with every intermediate variable |
| [Empirical_Conditions.md](Empirical_Conditions.md) | How to override empirical correlation values at runtime and the `bounds_policy="raise"/"clip"` mechanism |
| [Hybrid_Rejection_Model.md](Hybrid_Rejection_Model.md) | The legacy residual-hybrid design and its validation numbers |
| [Membrane_Equations_Comprehensive_Flows.md](Membrane_Equations_Comprehensive_Flows.md) / `docs/references/Membrane_Equations_Comprehensive.txt` | The general membrane-science literature these equations are drawn from, independent of this codebase |
| [HeatDraft_Study_Guide.md](HeatDraft_Study_Guide.md) | Line-by-line code walkthrough of both engines, worked numerical examples, self-test |
| [HeatDraft_Master_Technical_Report.md](HeatDraft_Master_Technical_Report.md) | The full narrative technical report |
| [HeatDraft_Gap_Audit_and_Improvement_Roadmap.md](HeatDraft_Gap_Audit_and_Improvement_Roadmap.md) | The source of every N-numbered "what more" reference above, with full derivations, gate conditions and routing design |
| [HeatDraft_Next_Phase_Work_Plan.md](HeatDraft_Next_Phase_Work_Plan.md) | Task-by-task implementation plan for closing these gaps, with starter code |
