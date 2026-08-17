# Calibrated RO/NF Engine — Complete Equation Sheet

This document lists **every equation implemented in `simulate_removal.py`
(`OmniMembraneSimulator.simulate_mode_RO`)**, in the exact order the code evaluates
them, with the 24 **learnable parameters** shown in their true positions.

Notation:
* `[LP] name` marks a **learnable parameter** (member of `self.p`, fitted by `calibrate.py`).
* All other numeric coefficients are **fixed** structural constants.
* Fitted values are from `calibrated_params.json` (molecule-disjoint fit, val MAE 16.7%).

All equations are plain text for readability.

---

## PART 0 — Learnable Parameter Vector (self.p)

| # | Parameter | Sits in | Default | Fitted | Bounds |
|---|-----------|---------|---------|--------|--------|
| 1 | `pore_scale`   | steric pore radius        | 1.00  | 0.8376 | [0.70, 2.60] |
| 2 | `steric_exp`   | steric partition exponent | 2.00  | 1.402  | [1.00, 3.00] |
| 3 | `align_gain`   | orientation alignment     | 1.60  | 0.3733 | [0.00, 4.00] |
| 4 | `hydration_k`  | hydration shell           | 0.06  | 0.00051| [0.00, 0.20] |
| 5 | `eps_pore`     | dielectric exclusion      | 42.0  | 30.64  | [10.0, 80.0] |
| 6 | `dipole_amp`   | neutral-polar valence     | 0.90  | 0.6933 | [0.00, 2.00] |
| 7 | `dipole_slope` | polar-density slope       | 1.50  | 0.9150 | [0.30, 4.00] |
| 8 | `donnan_scale` | Donnan charge ratio       | 1.00  | 2.801  | [0.10, 3.00] |
| 9 | `tortuosity`   | pore diffusion path       | 2.50  | 1.473  | [1.00, 6.00] |
| 10| `dm_factor`    | solution-diffusion base   | 0.02  | 0.1854 | [0.001, 0.20]|
| 11| `km_base`      | SD partition prefactor    | 0.002 | 0.02114| [1e-4, 0.02] |
| 12| `km_logp`      | SD LogP slope             | 0.50  | 1.516  | [0.00, 1.50] |
| 13| `hbond_k`      | H-bond friction           | 0.20  | 0.0849 | [0.00, 0.60] |
| 14| `reject_gain`  | global leakage calibration| 1.00  | 0.4400 | [0.30, 1.50] |
| 15| `aspect_gain`  | shape -> aspect ratio     | 4.00  | (fit)  | [1.00, 8.00] |
| 16| `creep_k`      | loading -> surface creep  | 0.20  | (fit)  | [0.02, 1.00] |
| 17| `entangle_gap` | SD size cutoff (nm)       | 0.28  | (fit)  | [0.20, 0.50] |
| 18| `entangle_exp` | SD cutoff steepness       | 8.00  | (fit)  | [2.00, 12.0] |
| 19| `swell_a`      | Flory-Huggins chi base    | 0.50  | (fit)  | [0.20, 0.80] |
| 20| `swell_b`      | Flory-Huggins chi curve   | 0.10  | (fit)  | [0.00, 0.40] |
| 21| `zeta_charge_scale` | |zeta| -> fixed charge | 0.37 | (fit) | [0.05, 2.00] |
| 22| `hydro_gain`   | hydrophobic bypass strength (0=off) | 0.00 | (fit) | [0.00, 5.00] |
| 23| `hydro_logp`   | bypass LogP sensitivity   | 1.00  | (fit)  | [0.30, 3.00] |
| 24| `hydro_size`   | bypass size scale (nm)    | 0.50  | (fit)  | [0.30, 0.80] |

Defaults reproduce the original hand-tuned engine exactly; nothing changes until fitted.

Empirical correlation coefficients and numerical assumptions are now kept
separately in `EMPIRICAL_DEFAULTS` with enforced `EMPIRICAL_BOUNDS`. See
`Empirical_Conditions.md`. Fundamental physical constants remain fixed.
Params 1-14 fitted values are from the 14-param run; params 15-24 populate from the
current 24-param fit (`calibrated_params.json`).

---

## PART 1 — Molecular Descriptors (RDKit, cached per SMILES)

1. **Volume-equivalent Stokes radius** (from computed molar volume `V_m`):
   `r_s = ( 3 * V_m / (4 * pi * N_A) )^(1/3) / 100`   [m]

2. **Formal charge heuristic** (SMARTS proxy; overridden per-row by dataset charge):
   `z = count[N;!H0] - count[C(=O)[O-,OH]]`

3. **Charge/speciation contract:**
   - A measured fractional charge is already the effective charge at the row's pH and
     enters the dielectric and Donnan equations directly.
   - A nominal integer valence is speciated only when explicitly marked nominal:
     `z_eff,pH = z_nominal / (1 + 10^(pKa-pH))` for acids and
     `z_eff,pH = z_nominal / (1 + 10^(pH-pKa))` for bases.
   - This prevents applying Henderson-Hasselbalch twice to datasets that already
     calculated pH-dependent charge.

4. Other descriptors: `MW, LogP, HBD, HBA, TPSA, asphericity, eccentricity(ecc)`.

---

## PART 2 — Solvent & Solute Transport Properties

1. **Hydration shell** (bound water enlarges the diffusing radius):
   `r_hyd = r_s * (1 + [LP]hydration_k * (HBD + HBA))`

2. **Temperature-dependent viscosity:**
   `mu(T) = 0.00089 * exp( 1500 * (1/T - 1/298.15) )`

3. **Stokes-Einstein diffusivity:**
   `D_i = k_B * T / (6 * pi * mu * r_hyd)`

4. **Wilke-Chang cross-check** (reported as a feature):
   `V_A = (4/3) * pi * (r_s*100)^3 * N_A`   [cm3/mol]
   `D_WC = 7.4e-8 * ( (2.6 * 18)^0.5 * T ) / ( (mu*1000) * V_A^0.6 ) * 1e-4`   [m2/s]

5. **Temperature Correction Factor (piecewise):**
   `TCF = exp( k_tcf * (1/298.15 - 1/T) )`,  `k_tcf = 2640 if T>=298.15 else 3020`

---

## PART 3 — Ellipsoidal Geometry

1. **Shape anisotropy → aspect ratio p = a/b:**
   `shape = max(asphericity, 0.6 * ecc)`
   `p = 1 + [LP]aspect_gain * clamp(shape, 0, 0.95)`

2. **Volume-conserving semi-axes (a*b^2 = r_s^3):**
   `b = r_s / p^(1/3)`   (semi-minor)
   `a = p * b`           (semi-major)

---

## PART 4 — Orientational Partition Function (probabilistic core)

The ellipsoid tilts at angle `theta` to the pore axis; its blocking radius sweeps
between the minor axis (aligned) and major axis (broadside). A Boltzmann average over
orientation gives the steric partition coefficient.

1. **Effective steric pore radius:**
   `r_p_eff = [LP]pore_scale * r_p`

2. **Wall shear rate & rotational diffusion:**
   `gamma_dot = 8 * u / d_h`
   `D_rot = k_B * T / (8 * pi * mu * b^3)`
   `Pe_rot = gamma_dot / D_rot`   (rotational Peclet — Jeffery-orbit alignment)

3. **Alignment strength (creep softens it):**
   `alpha = [LP]align_gain * ln(1 + Pe_rot) * (1 - 0.5 * P_creep)`

4. **Per-orientation blocking radius and steric term:**
   `r_eff(theta) = sqrt( (b*cos theta)^2 + (a*sin theta)^2 )`
   `lambda(theta) = r_eff(theta) / r_p_eff`
   `Phi_st(theta) = (1 - lambda)^([LP]steric_exp)`  if lambda<1, else 0

5. **Boltzmann * solid-angle weight and orientation average** (32-point quadrature):
   `w(theta) = exp(-alpha * sin^2 theta) * sin theta`
   `Phi_orient = SUM[ Phi_st(theta) * w(theta) ] / SUM[ w(theta) ]`
   `lambda_eff = SUM[ lambda(theta) * w(theta) ] / SUM[ w(theta) ]`

---

## PART 5 — Hindered Transport Factors (Renkin / Bungay-Brenner)

Evaluated at `lambda = lambda_eff`:

1. **Diffusive hindrance:**
   `K_d = 1 - 2.104*lambda + 2.09*lambda^3 - 0.95*lambda^5`   (>=0)

2. **Convective hindrance (SHP form):**
   `K_c = (2 - (1-lambda)^2) * (1 + 0.054*lambda - 0.988*lambda^2 + 0.441*lambda^3)`

---

## PART 6 — Dielectric (Born) Exclusion — DSPM-DE

Confined-pore water has lower permittivity; charged/polar solutes pay a solvation penalty.

1. **Polar-surface density and effective valence:**
   `polar_density = TPSA / MW`
   `z_dipole = [LP]dipole_amp * tanh( [LP]dipole_slope * polar_density )`
   `z_eff = sqrt( z^2 + z_dipole^2 )`

2. **Born solvation energy and partition:**
   `dW_Born = z_eff^2 * e^2 / (8 * pi * eps_0 * r_s) * ( 1/[LP]eps_pore - 1/eps_bulk )`
   `Phi_diel = exp( -dW_Born / (k_B * T) )`,   `eps_bulk = 80`

---

## PART 7 — Donnan Co-ion Exclusion

Fixed membrane charge `X_d` repels like-signed solutes. Its **sign and magnitude** come
from the row's zeta potential:
   `X_d = -[LP]zeta_charge_scale * |zeta_mV|`  (sign follows sign(zeta))

1. **Charge ratio:**
   `rho = [LP]donnan_scale * |X_d| / (2 * C)`

2. **Partition (co-ion repelled; counter-ion capped at 1):**
   `Phi_Donnan = ( sqrt(rho^2 + 1) - rho )^|z|`   if sign(z)=sign(X_d), else 1

---

## PART 8 — Total Partition & Reflection Coefficient

1. **Total partition (steric x dielectric x Donnan):**
   `Phi_total = Phi_orient * Phi_diel * Phi_Donnan`

2. **Reflection coefficient (SHP):**
   `sigma = clamp( 1 - K_c * Phi_total , 0, 1 )`

---

## PART 9 — Hydrodynamics & Concentration Polarization (per spatial node)

1. **Dimensionless groups:**
   `Re = rho * u * d_h / mu`
   `Sc = mu / (rho * D_i)`
   `Sh = 1.85 * (d_h/L * Re * Sc)^0.33`   (laminar, Re<2100)
        `= 0.023 * Re^0.8 * Sc^0.33`       (turbulent)
   `f  = 96/Re` (laminar)  or  `0.316 * Re^-0.25` (turbulent)
   `k  = Sh * D_i / d_h`   (mass-transfer coefficient)

2. **Concentration polarization:**
   `CP = exp( J_w / k )`

3. **Osmotic non-ideality (Pitzer-lite), m ~ C/1000:**
   `phi_osm(C) = 1 - 0.35*sqrt(m) + 0.15*m`
   `pi(C) = phi_osm(C) * C * R * T`

---

## PART 10 — Implicit Water-Flux Loop (Picard, under-relaxed)

Membrane resistance is swollen by Flory-Huggins affinity:
`chi = [LP]swell_a + [LP]swell_b*|LogP-1.5|^2`,  `swelling = clamp(chi,0.5,1)`,  `R_m = R_m_base * swelling`

Iterate to convergence:
```
CP    = exp( J_w / k )
NDP   = P - sigma * ( pi(C*CP) - pi(C) )
J_w   = 0.1 * max(0, NDP / (mu * R_m)) + 0.9 * J_w
```

---

## PART 11 — Solute Permeability (two parallel pathways)

1. **Hindered pore diffusion:**
   `P_s,pore = Phi_total * K_d * D_i / ( delta_m * [LP]tortuosity )`

2. **Solution-diffusion through the dense layer:**
   `K_m = [LP]km_base * exp( [LP]km_logp * max(0, LogP) )`
   `entanglement = exp( -( r_s_nm / [LP]entangle_gap )^([LP]entangle_exp) )`
   `h_bond_friction = exp( -[LP]hbond_k * (HBA + HBD) )`
   `D_m = D_i * [LP]dm_factor * entanglement * h_bond_friction`
   `P_SD = D_m * K_m / delta_m`

3. **Total:** `P_s = P_s,pore + P_SD`

---

## PART 12 — Spiegler-Kedem-Katchalsky Rejection

1. **Real rejection:**
   `F = exp( -(1 - sigma) * J_w / P_s )`
   `R_real = sigma * (1 - F) / (1 - sigma * F)`
   (`R_real = 1` if `P_s -> 0` or `sigma -> 1`)

2. **Observed rejection (polarization-corrected):**
   `R_obs = R_real / ( R_real + (1 - R_real) * CP )`

---

## PART 12b — Hydrophobic Permeation Bypass (NEW)

A small, greasy solute can cross the membrane by **dissolving into and diffusing
through the polymer**, even when the pore sterically reflects it (`sigma -> 1`, which
otherwise forces `R_real = 1`). This is a *parallel* channel that relaxes the pore
rejection. Applied per node, after SKK:

1. **Hydrophobic partition into the polymer** (LogP not clamped, so hydrophilic
   solutes are suppressed and stay rejected):
   `K_hydro = exp( [LP]hydro_logp * LogP )`

2. **Size gate** (small molecules dissolve/diffuse through more easily):
   `G_size = exp( -( r_s_nm / [LP]hydro_size )^2 )`

3. **Bypass permeance** (a solution-diffusion conductance):
   `P_hydro = [LP]hydro_gain * D_i * K_hydro * G_size / delta_m`   [m/s]

4. **Flux-diluted passage fraction** (bounded 0..1):
   `passage_hydro = P_hydro / ( J_w + P_hydro )`

5. **Relaxed observed rejection:**
   `R_obs <- R_obs * ( 1 - passage_hydro )`

`[LP]hydro_gain = 0` disables the channel and reproduces the previous engine exactly.

### Interdependence of the bypass
The bypass is not a bolt-on; it couples to the rest of the model:
* **`D_i`** carries in the hydration shell (`[LP]hydration_k`), temperature and viscosity
  — so a bulkier hydration shell slows the bypass.
* **`J_w`** is the converged water flux from PART 10, itself set by pressure, membrane
  resistance (`swell_a/b`), reflection `sigma` and concentration polarization. Higher
  flux **dilutes** the bypass (`passage_hydro` falls), so the same solute leaks less at
  high pressure — a genuine feedback with the flux loop.
* **`LogP`** simultaneously raises `K_m` (PART 11 solution-diffusion) and `K_hydro`
  here, so hydrophobicity acts through two coupled channels.
* **`r_s`** feeds both the steric partition (PART 4) that *creates* the rejection and the
  size gate `G_size` that *relaxes* it — the two size dependencies oppose each other,
  which is exactly the small-molecule regime the bypass targets.

---

## PART 13 — 1D Module Mass Balance (10-node plug flow)

Marched along the module element `dz` at each node:

`local_permeate = J_w * W * dz`
`P   <- P  - f * (rho * u^2) / (2 * d_h) * dz`          (Darcy-Weisbach pressure drop)
`u   <- max(0.01, u - (J_w / d_h) * dz)`                 (water removal slows crossflow)
`C   <- C * ( 1 + (J_w * R_obs * dz) / (u * d_h) )`      (wall enrichment)

Cup-mixed permeate concentration:
`C_p = SUM[ local_permeate * C_node * (1 - R_obs) ] / SUM[ local_permeate ]`

---

## PART 14 — Global Soft Calibration (leakage) & Output

A lumped pore-size-distribution / defect-leakage correction on the pass fraction.
`reject_gain < 1` lifts passage most where the ideal model rejects hardest — the
mechanism that removes the systematic over-rejection.

`passage = clamp( C_p / C_f , 0, 1 )`
`passage_cal = passage ^ ([LP]reject_gain)`
`Rejection_% = 100 * ( 1 - passage_cal )`

---

## PART 15 — Auxiliary Relations

1. **Langmuir adsorption → surface creep probability:**
   `q_max = max(1, 10*LogP)`,  `K = max(0.01, 0.5*LogP)`
   `q = q_max * K * C / (1 + K * C)`
   `P_creep = 1 - exp( -[LP]creep_k * q )`

2. **Antoine water vapour pressure (MD mode):**
   `p_sat(T) = 10^( 8.07131 - 1730.63/(233.426 + T_C) ) * 133.322`   [Pa]

---

### Provenance
* Core transport chains (SKK, DSPM, CP, module ODEs) follow
  `Membrane_Equations_Comprehensive_Flows.md` Parts 1-3.
* Learnable coefficients are calibrated by `calibrate.py`; values in
  `calibrated_params.json` auto-load into the engine.
