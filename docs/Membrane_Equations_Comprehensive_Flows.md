# Comprehensive Mathematical Membrane Relations (Ultimate Edition)

This document is the absolute, unified mapping of all mathematical relations derived from the Membrane Equations Handbook. 

It is divided into five main parts:
1. **Interconnected Equation Chains** (Exact variable substitutions)
2. **Significant Standalone Equations** (Metrics and characterisation)
3. **Global Interdependency Hubs** (How core variables ripple across models)
4. **Deep System Loops & Hidden Reliances** (Catastrophic feedback loops)
5. **Advanced Nuances & Edge-Case Math** (Newly added piecewise functions, numerical solvers, and trade-offs)

*All equations are formatted in plain text for maximum readability.*

---

## PART 1: Interconnected Equation Chains

### 1. Concentration Polarization & Flux Iteration (RO/NF)
1. **Viscosity & Density:** 
   `mu(T) = mu_0 * exp(E_v / RT)`
   `rho(T, S) = rho_0 * [1 - beta(T - T_0) + gamma * S]`
2. **Diffusivity (D) via Wilke-Chang:**
   `D = 7.4e-8 * [ (phi * M_B)^0.5 * T ] / [ mu * V_A^0.6 ]`
3. **Hydrodynamics (Re, Sc, Pe):** 
   `Sc = mu / (rho * D)`
   `Re = (rho * u * d_h) / mu`
   `Pe = Re * Sc` (Peclet Number: Convection vs Diffusion)
4. **Mass Transfer (k):**
   `Sh = 1.85 * (Re * Sc * d_h / L)^0.33` 
   `k = (Sh * D) / d_h`
5. **Polarization (C_m) & Osmotic Pressure (pi_m):**
   `C_m = C_p + (C_b - C_p) * exp(J_w / k)`
   `pi_m = phi_osmotic * i * C_m * R * T`
6. **Implicit Flux Loop:**
   `J_w = A * [ Delta_P - sigma * pi_b * exp(J_w / k) ]`

### 2. Irreversible Thermodynamics (Leaky Membranes)
1. **Kedem-Katchalsky Fluxes:**
   `J_v = L_p * (Delta_P - sigma * Delta_pi)`
   `J_s = P_s * Delta_C + (1 - sigma) * C_mean * J_v`
2. **Spiegler-Kedem-Katchalsky Rejection:** 
   `F = exp[ -(1 - sigma) * J_v / P_s ]`
   `R_real = sigma * (1 - F) / (1 - sigma * F)`
3. **Real vs Observed Rejection:** 
   `R_obs = R_real / [ R_real + (1 - R_real) * exp(-J_w / k) ]`

### 3. Spatial Module Simulation (1D Plug Flow ODEs)
1. **Local Friction (f) (Laminar vs Turbulent):**
   `f(z) = 96 / Re` (If Re < 2100)
   `f(z) = 0.316 * (Re)^-0.25` (If Re > 4000)
2. **Pressure Drop (dP/dz):**
   `dP_f / dz = -f(z) * (rho * u(z)^2) / (2 * d_h)`
3. **Local Driving Force:**
   `Delta_P_net(z) = [P_f(z) - P_p] - sigma * [pi_f(z) - pi_p]`
4. **Mass Balance ODEs:** 
   `dQ_f / dz = -J_w(z) * W`
   `d(Q_f * C_f) / dz = -J_s(z) * W`

### 4. Size & Charge Exclusion (Donnan Steric Pore Model - DSPM)
1. **Size Partitioning (Phi_i) & Reflection (sigma):** 
   `lambda = r_s / r_p` 
   `Phi_i = (1 - lambda)^2`
   `sigma = 1 - Phi_i * (1 + 2*lambda - lambda^2)`  (Full SHP model)
2. **Donnan Potential (E_Donnan):**
   `E_Donnan = -(R * T) / (z * F) * ln(a_m / a_b)`
3. **Concentration Ratio (c_i / C_i):**
   `c_i / C_i = Phi_i * exp( (-z_i * F / RT) * E_Donnan )`
4. **Pore Transport (Nernst-Planck):**
   `J_i = -D_i * grad(c_i) - z_i * u_i * F * c_i * grad(phi) + c_i * v`

### 5. Microstructure to Hydraulic Resistance (MF/UF)
1. **Intrinsic Permeability (kappa) via Kozeny-Carman:**
   `kappa = (epsilon^3 * d_p^2) / [180 * (1 - epsilon)^2]`
2. **Membrane Resistance (R_m):**
   `R_m = L / kappa = (8 * tau * L) / (epsilon * r_p^2)`
3. **Macroscopic Flux (J):** 
   `J = Delta_P / [ mu * (R_m + R_c + R_p + R_a) ]`

### 6. Thermodynamics of Adhesion to Cake Fouling
1. **Electrical Double Layer (1/kappa and zeta):**
   `1/kappa = sqrt( (epsilon * epsilon_0 * R * T) / (2 * F^2 * I) )`
   `zeta = (mu_E * eta) / (epsilon * epsilon_0)`
2. **Total Interaction (U_total):** 
   `U_EL = 2 * pi * epsilon * R_p * zeta_1 * zeta_2 * exp(-kappa * h)`
   `U_total = U_LW + U_AB + U_EL`
3. **Cake Resistance Growth (R_c):** 
   `R_c(t) = alpha_0 * Delta_P^s * C_b * integral[ J(t) dt ]`
   `J(t) = Delta_P / [ mu * (R_m + R_c(t)) ]`

### 7. Gas Permeability & Selectivity Constraints
1. **Diffusivity (D_A) via Time-Lag:**
   `D_A = L^2 / (6 * theta)`
2. **Permeability (P_A):**
   `P_A = D_A * (C_A / p_A)`
3. **Robeson Upper Bound Limit:**
   `P_A <= beta / (P_A / P_B)^n`
4. **Knudsen Diffusion (Small Pore Flow):**
   `D_K = (2/3) * r * sqrt( (8 * R * T) / (pi * M) )`

### 8. Swelling & Polymer Transport
1. **Flory-Huggins Affinity (chi):**
   `chi = [V_s * (delta_p - delta_s)^2] / (R * T)`
2. **Polymer Swelling (phi_p):** 
   `ln(1 - phi_p) + phi_p + chi * phi_p^2 + (rho * V_s / M_c) * (phi_p^(1/3) - phi_p/2) = 0`
3. **Modified Flux:**
   `D = D_0 * exp(-E_D(phi_p) / RT)`
   `J_i = (D * S / L) * (p_i,0 - p_i,L)`

### 9. Thermal Polarization to Energy Balance (MD / Pervaporation)
1. **Membrane Temperature (T_m,f):**
   `T_m,f = T_b,f - TPC * (T_b,f - T_b,p)`
2. **Saturation Pressure (p_sat) via Antoine:**
   `log10(p_sat_f) = A - [ B / (C + T_m,f) ]`
3. **Mass Flux (J_w):**
   `J_w = B_m * [ p_sat_f(T_m,f) - p_sat_p(T_m,p) ]`
4. **Latent Heat Loss ODE:**
   `d(Q * rho * c_p * T_b,f) / dz = -J_w * Delta_H_vap * W`

### 10. Forward Osmosis & Osmotic Power (PRO)
1. **Structural Parameter (S):**
   `S = (t * tau) / epsilon`
2. **Dual Polarization Flux:** 
   `J_w = A * [ pi_D,b * exp(-J_w * S / D) - pi_F,b * exp(J_w / k) - Delta_P ]`
3. **Power Density (W):** 
   `W = J_w * Delta_P`

### 11. Electrochemical Transport & Water Splitting (Electrodialysis)
1. **Ion Flux (N_i):** `N_i = I / (z * F)`
2. **Limiting Current Density (i_lim):** 
   `i_lim = (z * F * D * C_b) / [ (D/k) * (t_m - t_s) ]`
3. **Current Efficiency (eta):** 
   `eta = (z * F * Q * Delta_C) / (N * I)`

### 12. Batch & Diafiltration Concentration Decay
1. **Volume Concentration Factor (VCF):**
   `VCF = V_0 / V(t)`
2. **Concentration over time (C(t)):**
   Batch: `C(t) = C_0 * VCF^(1 - R)`
   Diafiltration: `C(t) = C_0 * exp(-R * NDV)`

---

## PART 2: Significant Standalone & Characterisation Equations

### Fluid Dynamics & Packaging Constraints
* **Navier-Stokes (Continuity & Momentum):** 
  `div(u) = 0`
  `du/dt + u * grad(u) = -grad(P) + mu * laplacian(u)`
* **Wall Shear Stress:**
  `tau_w = mu * (du/dy)_wall = mu * gamma_dot`
* **Graetz & Dean Numbers:** 
  `Gz = (d_h / L) * Re * Sc`
  `De = Re * sqrt(d_h / 2 * R_c)`
* **Module Packing Density:** 
  `phi = n * (d_o / D_module)^2`
* **Overall Mass-Transfer Coefficient:**
  `1/K_ov = 1/k + 1/(P_m / L)`

### Fouling & Scaling Characterisation
* **SDI & Modified Fouling Index (MFI):** 
  `SDI = [1 - (t_i / t_f)] / T * 100`
  `MFI = (mu * alpha * C_b) / (2 * Delta_P * A^2)`
* **Langelier Saturation Index (LSI):** 
  `LSI = pH - pH_s`  where  `pH_s = (9.3 + A + B) - (C + D)`
* **Stiff & Davis Stability Index (S&DSI):** 
  `S&DSI = pH - pCa - pAlk - K`
* **Adsorption Isotherms:**
  Langmuir: `q = (q_max * K * C) / (1 + K * C)`
  Freundlich: `q = K_F * C^(1/n)`
* **Monod Growth Kinetics (Biofouling):**
  `mu_growth = (mu_max * S) / (K_s + S)`
* **Bubble Point Equation:** 
  `Delta_P_bp = (4 * gamma * cos(theta)) / d_max`

### Flux Decline & Recovery Models
* **Hermia's Integrated Flux-Decline Laws:** 
  Complete (n=2): `J = J_0 * exp(-K_b * t)`
  Standard (n=1.5): `1/sqrt(J) = 1/sqrt(J_0) + K_s * t / 2`
  Intermediate (n=1): `1/J = 1/J_0 + K_i * t`
  Cake (n=0): `1/J^2 = 1/J_0^2 + K_c * t`
* **Asymptotic Empirical Flux Decline:**
  `J(t) = (J_0 - J_inf) * exp(-k * t) + J_inf`
* **Mechanical Membrane Compaction:** 
  `J(t) = J_0 * t^-m`
* **Flux Recovery Ratio (Cleaning Efficacy):**
  `FRR = (J_w,clean / J_w,virgin) * 100%`

### Plant-Scale Process Metrics
* **Concentration Factor (CF) vs Recovery (r):** 
  `CF = C_c / C_f = [1 - r*(1 - R)] / (1 - r)`
* **Log-Mean Osmotic Pressure & Concentration:** 
  `Delta_pi_LM = (Delta_pi_f - Delta_pi_c) / ln(Delta_pi_f / Delta_pi_c)`
  `C_fc,LM = (C_f - C_c) / ln(C_f / C_c)`
* **Seawater Osmotic Pressure (Rule of Thumb):** 
  `pi_bar = 0.0117 * TDS_mgL * (T_celsius + 273) / 298`
* **Overall Mass Balance:**
  `Q_f * C_f = Q_p * C_p + Q_c * C_c`
* **Normalised Permeate Flow (ASTM D4516):** 
  `Q_n = Q_f * TCF * (NDP_o / NDP_f)`
* **Specific Energy Consumption (SEC):**
  `SEC_kWh_m3 = 0.02778 * Delta_P_bar / (eta_pump * r)`

---

## PART 3: Global Interdependency Hub Variables

1. **The Temperature (T) Hub:** 
   Changes in `T` alter Viscosity and Density, Solute Diffusivity, Debye Length, Saturation Vapor Pressure, and Scaling Indices. Changing `T` forces a recalculation of almost every equation.
2. **The Flux (J) Feedback Hub:** 
   High flux creates Concentration Polarization, which creates Osmotic Pressure, which chokes the flux. High flux also removes water, dropping velocity (`u`), which lowers mass-transfer (`k`), worsening polarization.
3. **The pH & Chemistry Hub:** 
   Feed pH dictates membrane charge, which can invert ion-rejection profiles while simultaneously destroying electrostatic repulsion (XDLVO), causing spontaneous colloidal fouling.
4. **The Concentration (C) Hub:** 
   As concentration rises along a module, it increases viscosity/density, depresses diffusivity, and exponentially increases osmotic pressure. In polymers, high concentration physically swells the membrane.

---

## PART 4: Deep System Loops & Hidden Reliances

1. **The Monod Biofouling Positive Feedback Loop:** 
   As biofilm grows, it lowers flux, causing the substrate `S` at the wall to spike. Fouling actively feeds itself, causing exponential acceleration.
2. **The Compressible Cake "Death Spiral":** 
   When running at constant flux, fouling forces the feed pump to increase pressure. Higher pressure physically compresses the cake layer (`alpha = alpha_0 * Delta_P^s`), exponentially increasing its resistance, requiring even more pressure until the pump trips.
3. **The Reverse Solute Flux Feedback (FO):** 
   Draw solute leaking backward destroys the osmotic driving force, dropping water flux, trapping the leaked draw solute. If the draw solute is a nutrient, it triggers the biofouling loop.
4. **The SKK Flux-Rejection Dependency:** 
   A membrane's rejection relies on water flux (`F = exp(-J_v / P_s)`). If flux drops due to fouling, salt rejection collapses intrinsically, causing a spike in permeate salinity.
5. **Surface Tension & Wetting Failure (MD):** 
   If trace surfactants lower surface tension, water punches through the pores (Liquid Entry Pressure breached), instantly turning the thermal membrane into a leaky hydraulic filter.
6. **The Spacer Mesh Trade-off:** 
   A tight spacer weave boosts mass transfer (`k`), killing polarization, but exponentially increases friction (`f`), stealing downstream driving pressure.
7. **Osmotic Non-Ideality at High Recovery:** 
   As recovery goes up, the concentrate becomes extremely salty. The osmotic coefficient (`phi`) deviates wildly from 1.0, meaning osmotic pressure scales non-linearly, causing a massive choke at the tail end.

---

## PART 5: Advanced Nuances & Edge-Case Math

This section covers the mathematical anomalies, piecewise functions, and advanced numerical implementations that lie beneath the core equations.

### 1. The Piecewise Temperature Correction Factor (TCF)
The TCF is not a single smooth function; it breaks depending on whether you are above or below the 25 °C reference point.
* `TCF = exp( k * [1/298 - 1/T] )`
* **The Break:** If `T >= 298 K`, `k = 2640`. If `T < 298 K`, `k = 3020`.

### 2. Electrophoretic Mobility Limiting Regimes
The formula for extracting Zeta potential depends heavily on the ionic strength of the water (Debye length `1/kappa` vs particle radius `a`).
* **Smoluchowski Limit (High Salinity, kappa*a >> 1):** `mu_E = (epsilon * zeta) / eta`
* **Hückel Limit (Low Salinity, kappa*a << 1):** `mu_E = (2 * epsilon * zeta) / (3 * eta)`

### 3. The Temperature-Rejection Trade-Off (The Permeate Salinity Spike)
* **The Math:** `R(T) = R_25 - b * (T - 25)`
* **The Reality:** Operators often heat feed water to lower viscosity and boost flux (`J_w`). However, higher temperature increases the diffusion coefficient of salts (`D_s`). This means salt permeability (`P_s`) rises faster than water permeability (`A`). Therefore, heating the water yields more product, but mathematically guarantees a dirtier, saltier permeate.

### 4. Advanced Numerical Solvers (Simulation Implementations)
Real process simulators do not use simple explicit Euler stepping due to instability; they rely on advanced numerical methods.
* **Fourth-Order Runge-Kutta (RK4) for the Mass Balance ODEs:**
  To solve `dy/dz = f(z, y)` across a module element `dz`:
  `k_1 = f(z_i, y_i)`
  `k_2 = f(z_i + dz/2, y_i + (dz/2)*k_1)`
  `k_3 = f(z_i + dz/2, y_i + (dz/2)*k_2)`
  `k_4 = f(z_i + dz, y_i + dz*k_3)`
  `y_i+1 = y_i + (dz/6) * [k_1 + 2*k_2 + 2*k_3 + k_4]`
* **Newton-Raphson for Implicit Flux (Replacing Picard Iteration):**
  When polarization is severe, Picard iteration fails to converge. You must isolate the flux residual `f(J_w) = J_w - A*[Delta_P - sigma*pi_b*exp(J_w/k)] = 0` and solve via:
  `J_w(n+1) = J_w(n) - [ f(J_w(n)) / f'(J_w(n)) ]`
