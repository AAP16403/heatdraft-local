# HeatDraft v2 — Master Equation Sequence

**Design contract:** Every prediction runs a strict, sequential, condition-routed chain of first-principles equations in SI units.
- **`[LAW]`** Exact thermodynamic, conservation, or transport equation — **never altered or bypassed by ML**.
- **`[EMP -> ML]`** Empirical constitutive closure — **the ONLY places PyTorch ML is allowed to fine-tune**, strictly bounded around physical literature priors and trained end-to-end via gradients flowing *through* the exact physics graph.
- **`[GATE]`** Hard or physical condition that selects which branch runs (or abstains).
- **Invariant:** `no_additive_residual = True` — zero black-box additive correction on rejection.

---

## Stage 0 — Input Hygiene, SI Units & Provenance Gate `[GATE]`

1. **Identity gate (`GL-01`):** Parse `SMILES` in RDKit; check `|MW_smiles - MW_reported| <= max(20 Da, 10%)`; verify cleaned InChIKey. Invalid $\implies$ `R0 (Abstain)`.
2. **SI unit harmonization (`GL-02`):**
   - $\Delta P\text{ [Pa]} = P_{\text{bar}}\times 10^5 = P_{\text{kPa}}\times 10^3$
   - $T\text{ [K]} = T_{^\circ\text{C}} + 273.15$ (prior $298.15\text{ K}$ when absent, provenance flagged)
   - $A_{25}\text{ [m/(Pa}\cdot\text{s)]} = A_{\text{LMH/bar}} \times 2.77778\times 10^{-12}$
   - $I\text{ [mol/m}^3\text{]} = I_{\text{mM}}$ (prior $10\text{ mol/m}^3$ when absent — **never** trace $c_f$)
   - $\gamma_m\text{ [J/m}^2\text{]} = \gamma_{m,\text{mJ/m}^2}\times 10^{-3}$
   - Radii $r_s, r_p, r_{\min}, r_{\max}$ in $\text{m}$; diffusivity $D_\infty$ in $\text{m}^2/\text{s}$; concentrations $c_f, X_d, [\text{Ca}^{2+}]$ in $\text{mol/m}^3$.
3. **Input completeness tier (`GL-06`):** `T0` (full measured), `T1` (measured + registry), `T2` (measured + priors), `T3` (identity-only $\implies$ `R0 Abstain`).

---

## Stage 1 — Temperature-Dependent Fluid & Solute Bulk Properties (Hub 1: $T$)

1. **Water viscosity `[LAW]`** *(Handbook #103, N32)*:
   $$\mu(T) = \mu_{25}\exp\!\left[\frac{E_\mu}{R}\left(\frac{1}{T} - \frac{1}{298.15}\right)\right]$$
2. **Water density `[LAW]`** *(Handbook #104)*:
   $$\rho(T, S) = \rho_0\big[1 - \beta_T(T - 298.15) + \gamma_S S\big]$$
3. **Bulk diffusivity $D_\infty(T)$ `[LAW + Unit Guard]`** *(N25, N34)*:
   - Hayduk–Laudie reference:
     $$D_{\text{HL}}(T) = \frac{1.326\times 10^{-14}}{\mu_{\text{cP}}(T)^{1.14}\,V_{b,\text{cm}^3/\text{mol}}^{0.589}}\quad [\text{m}^2/\text{s}]$$
   - If reported $D$ (harmonized from the $10^{-9}$ vs $10^{-5}\text{ cm}^2/\text{s}$ populations) is within $3\times$ of $D_{\text{HL}}(298)$, scale by Stokes–Einstein $D_\infty(T) = D_{25}\frac{T\mu_{25}}{298.15\,\mu(T)}$; else use $D_{\text{HL}}(T)$.
4. **Consistent solute radius $r_s$ & shape `[LAW]`** *(N8, N29–N30)*:
   - Stokes–Einstein hydrated radius:
     $$r_s = \frac{k_B T}{6\pi\,\mu(T)\,D_\infty(T)}$$
   - Molecular projection width $r_{\text{width}} = d_{\min}/2$ and aspect ratio $\alpha_{\text{shape}} = d_{\max}/d_{\min}$.
   - **Condition (`N8`):** If $\alpha_{\text{shape}} > 1.5$, blend entry radius $r_{\text{eff}}$ toward $r_{\text{width}}$ (orientation-weighted cylindrical entry).
   - **Condition (`PFAS`, `N29–N30`):** If contiguous $n_{\text{CF}_2} \ge 3$, compute Tanford tail length $l_{\text{tail}} = 0.154 + 0.1265\,n_C\text{ nm}$, $\text{CMC}(n_{\text{CF}_2})$, monomer fraction $f_{\text{mono}} = \min(1, \text{CMC}/c_f)$, and micelle radius $r_{\text{mic}} \approx 1.5\,l_{\text{tail}}$ when $c_f > 0.1\,\text{CMC}$.
5. **Temperature-corrected water permeability $A(T)$ `[LAW]`** *(Handbook #51, piecewise ASTM TCF)*:
   $$\text{TCF}(T) = \exp\!\left[k_{\text{TCF}}\left(\frac{1}{298.15} - \frac{1}{T}\right)\right], \quad k_{\text{TCF}} = \begin{cases} 2640 & T \ge 298.15\text{ K} \\ 3020 & T < 298.15\text{ K} \end{cases}, \quad A(T) = A_{25}\cdot\text{TCF}(T)$$

---

## Stage 2 — Aqueous Chemistry & Solute Speciation (Hub 3: $\text{pH}, I, T$)

1. **Activity & temperature $\text{p}K_a$ corrections `[LAW, Gated]`** *(N20, N21)*:
   - **If $I > 20\text{ mM}$ (Davies):** $\text{p}K_a' = \text{p}K_a + (2z_{\text{acid}} - 1)\cdot 0.509\left(\frac{\sqrt{I_M}}{1+\sqrt{I_M}} - 0.3 I_M\right)$.
   - **If $T$ measured & $\Delta H^\circ$ known (van 't Hoff):** $\text{p}K_a(T) = \text{p}K_a(298) + \frac{\Delta H^\circ}{2.303 R}\left(\frac{1}{T} - \frac{1}{298.15}\right)$.
2. **Multiprotic Henderson–Hasselbalch speciation `[LAW]`** *(Handbook #36, N18–N19)*:
   $$\alpha_j(\text{pH}) = \frac{\prod_{k\le j}10^{\text{pH}-\text{p}K_{a,k}}}{\sum_{n=0}^{m}\prod_{k\le n}10^{\text{pH}-\text{p}K_{a,k}}}$$
   $$\bar{z} = \sum_j z_j\alpha_j, \qquad z_{\text{rms}} = \sqrt{\sum_j z_j^2\alpha_j}, \qquad f_{\text{zw}} = \alpha_{(+,-)}$$
3. **pH-dependent distribution coefficient $\log D(\text{pH})$ `[LAW]`**:
   - Anchored to measured $\log D_{5.5}$ / $\log D_{7.4}$ when present; otherwise Henderson–Hasselbalch shift from $\log K_{ow}$ using $\alpha_{\text{neutral}}(\text{pH})$.
4. **Debye screening length $\lambda_D$ `[LAW]`** *(Handbook #35, N17)*:
   $$\lambda_D = \kappa^{-1} = \sqrt{\frac{\varepsilon_b\varepsilon_0 R T}{2 F^2 I}}$$

---

## Stage 3 — Membrane State & Effective Microstructure

1. **Effective pore radius, PSD spread, compaction & solute steric hydration `[LAW + EMP -> ML #1]`** *(Handbook #117, N7, N33)*:
   - Registry / neutral-solute re-fitted base $r_{p,0}$ on the **same Stokes–Einstein basis** as $r_s$.
   - Mechanical compaction: $r_p(\Delta P) = r_{p,\text{eff}}\,(1 - c_{\text{comp}}(\Delta P))$.
   - **`[EMP -> ML #1A]` (membrane-only):** Bounded ML refinement of $(r_{p,\text{eff}}, \sigma^*)$ from MWCO, $A_{25}$, polymer class, roughness, and $\Delta P$ (strictly invariant to solute identity).
   - **`[EMP -> ML #1B]` (solute-only):** Bounded hydration-shell / dehydration steric factor on $r_{\text{eff}}$ from molecular projections, asphericity, H-bonding (Abraham `A, B, S`), polarity, and $\log D(\text{pH})$.
2. **Hagen–Poiseuille effective thickness $\Delta x / \varepsilon$ `[LAW]`** *(Handbook #2, N14)*:
   $$\frac{\Delta x}{\varepsilon} = \frac{r_p^2}{8\,\mu(T)\,A(T)}$$
3. **pH-dependent membrane charge density $X_d(\text{pH}, I, \text{Ca}^{2+})$ `[LAW + EMP -> ML #2]`** *(N9, N10, N11, N31)*:
   - Amphoteric site dissociation:
     $$X_{d,\text{site}}(\text{pH}) = -\frac{X_{\text{COOH}}}{1 + 10^{\text{p}K_{\text{COOH}}-\text{pH}}} + \frac{X_{\text{NH}_2}}{1 + 10^{\text{pH}-\text{p}K_{\text{NH}_2}}}$$
   - Anchored to measured $\zeta$ via Grahame equation $\sigma_s = \sqrt{8\varepsilon_b\varepsilon_0 R T I}\sinh\!\left(\frac{F\zeta}{2RT}\right)$, $X_{d,\text{Grahame}} = \frac{2\sigma_s}{F r_p}$.
   - **Condition (`N31`):** When divalent cations $[\text{Ca}^{2+}] > 0$ are measured:
     $$\theta_{\text{Ca}} = \frac{K_{\text{Ca}}[\text{Ca}^{2+}]}{1 + K_{\text{Ca}}[\text{Ca}^{2+}]}, \qquad X_{d,\text{eff}} = X_d\,(1 - \theta_{\text{Ca}})$$
   - **`[EMP -> ML #2]`:** Bounded ML refinement of $(X_{\text{COOH}}, X_{\text{NH}_2}, \text{p}K_{\text{COOH}}, K_{\text{Ca}})$ from $\zeta$, polymer IEP, contact angle, and $I$.
4. **Confined pore dielectric permittivity $\varepsilon_p$ `[LAW + EMP -> ML #3]`** *(N15, N16)*:
   - Bowen–Welfoot confined water layer ($d = 0.28\text{ nm}$):
     $$\varepsilon_p = \varepsilon_b - 2(\varepsilon_b - \varepsilon^*)\frac{d}{r_p} + (\varepsilon_b - \varepsilon^*)\left(\frac{d}{r_p}\right)^2$$
   - **`[EMP -> ML #3]`:** Bounded ML refinement of $\varepsilon^* \in [6, 60]$ (and image-force coupling $\alpha_{\text{im}}$) from polymer class, contact angle, and $r_p$.

---

## Stage 4 — Hydrodynamics, Osmotic Pressure & Coupled Water Flux Loop (Hub 2: $J_w \leftrightarrow \text{CP} \leftrightarrow \Delta\pi$)

1. **Mass-transfer coefficient $k_{mt}$ `[LAW + EMP -> ML #4]`** *(Handbook #6, #75, #119, N4)*:
   - $Re = \frac{\rho u d_h}{\mu}$, $Sc = \frac{\mu}{\rho D_\infty}$.
   - **Condition (cell / module type):**
     - Cross-flow laminar flat sheet (Lévêque): $Sh = 1.85\,(Re\,Sc\,d_h / L)^{1/3}$
     - Spacer-filled / spiral-wound (Schock–Miquel): $Sh = 0.065\,Re^{0.875}\,Sc^{0.25}$
     - Dead-end stirred cell (Smith–Colton): $Sh = 0.23\,(\omega r_{\text{cell}}^2/\nu)^{0.567}\,Sc^{0.33}$
   - $k_{mt} = \gamma_k \cdot \frac{Sh \cdot D_\infty(T)}{d_h}$.
   - **`[EMP -> ML #4]`:** Bounded Sherwood prefactor multiplier $\gamma_k \in [0.2, 5.0]$ when cell hydrodynamics are unrecorded.
2. **Coupled water flux $J_w$ `[LAW]`** *(Handbook #19, #20, #26, #92, N1–N2)*:
   - **Condition:** If measured `flux_LMH` is provided, use $J_w = J_{w,\text{meas}}$ directly.
   - Otherwise run differentiable Picard fixed-point iteration:
     - **If $I > 5\text{ mol/m}^3$:** $\pi_b = \phi_{\text{osm}}(\sum_i c_i) R T$, $\pi_m = \pi_b\exp(J_w / k_{mt})$.
     - **Else:** $\Delta\pi = 0$.
     - $J_w = \max\!\big(0,\; A(T)\,[\Delta P - \sigma_{\text{salt}}(\pi_m - \pi_p)]\big)$.

---

## Stage 5 — Condition-Based Regime Router `[GATE / SOFT MIXTURE]`

Compute dimensionless routing variables: $\lambda = r_{\text{eff}}/r_p$, $\xi = \lambda_D/r_p$, $|\bar{z}|$, $z_{\text{rms}}$, $f_{\text{zw}}$, $\log D(\text{pH})$, $\tau = t_{\text{meas}}/t_{\text{bt}}$, $\kappa_{\text{mem}} \in \{\text{RO}, \text{tight-NF}, \text{loose-NF}\}$, `is_PFAS`.

| Route | Physical Condition | Active Stage 6 Chain |
|---|---|---|
| **`R0` Abstain** | Invalid identity, Tier `T3`, or severe OOD | Stops immediately — interval only |
| **`R1` Dense RO SD** | $\kappa_{\text{mem}} = \text{RO}$, $|\bar{z}| < 0.1$, $\lambda < 0.8$ | Chain 6A (Solution–Diffusion + LSER) |
| **`R2` Steric NF** | $\kappa_{\text{mem}} \in \text{NF}$, $|\bar{z}| < 0.1$ | Chain 6B (Dechadilok–Deen + PSD + Corrected SKK) |
| **`R3` Charged DSPM-DE** | $|\bar{z}| \ge 0.1$ and $\xi > 0.1$ | Chain 6B + 6C (Steric + Donnan + Born + Hindered ENP) |
| **`R4` Hydrophobic Sorption** | $|\bar{z}| < 0.3$, $\log D > 2.0$, $\tau < 5$ | Base (`R1`/`R2`) + Stage 8 transient sorption mass balance |
| **`R5` Zwitterion** | $f_{\text{zw}} > 0.5$ | Chain 6B + Born on $z_{\text{rms}}$ (no net-$z$ Donnan collapse) |
| **`R6` PFAS Surfactant** | `n_CF2 >= 3` | Chain 6C + PFAS orientation, head-group $\varepsilon^*$, CMC micelle guard, $\text{Ca}^{2+}$ bridging |
| **`R7` Sieve / Defect Floor** | $\lambda > 1.2$ after PSD | Membrane defect passage floor $P_{\text{def}}(\kappa_{\text{mem}})$ |

- Physical threshold centres are **fixed**; soft weights $w_k = \text{softmax}(g_k / T_{\text{route}})$ mix **intrinsic passages** $P_{\text{int}} = \sum_k w_k P_{\text{int},k}$ (conserves parallel flux; never mixes rejections).

---

## Stage 6 — Intrinsic Partitioning & Transport Equations

### 6A. Dense RO Solution–Diffusion (`R1`) *(Handbook #7, N22–N24)*
- **`[EMP -> ML #5A]` LSER partition $K_m$:**
  $$\log_{10} K_m = c + e E + s S + a A + b B + v V + \Delta_{\text{ML}}(\text{mem}, \theta_c, \log D)$$
- **`[EMP -> ML #5B]` Free-volume diffusivity $D_m$:**
  $$D_m = D_\infty(T)\exp\!\big(-\beta_{\text{fv}}V_{\text{mol}}^{2/3}\big)\exp(\Delta_{\text{ML}})$$
- **`[LAW]` Solute permeability & intrinsic passage:**
  $$B = \frac{D_m K_m}{\delta_m}, \qquad P_{\text{int},R1} = \frac{B}{J_w + B}, \qquad R_{\text{int},R1} = \frac{J_w}{J_w + B}$$

### 6B. Steric, Hindered Pore & Dual-Pathway NF Neutral Transport (`R2`, base of `R3/R5/R6`) *(Handbook #9–#11, N5–N7; extended M6/M8)*
- **`[LAW]` Ferry steric partition & Dechadilok–Deen hindrance:**
  $$\Phi_s(\lambda) = (1-\lambda)^2\;\;(\lambda < 1)$$
  $$H(\lambda) = 1 + \frac{9}{8}\lambda\ln\lambda - 1.56034\lambda + 0.528155\lambda^2 + 1.91521\lambda^3 - 2.81903\lambda^4 + 0.270788\lambda^5 + 1.10115\lambda^6 - 0.435933\lambda^7$$
  $$K_d(\lambda) = \frac{H(\lambda)}{\Phi_s(\lambda)}, \qquad K_c(\lambda) = \frac{1 + 3.867\lambda - 1.907\lambda^2 - 0.834\lambda^3}{1 + 1.867\lambda - 0.741\lambda^2}, \qquad \sigma(\lambda) = 1 - \Phi_s K_c$$
- **`[LAW]` Log-normal pore-size distribution quadrature (`N7`):**
  Flow-weighted integral over $r \sim \text{LogNormal}(r_p, \sigma^*)$ with Hagen–Poiseuille weight $J_v(r) \propto r^2$.
- **`[LAW]` Corrected Spiegler–Kedem (`ED-1` fixed):**
  $$P_s = \frac{\Phi_{\text{tot}} K_d D_\infty(T)}{\Delta x / \varepsilon}, \qquad F = \exp\!\left(-\frac{(1 - \sigma) J_w}{P_s}\right), \qquad P_{\text{pore}} = \frac{1 - \sigma}{1 - \sigma F}$$
- **`[LAW + EMP -> Z2]` Dual-Pathway NF Polyamide Matrix Solution–Diffusion Leakage (M6/M8):**
  Small neutral/amphiphilic organics permeate NF membranes via both water-filled pores ($P_{\text{pore}}$) and parallel polyamide matrix patches ($P_{\text{mat}} = \frac{B_{\text{NF}}}{J_w + B_{\text{NF}}}$, $B_{\text{NF}} \in [10^{-9.5}, 10^{-2.0}]\text{ m/s}$):
  $$P_{\text{int},R2} = 1 - (1 - P_{\text{pore}})\big(1 - f_{\text{mat}}\,P_{\text{mat}}\big), \qquad f_{\text{mat}} \in [0, 0.98]$$

### 6C. Asymmetric Electrostatic, Partial-Dehydration & Dielectric Pore Transport (`Z3` Co-Ion, `Z4` Counter-Ion, `Z5` Zwitterion, `Z6` PFAS) *(Handbook #4, #12, #34, N12–N16; extended M6–M8)*
- **`[LAW + EMP -> Z3/Z4]` Two-interface Donnan transport factor (feed + permeate interfaces):**
  - **Co-ion (`Z3`, $\bar{z} \cdot X_d > 0$):** exact feed-mouth exclusion $\Phi_D = \exp\!\left(-|\bar{z}|\operatorname{asinh}\!\left(\frac{|X_d|}{2I}\right)\right) \in (0, 1]$.
  - **Counter-ion (`Z4`, $\bar{z} \cdot X_d < 0$):** feed-mouth enrichment is opposed by the permeate-interface Donnan exit barrier and zero-current electroneutrality coupling, parameterized by zone-bounded $\beta_{\text{ci}} \in [0.05, 1.40]$ (`0.60` in pure textbook mode):
    $$\Phi_{D,\text{eff}} = 1 + \beta_{\text{ci}}\tanh\!\left(\tfrac{1}{2}\ln\Phi_D\right)$$
  - Smooth physical separation between co-ion (`Z3`) and counter-ion (`Z4`) closures uses $s_{\text{co}} = \sigma(\bar{z}X_d / 2.0)$.
- **`[EMP -> Z3/Z4]` Ion Partial Dehydration Closure (M7/M8):**
  Conditioned on Born hydration intensity $h_{\text{ion}} = z_{\text{rms}}^2 / \max(r_s/0.3\text{ nm}, 0.5)$ and bare-to-hydrated ratio $r_{\text{bare}}/r_s$, allowing weakly hydrated monovalent ions ($\text{NO}_3^-, \text{Na}^+, \text{Li}^+$) to contract $r_{\text{eff}}$ down to $0.42\times$ while strongly hydrated divalents ($\text{SO}_4^{2-}, \text{Mg}^{2+}$) retain intact hydration shells.
- **`[LAW + EMP -> Z3–Z6]` Born dielectric exclusion (using $z_{\text{rms}}$, zone-specific $\varepsilon^* \in [6, 78.0]$):**
  $$\Delta W_B = \frac{z_{\text{rms}}^2 e^2}{8\pi\varepsilon_0 r_s}\left(\frac{1}{\varepsilon_p} - \frac{1}{\varepsilon_b}\right), \qquad \Phi_B = \exp\!\left(-\frac{\Delta W_B}{k_B T}\right)$$
  Allowing $\varepsilon^* \to 78.0$ in wide loose-NF pores recovers bulk water ($\Phi_B \to 1$) cleanly.
- **`[LAW]` Image-force exclusion (`N16`, gated on $I < 10\text{ mol/m}^3$):** $\Phi_{\text{im}} = \exp(-\Delta W_{\text{im}} / k_B T)$.
- **`[LAW]` Combined partition & hindered ENP trace-limit transport (`N13`):**
  $$\Phi_{\text{tot}} = \Phi_s \cdot \Phi_{D,\text{eff}} \cdot \Phi_B \cdot \Phi_{\text{im}} \cdot \Phi_{\text{aff}}, \qquad Pe' = \frac{K_c J_w (\Delta x/\varepsilon)}{K_d D_\infty(T)}, \qquad R_{\text{int}} = 1 - \frac{K_c\Phi_{\text{tot}}}{1 - (1 - K_c\Phi_{\text{tot}})\exp(-Pe')}$$
- **`[LAW + EMP -> #5C]` Parallel Membrane Defect Floor (strictly membrane-only, invariant to solute):**
  $$P_{\text{int,eff}} = p_{\text{def}} + (1 - p_{\text{def}})\,P_{\text{int}}, \qquad p_{\text{def}} \in [4\times 10^{-4},\; 0.045]$$

---

## Stage 7 — Film-Theory Concentration Polarization (`R_int` $\to$ `R_obs`) `[LAW]`

*(Handbook #19, #48, N3 — fixes `ED-2`):*
$$R_{\text{int}} = 1 - \sum_k w_k P_{\text{int},k}, \qquad R_{\text{obs,ss}} = \frac{R_{\text{int}}\,\exp(-J_w / k_{mt})}{1 - R_{\text{int}}\big(1 - \exp(-J_w / k_{mt})\big)}$$

---

## Stage 8 — Transient Hydrophobic Sorption & Breakthrough (`R4`, Gated)

*Active only when $\log D(\text{pH}) > 2.0$, $t_{\text{meas}}$ is present, and $\tau = t_{\text{meas}}/t_{\text{bt}} < 5$:*
- **`[EMP -> ML #6]` Langmuir sorption affinity & capacity:**
  $$\log_{10} K_L = a_L\log D(\text{pH}) + b_L + \Delta_{\text{ML}}(\text{mem}, \theta_c), \qquad q_{\max} = q_{\max,0}\exp(\Delta_{\text{ML}})$$
- **`[LAW]` Breakthrough time & apparent rejection (`N26–N28`):**
  $$t_{\text{bt}} = \frac{q_{\max} m_{\text{mem}}}{J_w A_m c_f}, \qquad R_{\text{app}}(t) = 1 - (1 - R_{\text{obs,ss}})\left(1 - \exp\!\left(-\frac{t_{\text{meas}}}{t_{\text{bt}}}\right)\right)$$

---

## Stage 9 — Post-Physics Monotonic Calibration, Conformal Uncertainty & Full Physics Ledger

- **Optional Post-Physics Monotonic Removal Calibration (`zone_calibrator.py`, M6b/M6c):**
  - **`ZPS` (14 strictly positive zone permeance scalars):** $\operatorname{logit}(R_{\text{cal}}) = \sum_{z=1}^{7} w_z\big(\alpha_z \operatorname{logit}(R_{\text{final}}) + b_z\big)$ with $\alpha_z \in [0.45, 2.20]$ (strictly monotonic wrt $R_{\text{final}}$).
  - **`ZPC`:** adds a bounded `tanh` term on 3 dimensionless physical invariants $[\lambda, \log(I/10), \log D/3]$.
  - **5-Band (`20%`-wide) Monotone Spline:** strictly positive piecewise slopes across `[0–20%, 20–40%, 40–60%, 60–80%, 80–100%]`.
- Point prediction $R_{\text{pred}} = 100\cdot R_{\text{final}}\text{ [\%]}$ (or `None` when `R0` abstains).
- Per-zone (`Z1–Z7`) split conformal interval $[R_{\text{lo}}, R_{\text{hi}}]$ calibrated strictly on held-out ref-disjoint calibration folds.
- Complete per-row audit ledger containing every intermediate physical state variable, active route/zone weights, gate statuses (`ACTIVE_EXACT` / `INTERVAL_BOUNDED` / `ABSTAIN`), and exact bounded ML closure deltas.
