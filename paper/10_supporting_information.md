# Supporting information

## S1. Input checks, limits and defaults

**Identity.** Structures are read as canonical SMILES. Salt counter-ions and hydrates are removed and documented errors repaired. A reported molar mass $M$ must agree with the structure within the larger of 5 Da and 10%, or with one of its common salts. The check is skipped for the structures repaired by hand (Table S8).

**Admissible range.** The model returns no prediction for pH outside 0–14, temperature outside 273–353 K, molar mass outside 5–2,000 Da, ionic strength above 6 M, flux above $5\times10^{-3}$ m s$^{-1}$ or pressure above 15 MPa. These are computational limits. The range in which accuracy was tested is that of the datasets.

**Defaults.** Missing temperature is set to 298.15 K, ionic strength to 10 mol m$^{-3}$, divalent cations to zero and the feed concentration of the trace solute to $10^{-3}$ mol m$^{-3}$. A record with a flux but no pressure uses 10 bar for the pore radius. Missing cross-flow velocity takes the value in Table S1, and an unknown cell is treated as a flat channel, which applies to all primary observations. A missing contact angle is set to 55° and a missing zeta potential to −20 mV. The added aqueous records also use nominal pH 7, and nominal pressure and feed concentration where the source gives none.

**Diffusivity.** A reported value is tested in m² s$^{-1}$ and in cm² s$^{-1}$. The reading closer to the Hayduk and Laudie (1974) estimate, $D=1.326\times10^{-8}\mu^{-1.14}V_b^{-0.589}$ m² s$^{-1}$ with $\mu$ in cP and $V_b$ in cm³ mol$^{-1}$, is accepted if it lies within a factor of 1.75 and does not exceed $2.2\times10^{-9}$ m² s$^{-1}$. Otherwise the estimate itself is used. PFAS, inorganic ions and the CEC study always use estimated or tabulated values.

**Membranes outside the registry.** Such membranes receive the class values of Table S7 (last rows). If a molecular-weight cut-off $M_c$ is reported, the pore radius is $0.38(M_c/250)^{1/3}$ nm, limited to 0.24–0.75 nm and to 0.31 nm for RO. The added aqueous records report their own permeance and in part their own pore radius. A cut-off of 700 Da and a radius of 0.58 nm fill the gaps for the loose NF membranes of Zhang et al. (2025).

## S2. Transport relations not given in the main text

**Water properties.** With $T_0=298.15$ K, $\mu=8.90\times10^{-4}\exp[(16500/R_g)(1/T-1/T_0)]$ Pa s and $\varepsilon_b=78.36\exp[-0.00458(T-T_0)]$. Water permeance follows $A(T)=A_{25}\exp[k(1/T_0-1/T)]$, where $k$ for polyamide changes smoothly from 3020 K below 25 °C to 2640 K above it. The pairs are 2700 and 2400 K for sulfonated polyethersulfone, 2500 and 2200 K for cellulose acetate, and 2400 and 2100 K for regenerated cellulose.

**Entry radius.** With aspect ratio $\alpha$, $u=\operatorname{clip}[(\alpha-1.25)/1.25,0,1]$ and $w=0.35\,u^2(3-2u)$. For PFAS above one tenth of a nominal critical micelle concentration, $10^{4.5-0.45n_{\rm CF_2}}$ mol m$^{-3}$, the radius moves toward 1.5 times the tail length to represent aggregates.

**Dissociation.** For the step from charge $z_a$ to $z_a-1$,

$$
\mathrm{p}K_a'=\mathrm{p}K_a+\frac{\Delta H}{R_g\ln10}\left(\frac1T-\frac1{T_0}\right)+(2z_a-1)A_{\rm DH}\left(\frac{\sqrt{I_M}}{1+\sqrt{I_M}}-0.3I_M\right).
$$

The last term follows the form of Davies (1938) with the coefficient 0.3 in common use. Here $A_{\rm DH}$ is the Debye–Hückel constant (0.51 at 25 °C, corrected for temperature) and $I_M$ the ionic strength in mol L$^{-1}$, capped at 0.5. The term applies above 20 mM. $\Delta H$ is 45 kJ mol$^{-1}$ for basic groups and zero for acids. The type of each molecule (neutral, acid, base, diacid, dibasic, zwitterionic or uncharged ampholyte) follows from its functional groups. Molecules with a carboxylic, sulfonic or phosphonic acid and an aliphatic amine, amidine or guanidine count as zwitterions between their two $\mathrm{p}K_a$ values. Other ampholytes, such as sulfonamides, count as uncharged there. An amino acid listed with its acidic $\mathrm{p}K_a$ only is given 9.3 for the amine. Molecules classed as neutral stay uncharged, and inorganic ions and solutes without a $\mathrm{p}K_a$ use the reported charge. When $\log D$ is not measured, the ionized form is given $10^{-3}$ of the octanol partition of the neutral form.

**Membrane charge.** Let $a(p)$ be the fraction of carboxyl groups ionized (pK 4.2), $b(p)$ the fraction of amine groups protonated (pK 8.5) and $p_I$ the isoelectric point. Then

$$
X_d=X_*\operatorname{clip}\!\left[\frac{g(\mathrm{pH})}{\max\{|g(7)|,\,0.6\max[a(p_I),b(p_I)]\}},-1,1\right],\qquad g(p)=a(p_I)b(p)-b(p_I)a(p).
$$

Negative charge is multiplied by $1/(1+0.25c_d)$, with the divalent cation concentration $c_d$ in mol m$^{-3}$. A reported positive zeta potential is used directly.

**Osmotic pressure.** Above 5 mM, $\pi_b=0.93R_gT(2I-I_d)$ with $I_d=\min(I,3c_d)$. The reflection coefficient $\sigma_{\rm salt}$ is 0.92 for RO, 0.55 for tight NF and 0.25 for loose NF.

**Table S1.** Mass-transfer correlations between the Sherwood number $Sh=k_{\rm mt}l/D_\infty$, Reynolds number $Re$ and Schmidt number $Sc=\mu/(\rho D_\infty)$. The length $l$ is the hydraulic diameter $d_h$ of the channel or the radius of the stirred cell, and $L$ is the channel length. The transition for flat channels is a logistic weight centred at $Re=2100$.

| Cell | Correlation | Default geometry |
|---|---|---|
| Flat channel, laminar | $Sh=1.85(Re\,Sc\,d_h/L)^{1/3}$ | $d_h=1.5$ mm, $L=60$ mm, 0.50 m s$^{-1}$ |
| Flat channel, turbulent | $Sh=0.023Re^{0.8}Sc^{0.33}$ | as above |
| Spacer-filled channel | $Sh=0.065Re^{0.875}Sc^{0.25}$ | $d_h=1.0$ mm, 0.30 m s$^{-1}$ |
| Stirred cell | $Sh=0.23Re^{0.567}Sc^{0.33}$ | radius 25 mm, 300 rpm |

**Hindrance factors** (Dechadilok and Deen, 2006), evaluated at $v=\min(\lambda,0.949)$:

$$
\begin{aligned}
(1-v)^2K_d&=1+\tfrac98v\ln v-1.56034v+0.528155v^2+1.91521v^3-2.81903v^4\\&\quad+0.270788v^5+1.10115v^6-0.435933v^7,\\
K_c&=\frac{1+3.867v-1.907v^2-0.834v^3}{1+1.867v-0.741v^2}.
\end{aligned}
$$

**Image-charge factor.** With Bjerrum length $l_B$,

$$
\Phi_{\rm im}=\exp\!\left[S\!\left(\frac{10-I}{2}\right)\frac{0.5\,z_{\rm rms}^2l_B}{2r_p}\ln\!\left(1-e^{-r_p/\lambda_D}\right)\right].
$$

The logistic gate removes the term above about 20 mM. The expression assumes a wall that is much less polarizable than water.

**Partition and affinity.** With contact angle $\theta$ and $h=(\theta-55)/30$,

$$
\log_{10}K_m=\operatorname{clip}(-0.40+0.35E-0.65S-0.20A-1.35B+1.60V+0.20h,\,-3.5,\,3.5).
$$

If the Abraham descriptors are missing, $0.55\log D-0.60+0.15h$ replaces the sum. The affinity is $\Phi_{\rm aff}=\exp[\operatorname{clip}(0.25\log_{10}K_m,-0.8,0.8)]$ and $D_m=10^{-3}D_\infty\exp(-0.045V_b^{2/3})$.

**Sorption.** With $K_L=10^{0.65\log D-1.5}$ m³ mol$^{-1}$, capacity 0.02 mol kg$^{-1}$ and membrane mass 0.05 kg m$^{-2}$, the Langmuir uptake at the feed concentration $c_f$ is $q_{\rm eq}=0.02K_Lc_f/(1+K_Lc_f)$ and the breakthrough time is $t_b=0.05\,q_{\rm eq}/(J_wc_f)$. The passage is multiplied by $1-g\,e^{-t/t_b}$, where $g=S[(\log D-2)/0.4]\,S[(0.30-|\bar z|)/0.08]$.

**Table S2.** Route scores. The weight of a route is $e^{\rm score/0.5}$ divided by the sum of this quantity over all eligible routes. Here $f_{\rm zw}=\alpha_{\rm zw}$ is the zwitterionic fraction, $n=S[(0.10-|\bar z|)/0.04]$, $c=1-n$, $x=S[(0.80-\lambda)/0.12]$, $y=S[(\lambda-1.20)/0.15]$, $z=S[(f_{\rm zw}-0.50)/0.08]$ and $q=S[(\lambda_D/r_p-0.10)/0.05]$.

| Route | Score | Eligible when |
|---|---|---|
| R1 | $2.6\,n\,x$ | RO, not PFAS, $\lvert\bar z\rvert<0.30$ |
| R2 | $2.4\,n(1-z)(1-y)$ on NF; $0.7(1-x)$ times this on RO | not PFAS; $\lvert\bar z\rvert<0.30$ or $f_{\rm zw}<0.50$ |
| R3 | $2.8\,c(0.4+0.6q)$ | not PFAS, $\lvert\bar z\rvert\ge0.02$ |
| R4 | $3.2\,z$ | not PFAS, $f_{\rm zw}\ge0.05$ |
| R5 | 4 | PFAS |
| R6 | $2.8\,y\,n$ | not PFAS, $\lvert\bar z\rvert<0.30$, $\lambda>0.90$ |

**Polymer path in R2.** The passage is $P=1-(1-\bar P)(1-fP_{\rm m})$ with $P_{\rm m}=B/(J_w+B)$. In the unfitted model $B=2.5\times10^{-6}$ m s$^{-1}$ and $f=0.96\,S(-2)=0.11$. The learned coordinate $d$ multiplies $B$ by $e^{d}$ and changes the share to $f=0.96\,S(-2+0.9d)$, which ranges from 0.007 to 0.68.

**Table S3.** Constants of the unfitted model that are assumed or carry a wide range in the literature. "Assumed" means that we chose the value without a primary source for these membranes. Section 6.1 and Figure 10 give the effect of changing them.

| Quantity | Value | Origin |
|---|---|---|
| Wall permittivity $\varepsilon^*$ | 31 | Bowen and Welfoot (2002a), for one membrane |
| Thickness of the ordered water layer | 0.28 nm | Bowen and Welfoot (2002a) |
| Upper limit of the membrane charge | 300 mol m$^{-3}$ | assumed |
| $\mathrm{p}K$ of carboxyl and amine groups | 4.2, 8.5 | assumed |
| Binding constant of divalent cations | 0.25 m³ mol$^{-1}$ | assumed |
| Counter-ion factor $\beta$ | 0.6; 0.5 for PFAS | assumed |
| Image coefficient and salinity gate | 0.5; 10 ± 2 mM | assumed |
| Defect passage, RO and NF | 0.4% and 1.5% | assumed |
| Modulus of pore narrowing, RO, tight NF, loose NF | 80, 35, 15 MPa | assumed |
| Reflection coefficient of the background salt | 0.92, 0.55, 0.25 | assumed |
| Coefficients of $K_m$, wall affinity and $D_m$ | equations above | assumed; signs from Abraham-type relations |
| Polymer path in NF, $B$ and $f$ | $2.5\times10^{-6}$ m s$^{-1}$; 0.11 | assumed |
| Sorption constants | paragraph above | assumed |
| Route thresholds and scores | Table S2 | assumed |

## S3. Feed and hydraulic calculations

Figures S1 and S2 show the intermediate quantities of Stages 1 to 4 for stated inputs.

![Temperature, speciation and screening calculations](figures_v3/fig_feed_state.png)

**Figure S1.** Feed-state calculations. (a) Diffusivity and Stokes radius against temperature. (b) Ionized fraction of an acid with $\mathrm{p}K_a$ 4.5. (c) Charge descriptors of an ampholyte with $\mathrm{p}K_a$ 3 and 9. (d) Debye length.

![Compaction, membrane charge, water flux and osmotic polarization](figures_v3/fig_membrane_hydraulics.png)

**Figure S2.** Membrane and hydraulic calculations. (a) Relative pore radius under pressure. (b) Fixed charge for $r_p=0.42$ nm, zeta potential −20 mV and isoelectric point 4. (c, d) Water flux and wall osmotic pressure for a tight NF membrane ($A_{25}=5$ L m$^{-2}$ h$^{-1}$ bar$^{-1}$) in 75 mM of a 1:1 salt. At 14 bar, polarization lowers the flux from 60.5 to 48.5 L m$^{-2}$ h$^{-1}$ at 0.15 m s$^{-1}$ and to 52.7 at 0.50 m s$^{-1}$.

## S4. Learning procedure

**Table S4.** Coordinates in implementation order with limits and allowances.

| Name in code | Parameter | $L_j$ | $a_{ij}$ when active |
|---|---|---:|---:|
| `d_log_rp` | Pore radius | 0.42 | 0.35 |
| `d_log_sigma` | Pore-size spread | 0.35 | 0.30 |
| `d_log_p_defect` | Defect passage | 1.10 | 0.40 |
| `d_log_rsol_nf` | Size, neutral and zwitterionic | 0.65 | 0.78 |
| `d_log_rsol_ion` | Size, charged | 1.05 | 0.98 |
| `d_log_rsol_pfas` | Size, PFAS | 0.65 | 0.75 |
| `d_log_chg_co` | Charge scale, repelled solutes | 1.55 | 0.85 |
| `d_log_chg_ci` | Charge scale, attracted solutes | 1.55 | 0.85 |
| `d_log_beta_ci` | Counter-ion factor | 1.40 | 0.85 |
| `d_log_eps_ion` | Wall permittivity, charged and zwitterionic | 0.92 | 0.88 |
| `d_log_chg_pfas` | Charge scale, PFAS | 1.55 | 0.80 |
| `d_log_eps_pfas` | Wall permittivity, PFAS | 0.92 | 0.80 |
| `d_log10_km` | RO partition coefficient | 2.00 | 0.88 |
| `d_log_dm` | RO diffusivity | 2.00 | 0.82 |
| `d_log_phi_nf` | Affinity, neutral | 1.80 | 0.85 |
| `d_log_phi_ion` | Affinity, charged | 1.80 | 0.88 |
| `d_log_phi_pfas` | Affinity, PFAS | 1.80 | 0.80 |
| `d_log_b_nf` | Polymer path in NF | 4.20 | 1.00 |
| `d_log_gamma_k` | Mass-transfer coefficient | 0.90 | 0.45 |

**Active coordinates.** A solute counts as charged when $|\bar z|\ge0.10$. The coordinates for repelled or attracted solutes are active when $\bar zX_d$ is positive or negative, and the wall permittivity also when the zwitterionic fraction exceeds 0.3. The error $e_i$ is limited to ±95 points.

**Membrane offsets** apply to pore radius, defect passage, neutral affinity and the polymer path. They are limited to $0.45L_j$. The number $n$ in the shrinkage factor counts all fitting rows of the membrane.

**Row weights.** The weights $n_b^{-\gamma}$ are scaled to a mean of one and limited to 0.25–5.5.

**Support factor.** For nine descriptors with training percentiles $l_f$ and $h_f$, let $D_i$ be the mean distance outside $[l_f,h_f]$ in units of $h_f-l_f$, and $m_i$ the missing share of six optional inputs. Then $G_i=\operatorname{clip}[(1-0.18m_i)e^{-0.55D_i},0.20,1]$.

**Descriptors.** Table 3 has four groups, and each has its own descriptors.

- *Membrane:* registry pore radius, spread, cut-off, permeance, thickness, isoelectric point, contact angle, roughness, membrane class and material.
- *Solute size:* molar mass, volume, Stokes, entry and bare-ion radii, $r_e/r_p$, mean and root-mean-square charge, zwitterion fraction, asphericity, polar surface area, $\log K_{\rm ow}$, $\log D$, Abraham descriptors, PFAS chain length and head group, acid–base type, and the pore radius, cut-off, permeance, class and material of the membrane.
- *Electrostatics:* the radii and charge descriptors, molar mass, polar surface area, $\log K_{\rm ow}$, PFAS and acid–base descriptors, the membrane descriptors except spread, thickness and roughness, zeta potential, reported charge density, divalent cations and dissolved organic carbon.
- *Transport:* all solute descriptors, all membrane descriptors, zeta potential, pressure, flux, cross-flow velocity, temperature, cell type, divalent cations, dissolved organic carbon and feed concentration.

Missing values carry an indicator. A mean charge within 0.06 of a whole number is rounded to it, and for solutes that are at least 94% ionized $\log D$ is replaced by $\log K_{\rm ow}-2.5$. Both prevent the trees from splitting on differences without physical meaning. Where no flux was measured, the transport group uses the computed flux, which depends weakly on ionic strength.

**Tree settings.** Extra Trees: 200 trees, minimum leaf 4, 75% of features per split. XGBoost: 160 trees, depth 5, learning rate 0.06, row and column sampling 0.8, minimum child weight 5, L1 and L2 penalties of 0.5 and 3. Step sizes tried are 0.15, 0.35, 0.65, 1.00 and 1.30, and overall strengths 0.60, 0.80, 1.00 and 1.15. The two tree models draw different inner validation groups. Each step size is tried with and without the update of the membrane coordinates. Without an inner validation set (fewer than 60 rows or three groups) the step size is 0.65; this did not occur in the tests reported here.

**PFAS on NF membranes.** With at least 40 such rows in the fitting set, the four PFAS coordinates have a separate regressor on the transport descriptors. Its row weights use $\gamma\le0.10$. Its step size is chosen on the PFAS rows of the validation set with a band-error weight of 0.08, provided there are at least 12, and a step of zero ends its updates. Its overall strength is chosen from 0.50, 0.75, 1.00 and 1.20.

**Mechanism masks** act on the training targets. The trees may still predict a small value for an inapplicable coordinate, which usually has no effect because the corresponding route has negligible weight.

## S5. Comparator settings

The direct regressors, additive trees and additive network share 86 features: 41 numerical descriptors of solute, membrane and operation (skewed ones on a logarithmic scale), the ratio $r_s/r_p$, the difference between pH and isoelectric point, two class flags, 28 category indicators and 13 availability flags. Missing values are replaced by training medians.

**Table S5.** Comparator settings. Predictions are limited to 0–100%.

| Model | Settings |
|---|---|
| XGBoost | 220 trees, depth 4, learning rate 0.05, row and column sampling 0.8, L2 and L1 penalties of 2 and 0.5 |
| Band-weighted XGBoost | Same, with row weights at $\gamma=0.50$ |
| Random forest | 200 trees, depth 12, minimum leaf 3 |
| Tuned XGBoost | 300 trees; depth 3 or 6, learning rate 0.03 or 0.08 and minimum child weight 1 or 8 chosen by inner cross-validation |
| Tuned random forest | 120 trees; minimum leaf 2, 5 or 12 and feature share 0.33 or 1 chosen by inner cross-validation |
| Neural network | Layers of 48 and 24 units, dropout 0.15, 180 epochs, smooth absolute loss, early stopping on 15% of training rows |
| Additive network | Same network with the unfitted prediction as an extra input, trained on the error of the unfitted model |
| Additive trees | Extra Trees and XGBoost as in Section S4, averaged, with the unfitted prediction as an extra input, trained once on the error of the unfitted model, $\gamma$ = 0.45 or 0 |
| Matched additive | The HeatDraft procedure of Section S4 with one learned shift of the rejection in place of the 19 coordinates; the descriptors of all four groups and the unfitted prediction as inputs; no membrane offsets |

Inner cross-validation uses three folds that keep whole membranes, publications or molecules together, matching the outer test. The other settings were fixed in advance and are the same in every split. The direct regressors keep all valid training rows. HeatDraft and the additive models that start from its predictions give no weight to rows on which the transport model returns none (310 of 4,606 in the base pool), except the additive network.

## S6. Prediction intervals

For each of the five seeds, a separate HeatDraft model was fitted after withholding about 18% of publications in each source. The half-width $q$ is the residual of rank $\lceil0.8(n+1)\rceil$ among the $n$ calibration residuals of the same transport class, or the pooled value when that is larger and the class has fewer than 15 residuals. The split was made source by source, so a publication cited differently in two sources can contribute to both fitting and calibration. Coverage is exact only if calibration and test cases are exchangeable, which new studies are not (Barber et al., 2023).

![Coverage of nominal 80% intervals and single-input sweeps](figures_v3/s1_intervals_sweeps.png)

**Figure S3.** (a) Share of held-out observations inside nominal 80% intervals (dashed line: target). (b–d) Fitted model for bromoacetic acid on NF270 when one input varies. Dark: base pool. Light: expanded pool. Lines are means of five fits and shaded bands their range.

**Table S6.** Intervals and band counts on the withheld sources. Coverage is the mean of five fits with the range in brackets, followed by the mean half-width in percentage points.

<!--TS6-->

| Source | <20% | 20–40% | 40–60% | 60–80% | 80–100% | Coverage, base (half-width) | Coverage, expanded (half-width) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ions | 27 | 27 | 40 | 63 | 196 | 75% (67–80); 25 | 71% (67–76); 20 |
| PFAS | 0 | 3 | 37 | 64 | 541 | 66% (52–77); 14 | 59% (52–62); 13 |
| CECs | 0 | 1 | 14 | 18 | 81 | 79% (68–86); 25 | 75% (65–83); 24 |

<!--/TS6-->

Half-widths differed between transport classes. A class with fewer than four calibration rows receives an interval that covers the whole range. This happened in two fits for neutral solutes in RO and in two for zwitterions. For the other classes the mean over the five fits, with the base pool, ranged from 14 pp for PFAS to 37 pp for neutral solutes on NF membranes.

## S7. Membrane registry

<!--TS7-->

**Table S7.** Registry of commercial membranes: number of primary observations $n$, permeance $A_{25}$ (L m$^{-2}$ h$^{-1}$ bar$^{-1}$), cut-off $M_c$ (Da), pore radius (nm), spread $\sigma^*$, isoelectric point and layer thickness (nm). Sources: W, compilation of Wang et al. (2024); J, compilation of Jeong et al. (2023). Superscripts mark the values taken from them. All other values are nominal ones from data sheets or typical of the class, and no individual source is recorded for them.

| Membrane | Class | $n$ | $A_{25}$ | $M_c$ | $r_{p,0}$ | $\sigma^*$ | IEP | $\delta_m$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| NF270 | loose NF | 277 | 15.2$^{W}$ | 330 | 0.42$^{W}$ | 1.30 | 3.0$^{J}$ | 40 |
| NF200 | tight NF | 69 | 5$^{W}$ | 200$^{W}$ | 0.35 | 1.28 | 3.4 | 50 |
| NF70 | tight NF | 16 | 11$^{W}$ | 180 | 0.36 | 1.30 | 3.5$^{J}$ | 80 |
| NF | loose NF | 41 | 7.54$^{W}$ | 305 | 0.43$^{W}$ | 1.30 | 2.8$^{J}$ | 50 |
| NTR7450 | loose NF | 40 | 9.75$^{W}$ | 310 | 0.48 | 1.35 | 2.0 | 60 |
| TFC-SR2 | loose NF | 25 | 7.5$^{W}$ | 460 | 0.52$^{W}$ | 1.35 | 3.2 | 45 |
| Desal5DL | tight NF | 18 | 6.5 | 260 | 0.39 | 1.28 | 3.9$^{J}$ | 55 |
| DK | tight NF | 13 | 5.5 | 250 | 0.38 | 1.28 | 3.5$^{J}$ | 55 |
| DuracidNF | tight NF | 0 | 2.2 | 155$^{J}$ | 0.34 | 1.25 | 2.0$^{J}$ | 60 |
| HL | tight NF | 57 | 9.5 | 190 | 0.39 | 1.28 | 3.5$^{J}$ | 50 |
| UTC60 | tight NF | 38 | 9.5 | 150 | 0.37 | 1.28 | 3.6 | 55 |
| UTC20 | tight NF | 7 | 10 | 180 | 0.38 | 1.28 | 3.5 | 50 |
| ESNA | tight NF | 6 | 6.5 | 250 | 0.36 | 1.26 | 3.1$^{J}$ | 90 |
| DF30 | loose NF | 4 | 7.56$^{W}$ | 400 | 0.43$^{W}$ | 1.32 | 3.0 | 45 |
| LC2 | loose NF | 7 | 10 | 437 | 0.48 | 1.35 | 3.5 | 50 |
| SR3 | tight NF | 7 | 2.1$^{W}$ | 165 | 0.38$^{W}$ | 1.26 | 3.3 | 55 |
| VNF1 | tight NF | 9 | 10.37$^{W}$ | 250 | 0.44 | 1.28 | 5.0$^{J}$ | 50 |
| VNF2 | tight NF | 9 | 5.5 | 150 | 0.34 | 1.25 | 3.8 | 90 |
| Crosslinked RC | loose NF | 2 | 8 | 300 | 0.45 | 1.35 | 3.5 | 60 |
| PIP | tight NF | 2 | 9 | 250 | 0.39 | 1.28 | 3.3 | 50 |
| PIP-TMC-AMIB | loose NF | 1 | 12 | 445 | 0.48 | 1.35 | 3.3 | 45 |
| NF90 | tight NF | 264 | 8.48$^{W}$ | 180 | 0.34$^{W}$ | 1.24 | 4.1$^{J}$ | 150 |
| TS80 | tight NF | 71 | 4.5$^{W}$ | 200 | 0.42$^{W}$ | 1.25 | 3.9 | 130 |
| NE90 | tight NF | 10 | 9.04$^{W}$ | 220 | 0.38 | 1.25 | 3.0$^{J}$ | 130 |
| NE70 | loose NF | 0 | 9 | 350 | 0.42 | 1.30 | 3.4 | 55 |
| TS40 | loose NF | 0 | 8.5 | 300 | 0.40 | 1.30 | 3.3 | 55 |
| XLE | RO | 168 | 5.5 | 100 | 0.29 | 1.20 | 3.2$^{J}$ | 160 |
| LE440 | RO | 39 | 4.8 | 100 | 0.28 | 1.20 | 3.5 | 170 |
| BW30 | RO | 60 | 3.2 | 100 | 0.27 | 1.18 | 5.0$^{J}$ | 180 |
| SW30 | RO | 0 | 1.2 | 100 | 0.24 | 1.15 | 3.5 | 230 |
| SW30XLE | RO | 31 | 1.4 | 100 | 0.24 | 1.15 | 3.0$^{J}$ | 220 |
| SW30HR | RO | 0 | 1.1 | 100 | 0.23 | 1.15 | 4.0$^{J}$ | 240 |
| SWC1 | RO | 28 | 1.6 | 100 | 0.25 | 1.16 | 3.1$^{J}$ | 210 |
| ESPA1 | RO | 30 | 3.1$^{W}$ | 200 | 0.30 | 1.22 | 3.0$^{J}$ | 150 |
| ESPA2 | RO | 0 | 4.5 | 150 | 0.29 | 1.20 | 3.0 | 160 |
| ESPA3 | RO | 2 | 6 | 100 | 0.30 | 1.22 | 3.0 | 150 |
| CPA2 | RO | 0 | 2.7 | 100 | 0.27 | 1.18 | 4.0 | 185 |
| CPA3 | RO | 28 | 3 | 100 | 0.27 | 1.18 | 4.1 | 180 |
| LFC1 | RO | 35 | 3.5 | 100 | 0.28 | 1.18 | 3.1$^{J}$ | 180 |
| LFC3 | RO | 0 | 3.1 | 100 | 0.27 | 1.18 | 3.8 | 190 |
| UTC70 | RO | 27 | 3 | 65 | 0.26 | 1.18 | 3.2$^{J}$ | 180 |
| X20 | RO | 20 | 2.5$^{W}$ | 200 | 0.28 | 1.20 | 4.0 | 170 |
| ES20 | RO | 10 | 4.5 | 150 | 0.29 | 1.20 | 2.7$^{J}$ | 160 |
| RE-BLR | RO | 9 | 3.21$^{W}$ | 100 | 0.28 | 1.18 | 4.0 | 170 |
| AK | RO | 7 | 5 | 150 | 0.29 | 1.20 | 2.1$^{J}$ | 160 |
| SB50 | RO | 11 | 2.8 | 152 | 0.30 | 1.22 | 3.1$^{J}$ | 200 |
| CK | RO | 3 | 2 | 225 | 0.30 | 1.22 | 3.5 | 220 |
| *not listed* | RO | – | 3.5 | 100 | 0.28 | 1.18 | 4.0 | 175 |
| *not listed* | tight NF | – | 6.5 | 200 | 0.36 | 1.26 | 3.8 | 90 |
| *not listed* | loose NF | – | 11 | 350 | 0.43 | 1.32 | 3.2 | 50 |

<!--/TS7-->

## S8. Corrections to the source data

**Table S8.** Errors found in the source files and their treatment.

| Source | Problem | Rows | Treatment |
|---|---|---:|---|
| Primary | Diffusivities under one heading in m² s$^{-1}$ and cm² s$^{-1}$ | 817 and 538 | Unit decided by comparison with the Hayduk–Laudie estimate (Section S1) |
| Primary | Tabulated pore and Stokes radii are power laws of cut-off and molar mass on inconsistent scales; solute larger than pore | 77.5% of rows | Registry radii; Stokes radius recomputed from diffusivity |
| Primary | Structures that disagree with the reported molar mass (for example PFOS without fluorine) | 11 compounds | Structure repaired from the compound name, or row excluded |
| Wang et al. | Perfluorinated acids written without fluorine; the molar mass has the same error | 102 | Structures repaired |
| Wang et al. | Wrong structures of antipyrine, diphenylaminosulfonic acid and N-nitrosomethylethylamine | 17 | Structures repaired |
| Wang et al. and Tomsovic et al. | Two publications cited by title in one and by author in the other | 45 | Removed from the training pool |
| Tomsovic et al. | Test measurement repeated in another paper | 17 | Removed from the training pool |
| Šurlan et al. | Malathion and carbofuran at pH 10 coded as 0% rejection, not detected in either stream | 6 | Left out |
| Šurlan et al. | Feed concentration of 0.3 under the heading ng/L; the article states 300 ng/L | 120 | Read as µg/L |

## S9. Additional results

<!--TS9-->

**Table S9.** MAE of HeatDraft (γ = 0.45) minus that of each comparator (pp), with 95% intervals. First interval: the withheld units are resampled (membranes, publications or molecules). Second interval: publications, membranes and molecules are resampled together. Negative values favour HeatDraft.

| Comparator | New membranes | New studies | New molecules |
|---|---:|---:|---:|
| Unfitted model | −0.5 (−2.4 to +1.5; −4.0 to +2.8) | −0.8 (−1.7 to +0.1; −3.1 to +1.2) | −2.0 (−3.2 to −0.9; −5.4 to +0.8) |
| Matched additive | −0.3 (−1.3 to +0.4; −2.7 to +1.7) | +0.6 (−0.2 to +1.6; −1.2 to +2.6) | +1.6 (+0.9 to +2.5; −0.3 to +4.1) |
| Additive trees, γ = 0.45 | −1.6 (−3.4 to −0.1; −5.7 to +1.4) | −0.5 (−1.9 to +1.2; −3.2 to +2.2) | +1.2 (+0.3 to +2.1; −0.7 to +3.6) |
| Additive trees, γ = 0 | −1.2 (−2.9 to +0.1; −5.2 to +1.6) | 0.0 (−1.3 to +1.5; −2.5 to +2.5) | +1.4 (+0.5 to +2.3; −0.4 to +3.7) |
| Additive network | −0.3 (−2.1 to +1.1; −3.3 to +2.5) | −0.7 (−1.7 to +0.5; −3.1 to +1.6) | −0.1 (−0.9 to +0.6; −1.9 to +1.8) |
| XGBoost | −1.3 (−4.4 to +0.7; −6.7 to +2.7) | −1.3 (−2.7 to +0.4; −4.2 to +1.9) | +1.1 (0.0 to +2.3; −1.6 to +4.2) |
| Band-weighted XGBoost | −1.4 (−4.7 to +0.9; −6.6 to +2.5) | −2.0 (−3.7 to −0.1; −5.3 to +1.4) | +0.8 (−0.1 to +1.9; −1.5 to +3.8) |
| Tuned XGBoost | −1.4 (−4.0 to +0.3; −6.2 to +2.2) | −1.2 (−2.6 to +0.5; −4.0 to +1.9) | +1.4 (+0.2 to +2.5; −1.4 to +4.4) |
| Random forest | −1.4 (−3.6 to −0.1; −5.4 to +1.8) | −1.3 (−2.8 to +0.5; −4.3 to +2.1) | +0.3 (−0.8 to +1.2; −2.4 to +2.8) |
| Tuned random forest | −1.4 (−3.3 to 0.0; −5.3 to +1.8) | −1.3 (−2.7 to +0.4; −4.2 to +1.9) | +0.3 (−0.7 to +1.4; −2.3 to +2.9) |

<!--/TS9-->

<!--TS10-->

**Table S10.** MAE on new studies by membrane class and solute type (pp). Charged means a mean charge of at least 0.1.

| Membrane | Solute | $n$ | Unfitted model | HeatDraft | Bias of HeatDraft | Matched additive | XGBoost |
|---|---|---:|---:|---:|---:|---:|---:|
| RO | neutral | 295 | 12.7 | 12.1 | −1.1 | 12.0 | 13.8 |
| RO | charged | 181 | 6.1 | 5.5 | +4.5 | 6.6 | 9.1 |
| RO | PFAS | 32 | 1.1 | 1.1 | +0.6 | 1.7 | 6.4 |
| tight NF | neutral | 283 | 20.5 | 18.3 | −0.4 | 17.3 | 17.3 |
| tight NF | charged | 295 | 13.7 | 13.9 | +4.8 | 13.0 | 14.9 |
| tight NF | PFAS | 18 | 8.0 | 8.7 | −0.1 | 7.4 | 10.7 |
| loose NF | neutral | 143 | 21.7 | 21.0 | −0.5 | 21.0 | 23.3 |
| loose NF | charged | 171 | 19.7 | 18.1 | +0.6 | 15.5 | 17.2 |
| loose NF | PFAS | 83 | 6.3 | 7.6 | −5.6 | 6.5 | 11.9 |

<!--/TS10-->

## S10. Earlier versions

Table S11 lists the stages of development. The first five used different test sets, so their errors cannot be compared with later rows or with each other.

**Table S11.** Stages of development. Errors are MAE in percentage points on held-out data, recomputed from stored predictions where these exist.

| Stage | How learning entered | Evidence | What it changed |
|---|---|---|---|
| Regression on workbook columns | Rejection predicted directly; model selected by its fit above 90% rejection | Random split, 301 rows: MAE 14.6 overall, 28.2 below 90% rejection; 57% of the latter predicted above 90% | Report errors by rejection band; split by group |
| First transport engine | None | 1,501 rows, partly used for calibration: 13.9. Refitted coefficients on 277 rows from new studies: 30.4, against 19.0 for a constant | Global refitting does not transfer |
| Additive residual on that engine | Correction added to the output | 158 rows, new molecules: engine 29.3, hybrid 12.8, after a data-cleaning step that had used the observed values | The engine had saturated near 100%, which the correction masked |
| The same hybrid on PFAS | None (transfer) | 2,170 rows: hybrid 10.6, constant median 8.9 | Always compare with a constant |
| Simplified transport graph with bounded parameters | Trees adjust 13 parameters | 369 rows, new molecules: 12.3; additive version 12.7 | Similar error with every correction traceable, but worse below 80% rejection |
| Rebuilt transport model (Section 2) | Global refit, then neural networks that set parameters | Figure 9 | Tighter limits and tree models |
| This paper | Trees on sensitivity targets | Section 6 | – |

**A saturated physical model.** Section 5 describes the failure of the first engine. In the 34 worst cases the median steric factor was $6\times10^{-4}$, and raising the polymer permeability tenfold changed the predictions by less than $10^{-6}$ pp on average. An attribution of the predicted rejection in these cases gave the steric factor 66 points on average, and dehydration, dielectric and Donnan terms together 6. The additive correction then acted as an ordinary regression around a constant.

**Errors in equations and inputs.** The audit that preceded the rebuild found a wrong exponent in the Spiegler–Kedem equation. At $\sigma=0.95$ and $J/P_s=1$ it returned a rejection of 0.92 where the correct value is 0.48. The conversion from intrinsic to apparent rejection was missing, and ionic strength had been taken from the trace solute concentration. A separate numerical solution of the extended Nernst–Planck equations for NaCl, without dielectric exclusion, was then compared with 67 published measurements. It underpredicted rejection by 42 to 58 points for pore lengths fixed in advance. Choosing the best length after seeing the data left an error of 23 points, still above the 15 points of a constant. Donnan and steric terms with literature parameters were therefore insufficient for salts, although that test cannot say which missing term was responsible.

## S11. Files and reproduction

The primary workbook is `data/Nature paper.xlsx` (SHA-256 `26366f0a…56da749`). The benchmark of Section 6 is run by `heatdraft/training/run_m10_final.py`, which stores every prediction in `runs/m10_final/`. `paper/analysis.py`, `paper/sensitivity.py`, `paper/pfas_failure.py`, `paper/no_validation.py` and `paper/make_tables.py` compute the statistics and tables from these files. `paper/figures.py` and `paper/fig3d_geometry.py` draw the figures, and `paper/build_paper.py` builds this document. The 3D figures are ray-marched from the stated radii and from molecular conformers by `paper/render3d.py`. The usage of each script is given at its head.
