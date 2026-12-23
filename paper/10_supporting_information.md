# Supporting information

## S1. Input checks, limits and defaults

**Identity.** Structures are read as canonical SMILES. Salt counter-ions and hydrates are removed and documented errors repaired. A reported molar mass $M$ must agree with the structure within the larger of 5 Da and 10%.

**Admissible range.** The model returns no prediction for pH outside 0–14, temperature outside 273–353 K, molar mass outside 5–2,000 Da, ionic strength above 6 M, flux above $5\times10^{-3}$ m s$^{-1}$ or pressure above 15 MPa. These are computational limits. The range in which accuracy was tested is that of the datasets.

**Defaults.** Missing temperature is set to 298.15 K, ionic strength to 10 mol m$^{-3}$ and divalent cations to zero. Missing cross-flow velocity takes the value in Table S1. A missing contact angle is set to 55° and a missing zeta potential to −20 mV. The added aqueous records also use nominal pH 7, and nominal pressure and feed concentration where the source gives none.

**Diffusivity.** A reported value is tested in m² s$^{-1}$ and in cm² s$^{-1}$. The reading closer to the Hayduk and Laudie (1974) estimate, $D=1.326\times10^{-8}\mu^{-1.14}V_b^{-0.589}$ m² s$^{-1}$ with $\mu$ in cP and $V_b$ in cm³ mol$^{-1}$, is accepted if it lies within a factor of 1.75. Otherwise the estimate itself is used.

## S2. Transport relations not given in the main text

**Water properties.** With $T_0=298.15$ K, $\mu=8.90\times10^{-4}\exp[(16500/R_g)(1/T-1/T_0)]$ Pa s and $\varepsilon_b=78.36\exp[-0.00458(T-T_0)]$. Water permeance follows $A(T)=A_{25}\exp[k(1/T_0-1/T)]$, where $k$ for polyamide changes smoothly from 3020 K below 25 °C to 2640 K above it.

**Entry radius.** With aspect ratio $\alpha$, $u=\operatorname{clip}[(\alpha-1.25)/1.25,0,1]$ and $w=0.35\,u^2(3-2u)$. For PFAS above one tenth of a nominal critical micelle concentration, $10^{4.5-0.45n_{\rm CF_2}}$ mol m$^{-3}$, the radius moves toward 1.5 times the tail length to represent aggregates.

**Dissociation.** For the step from charge $z_a$ to $z_a-1$,

$$
\mathrm{p}K_a'=\mathrm{p}K_a+\frac{\Delta H}{R_g\ln10}\left(\frac1T-\frac1{T_0}\right)+(2z_a-1)A_{\rm DH}\left(\frac{\sqrt{I_M}}{1+\sqrt{I_M}}-0.3I_M\right).
$$

The last term follows the form of Davies (1938) with the coefficient 0.3 in common use. Here $A_{\rm DH}$ is the Debye–Hückel constant (0.51 at 25 °C, corrected for temperature) and $I_M$ the ionic strength in mol L$^{-1}$, capped at 0.5. The term applies above 20 mM. $\Delta H$ is 45 kJ mol$^{-1}$ for basic groups and zero for acids. When $\log D$ is not measured, the ionized form is given $10^{-3}$ of the octanol partition of the neutral form.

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
| R5 | $3.2\,z$ | not PFAS, $f_{\rm zw}\ge0.05$ |
| R6 | 4 | PFAS |
| R7 | $2.8\,y\,n$ | not PFAS, $\lvert\bar z\rvert<0.30$, $\lambda>0.90$ |

**Table S3.** Baseline values of the closures.

| Quantity | Reference model | Fitted model at zero coordinates |
|---|---|---|
| Pore radius, spread, thickness, permeance, isoelectric point | registry | registry |
| Wall permittivity $\varepsilon^*$ | 31 | 31 |
| Counter-ion factor $\beta$ | 0.6 | 0.6; 0.5 for PFAS |
| Image coefficient | 0.5 | 0.5 |
| Defect passage, RO / NF | 0.006 / 0.025 | 0.004 / 0.015 |
| Polymer path in R2 | none | $P=1-(1-\bar P)(1-fP_{\rm m})$, $P_{\rm m}=B/(J_w+B)$, $B=2.5\times10^{-6}$ m s$^{-1}$, $f=0.11$ |
| Mass-transfer multiplier | 1 | 1 |

**Differences between the reference and the fitted model.** With all coordinates at zero, the fitted model is close to the reference model but not identical. It adds the polymer path in R2 (weight 0.11), uses the lower defect passages of Table S3, and evaluates Born energy at the median radius, where the reference model evaluates it at each pore radius. Section 6.4 reports the effect of these changes alone.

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

**Membrane offsets** apply to pore radius, defect passage, neutral affinity and the polymer path. They are limited to $0.45L_j$.

**Support factor.** For nine descriptors with training percentiles $l_f$ and $h_f$, let $D_i$ be the mean distance outside $[l_f,h_f]$ in units of $h_f-l_f$, and $m_i$ the missing share of six optional inputs. Then $G_i=\operatorname{clip}[(1-0.18m_i)e^{-0.55D_i},0.20,1]$.

**Descriptors.** Membrane coordinates use registry pore radius, spread, cut-off, permeance, thickness, isoelectric point, contact angle, roughness, membrane class and material. The size and electrostatic groups add molar mass, volume, Stokes, entry and bare-ion radii, $r_e/r_p$, mean and root-mean-square charge, zwitterion fraction, polar surface area, $\log K_{\rm ow}$, $\log D$, Abraham descriptors, PFAS chain length and head group, acid–base class, zeta potential, divalent cations and dissolved organic carbon. The transport group also uses pressure, flux, cross-flow velocity, temperature, cell type and feed concentration. Missing values carry an indicator.

**Tree settings.** Extra Trees: 200 trees, minimum leaf 4, 75% of features per split. XGBoost: 160 trees, depth 5, learning rate 0.06, row and column sampling 0.8, minimum child weight 5, L1 and L2 penalties of 0.5 and 3. Step sizes tried are 0.15, 0.35, 0.65, 1.00 and 1.30, and overall strengths 0.60, 0.80, 1.00 and 1.15. The two tree models draw different inner validation groups.

**Mechanism masks** act on the training targets. The trees may still predict a small value for an inapplicable coordinate, which usually has no effect because the corresponding route has negligible weight.

**Category labels.** After the benchmark was complete we found that three category lists used by the HeatDraft trees did not match the labels in the data. Aromatic polyamide and sulfonated polyethersulfone membranes (910 of 1,501 primary rows) were therefore passed to the trees without a material. The comparators use correct labels. The reported results keep the original encoding. Table 7 includes a run with the corrected labels.

## S5. Comparator settings

All comparators share 85 features: 41 numerical descriptors of solute, membrane and operation (skewed ones on a logarithmic scale), the ratio $r_s/r_p$, the difference between pH and isoelectric point, two class flags, 27 category indicators and 13 availability flags. Missing values are replaced by training medians.

**Table S5.** Comparator settings. Predictions are limited to 0–100%.

| Model | Settings |
|---|---|
| XGBoost | 220 trees, depth 4, learning rate 0.05, row and column sampling 0.8, L2 and L1 penalties of 2 and 0.5 |
| Band-weighted XGBoost | Same, with row weights at $\gamma=0.50$ |
| Random forest | 200 trees, depth 12, minimum leaf 3 |
| Neural network | Layers of 48 and 24 units, dropout 0.15, 180 epochs, smooth absolute loss, early stopping on 15% of training rows |
| Additive trees | Extra Trees and XGBoost as in Section S4, averaged, with the reference prediction as an extra input, trained on the reference error, $\gamma$ = 0.45 or 0 |
| Additive network | Same network with the reference prediction as an extra input, trained on the reference error |

The settings were fixed in advance and not tuned for each split. Comparators keep all valid training rows, while HeatDraft gives zero weight to rows on which the transport model abstains (310 of 4,606 in the base pool).

## S6. Prediction intervals

A separate HeatDraft model was fitted after withholding about 18% of publications in each source. The half-width $q$ is the residual of rank $\lceil0.8(n+1)\rceil$ among the $n$ calibration residuals of the same transport class, or the pooled value when that is larger and the class has fewer than 15 residuals. The split was made source by source, so a publication cited differently in two sources can contribute to both fitting and calibration. Coverage is exact only if calibration and test cases are exchangeable, which new studies are not (Barber et al., 2023).

![Coverage of nominal 80% intervals and single-input sweeps](figures_v3/s1_intervals_sweeps.png)

**Figure S3.** (a) Share of held-out observations inside nominal 80% intervals (dashed line: target). (b–d) Fitted model for bromoacetic acid on NF270 when one input varies. Dark: base pool. Light: expanded pool.

**Table S6.** Intervals and band counts on the withheld sources. Half-widths in percentage points.

| Source | <20% | 20–40% | 40–60% | 60–80% | 80–100% | Coverage, base (half-width) | Coverage, expanded (half-width) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ions | 27 | 27 | 40 | 63 | 196 | 76.5% (25.6) | 76.5% (21.6) |
| PFAS | 0 | 3 | 37 | 64 | 541 | 75.3% (15.6) | 60.9% (14.5) |
| CECs | 6 | 1 | 14 | 18 | 81 | 75.8% (25.2) | 73.3% (25.7) |

Half-widths differed between transport classes. With the base pool they ranged from 12 pp for size-excluded solutes to 48 pp for neutral solutes on NF membranes.

## S7. Files and reproduction

The primary workbook is `data/Nature paper.xlsx` (SHA-256 `26366f0a…56da749`). Benchmark metrics are in `runs/m9_coupled_tree_v24/metrics.json` and `runs/m9b_expanded_corpus_v24/metrics.json`. Row-level predictions for the paired comparisons and ablations are in `runs/m9c_paired_oof/`, and those for test 4 in `runs/m9d_clean_transfer/`. The two archived metric files contain an earlier run of test 4, before the structures and shared publications of Section 4 were corrected. It led to the same conclusions.

```shell
python -X utf8 -m heatdraft.training.run_m9c_paired_oof cv reference
python -X utf8 -m heatdraft.training.run_m9c_paired_oof cv reference --ablations
python -X utf8 -m heatdraft.training.run_m9c_tree_residual
python -X utf8 -m heatdraft.training.run_m9d_clean_transfer base
python -X utf8 paper/analysis.py && python -X utf8 paper/make_tables.py
python -X utf8 paper/fig3d_geometry.py membrane truescale mechanisms routes
python -X utf8 paper/figures.py chain response psd landscape paired bands data learned reliability between development intervals supporting
python -X utf8 paper/build_paper.py
```

The code names of the versions in Figure 9 are M2 (no fit and global refit), M3, M6, M7, M8 and M9. Replace `reference` with `membrane_lomo` or `molecule`, and `base` with `expanded`, for the other tests. The 3D figures are ray-marched from the stated radii and from molecular conformers by `paper/render3d.py`.
