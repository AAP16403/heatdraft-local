# Bounded parameter learning in a transport model for predicting solute rejection by nanofiltration and reverse osmosis membranes

## Abstract

Predicting how well a nanofiltration (NF) or reverse osmosis (RO) membrane rejects a contaminant is hardest for untested combinations and for poorly rejected solutes, which are rare in published data. This work asks when correcting the parameters of a transport model predicts rejection better than learning rejection directly, and what limits both. The model, HeatDraft, computes rejection in nine stages, from solute size and speciation through pore exclusion to concentration polarization. Tree ensembles adjust 19 bounded physical parameters, and nothing is added to the predicted rejection. It was tested on 1,501 observations of organic contaminants with whole membranes, studies or molecules withheld. The transport model alone had a mean absolute error of 14.7 percentage points (pp). HeatDraft lowered it to 13.6 pp on new studies, the lowest error of the models compared, but its lead over the same tree learners applied to the output was within statistical uncertainty. For new molecules on familiar membranes, learning rejection or its error directly was more accurate (11.2–11.4 against 12.9 pp). HeatDraft ordered 82% of membrane pairs correctly on new studies, while for new membranes the unfitted transport model ranked best. Parameter learning reduced the error for ions but was unstable for per- and polyfluoroalkyl substances (PFAS). Where two studies report the same compound and membrane at nearly equal pH and pressure, about a third of HeatDraft's error on those observations cannot be removed by any model using those inputs. The transport equations carry most of the predictive value for new studies and membranes. Learning their parameters keeps predictions traceable but is not generally more accurate than correcting the output.

**Keywords:** nanofiltration, reverse osmosis, solute rejection, transport model, hybrid modelling, parameter learning, grouped validation, PFAS

## 1. Introduction

Conventional wastewater treatment removes many pharmaceuticals, pesticides and industrial chemicals only partly, and trace contaminants of this kind are now found widely in surface water (Schwarzenbach et al., 2006; Luo et al., 2014). Nanofiltration (NF) and reverse osmosis (RO) can remove a large share of them, but the share depends on the solute, the membrane and the water (Bellona et al., 2004). In the data used here, the median rejection of caffeine is 56% on the NF membrane NF270 and 93% on NF90. Rejection of sulfamethoxazole on NF270 ranges from about 10% to 95% between studies. A designer choosing a membrane for a new contaminant therefore needs a prediction for a combination that nobody has tested.

The consequence of a wrong prediction depends on where it falls. At a fixed feed concentration, an error between 95% and 99% rejection changes the permeate concentration fivefold, and an error that turns 20% into 70% changes the choice of process. Poorly rejected compounds are also the rare cases in published data. Between 52% and 83% of the observations in the six datasets assembled for this work lie above 80% rejection.

### 1.1 What existing approaches leave open

Transport models describe how size, charge and dielectric effects exclude a solute from a pore or a polymer. The Donnan–steric pore model and its extension with dielectric exclusion are the standard description for NF (Bowen and Mukhtar, 1996; Bowen et al., 1997; Bowen and Welfoot, 2002a; Yaroshchuk, 2001), and solution–diffusion is widely used for solutes in RO membranes (Wijmans and Baker, 1995), although its account of water transport is debated (Heiranian et al., 2023). Each term has a physical meaning, so a prediction can be inspected. The drawback is the inputs. Effective pore radius, fixed charge and pore permittivity are usually fitted to rejection data for one membrane and one set of conditions (Wang and Lin, 2021). Studies that screen contaminants seldom report them.

Statistical models avoid that need by learning rejection directly from descriptors of the solute, membrane and operation. Early quantitative structure–activity models for NF and RO (Yangali-Quintanilla et al., 2009, 2010) have been followed by tree ensembles and neural networks for organic micropollutants (Jeong et al., 2021; Wang et al., 2024; Zhao et al., 2026), ions (Jeong et al., 2023) and per- and polyfluoroalkyl substances, PFAS (Tomsovic et al., 2026). Their reported accuracy depends strongly on how the test data are chosen. If rows from one paper, or one compound, appear in both training and test sets, the score measures recall of familiar cases (Jeong et al., 2021; Kapoor and Narayanan, 2023). Splits that hold out whole groups give a fairer estimate of performance on new ones (Roberts et al., 2017).

Hybrid models combine the two. The simplest form adds a learned correction to the output of a physical model. A second form, used in process engineering since Psichogios and Ungar (1992) and reviewed by von Stosch et al. (2014), lets the learned part supply uncertain parameters while the physical equations still compute the output. Tsai et al. (2021) showed with hydrological models that learning parameters through a differentiable simulator can extrapolate better than site-by-site calibration. For NF and RO it remains open whether learned parameters transfer to membranes, studies and compounds outside the training data better than learned rejections or learned corrections of the output. It is also unclear where any gain appears, since an average dominated by highly rejected cases can hide it.

### 1.2 Aim and objectives

This work asks when correcting the parameters of a transport model predicts rejection better than learning rejection directly, and what limits the accuracy of both. The model is called HeatDraft. The work has four objectives.

1. **Build a transport calculation that runs on the inputs published studies report.** It must go from structure, membrane name and operating conditions to rejection through explicit intermediate quantities (Sections 2 and 6.1).
2. **Restrict learning to named physical parameters.** Every learned quantity is a bounded change to a parameter in the transport equations. No learned term is added to the predicted rejection (Section 3).
3. **Test on membranes, studies and compounds withheld from training.** Errors are reported by rejection band, differences between models are given with uncertainty, and the ranking of membranes is tested as well as the values (Sections 4 and 6).
4. **Identify what limits accuracy.** We examine the learned components, the amount and mix of training data and the disagreement between laboratories, and discuss the physics the model omits (Sections 6 and 7).

The scope is the apparent rejection of a dissolved solute in a clean-membrane laboratory test. Fouling, membrane ageing, module-scale recovery and cost are outside it. The design followed several earlier versions whose failures shaped it, and Section 5 summarizes them.

## 2. Transport model

### 2.1 Physical picture

Figure 1 shows the system. Pressure drives water through a thin selective layer. Solute arrives with the water, and the part that is rejected collects in a film next to the membrane, so the wall concentration $c_m$ exceeds the bulk value $c_b$. The selective layer then passes a fraction of the solute at its surface to the permeate, $c_p$. Two rejections follow from this picture:

$$
R_{\rm int}=1-\frac{c_p}{c_m},\qquad R=1-\frac{c_p}{c_b}.
$$

The intrinsic rejection $R_{\rm int}$ belongs to the membrane and solute at a given flux. The apparent rejection $R$ is what an experiment reports, and it also depends on mixing. The model computes the first and converts it to the second.

![Three-dimensional view of the selective layer, support, film and permeate](figures_v3/f1_membrane3d.png)

**Figure 1.** Geometry assumed by the model. Solute (orange) concentrates in the film at the membrane surface, and a small part crosses the selective layer. Pore radii are drawn from the log-normal distribution used for NF270 (median 0.42 nm, geometric spread 1.30), and the solute radius is 0.29 nm on the same scale. Layer thicknesses are compressed. The support is shown for context and has no role in the calculation.

Solutes and pores in this problem have nearly the same size. Figure 2 places four solutes at the mouths of three pores, all drawn to one scale. The ratio

$$
\lambda=\frac{r_e}{r_p}
$$

of solute entry radius to pore radius lies between 0.5 and 1.8 for these twelve combinations, so an error of 0.05 nm in either radius can move a solute from partly admitted to excluded. Size alone does not order the data. Carbamazepine is slightly wider than the nominal NF270 pore, yet its median rejection there is 49%. A model with one pore radius would predict complete exclusion. Carbamazepine carries no charge at these conditions, so the spread of pore radii and passage through the polymer have to account for the difference.

### 2.2 Order of the calculation

The model evaluates nine stages in a fixed order (Figure 3). Stages 0–2 describe the feed, Stages 3–4 the membrane and water flow, Stages 5–6 the passage through the selective layer, and Stages 7–8 the conversion to a reported rejection. The order follows the physical dependencies. For example, pH sets the charge of the solute (Stage 2) and of the membrane (Stage 3) before either is used to compute exclusion (Stage 6).

The stages are programmed so that the software can apply the chain rule through the whole calculation (automatic differentiation). This gives the derivative of predicted rejection with respect to any parameter, which Section 3 uses for training. The *reference transport model* in this paper is the same calculation with every parameter at its literature or registry value and no fitting. The equations below use $\operatorname{clip}(x,a,b)$ for limiting $x$ to $[a,b]$ and $S(x)=1/(1+e^{-x})$ for the logistic function.

![Space-filling molecules at pore entrances of three membranes, drawn to one scale](figures_v3/f2_truescale3d.png)

**Figure 2.** Four solutes at the pore entrances of three commercial membranes, drawn to one scale. Molecules are lowest-energy conformers with van der Waals surfaces, and the pale sphere has the entry radius $r_e$ used by the model. $\Phi_s=(1-\lambda)^2$ is the steric partition for a single pore of the median radius. Observed values are medians over the primary dataset at mixed pH and pressure.

![Order of the nine calculation stages and the points where learned parameters enter](figures_v3/f0_chain.png)

**Figure 3.** The nine stages and the learning loop. Learned coordinates enter at the stages shaded blue. Solute-size corrections act inside the pore calculation of Stage 6, and the mass-transfer correction also reaches Stage 7. The lower right box is used in training only.

### 2.3 Feed state (Stages 0–2)

**Identity and units.** Each organic solute is resolved to a structure, checked against its reported molar mass and grouped by the connectivity block of its InChIKey. Values are converted to SI units. The model returns no prediction when the structure or membrane class is invalid, pH is missing, or the flux and pressure are both unusable (limits in Section S1). Ionic strength $I$ and the concentration of the trace solute $c_f$ are separate inputs. An earlier version of this project used the second in place of the first, which made the electrostatic screening length one to two orders of magnitude too long.

**Solute size.** The Stokes–Einstein relation converts the diffusivity at 25 °C into a radius, and the same relation scales diffusivity with temperature:

$$
r_s=\frac{k_BT_0}{6\pi\mu_{25}D_{25}},\qquad D_\infty(T)=D_{25}\,\frac{T}{T_0}\,\frac{\mu_{25}}{\mu(T)},
$$

where $T_0=298.15$ K and $\mu$ is the viscosity of water. Unreliable reported diffusivities are replaced by the Hayduk and Laudie (1974) estimate. An elongated molecule can enter a pore end-on, so the entry radius moves part of the way from $r_s$ to the minimum projection radius $r_{\min}$ of the structure:

$$
r_e=(1-w)\,r_s+w\min(r_s,r_{\min}),\qquad 0\le w\le0.35 .
$$

The weight $w$ rises smoothly with the aspect ratio of the molecule. The upper limit of 0.35 is an assumption of this model.

**Charge and hydrophobicity.** The fractions $\alpha_j$ of each protonation state follow from the $\mathrm{p}K_a$ values and pH, with a van 't Hoff temperature term and a Davies-type activity correction above 20 mM (Section S2). Two charge averages are carried forward:

$$
\bar z=\sum_j\alpha_jz_j,\qquad z_{\rm rms}^2=\sum_j\alpha_jz_j^2+2\alpha_{\rm zw}.
$$

The mean charge $\bar z$ governs Donnan exclusion. The dielectric penalty depends on the magnitude of charge, so it uses $z_{\rm rms}$, to which the zwitterionic fraction $\alpha_{\rm zw}$ contributes as two opposite charges. An amino acid near its isoelectric point has $\bar z\approx0$ and is still penalized. Speciation has been found to matter more in loose NF than in tight membranes, where size dominates (Nghiem et al., 2005). The distribution coefficient $\log D$ is interpolated between measured values at pH 5.5 and 7.4 where they exist. The Debye length

$$
\lambda_D=\sqrt{\frac{\varepsilon_0\varepsilon_bR_gT}{2F^2I}}
$$

sets the reach of electrostatic forces. It is 9.6 nm at 1 mM and 0.96 nm at 100 mM, so at low salinity it is far larger than any pore in Figure 2.

### 2.4 Membrane state (Stage 3)

A registry of 47 commercial membranes supplies nominal pore radius, pore-size spread, water permeance, active-layer thickness and isoelectric point from data sheets and earlier studies. These values stand in for coupon measurements that the rejection studies do not report.

**Pore geometry.** Pressure narrows the pore by a capped linear strain, and the effective length per unit porosity $\ell_p$ comes from inverting the Hagen–Poiseuille law with the temperature-corrected water permeance $A(T)$:

$$
r_p=r_{p,0}\left[1-\min\!\left(\frac{\Delta P}{E_c},0.20\right)\right],\qquad
\ell_p=\frac{r_{p,0}^2}{8\mu A(T)} .
$$

The modulus $E_c$ is 80, 35 and 15 MPa for RO, tight NF and loose NF. These values are assumptions. Direct measurements on RO membranes at high pressure place most compaction in the support and found no irreversible change in the selective layer (Davenport et al., 2020), so the narrowing should be read as an empirical pressure response.

**Fixed charge.** The charge of polyamide membranes changes sign with pH, and rejection changes with it (Childress and Elimelech, 2000). The Grahame (1947) relation converts zeta potential $\zeta$ to a surface charge at a fixed reference salinity of 10 mM, and the surface-to-volume ratio $2/r_p$ of a cylinder turns it into a volumetric charge:

$$
X_\zeta=\frac{2}{Fr_p}\sqrt{8\varepsilon_0\varepsilon_bR_gTI_\zeta}\;\sinh\!\left(\frac{F\zeta}{2R_gT}\right),\qquad
X_*=\operatorname{clip}(|X_\zeta|,1,300)\ \mathrm{mol\,m^{-3}} .
$$

An amphoteric site balance then gives the sign and pH dependence, passing through zero at the isoelectric point, and divalent cations neutralize part of any negative charge (Section S2). The upper limit of 300 mol m$^{-3}$ is reached for 67% of the primary observations. For most of the data, then, the model distinguishes membranes by isoelectric point and pore radius more than by zeta potential.

**Pore permittivity.** Water in contact with the wall is ordered and has a lower permittivity. Following Bowen and Welfoot (2002a), a shell of thickness $d=0.28$ nm and permittivity $\varepsilon^*$ gives

$$
\varepsilon_p=\varepsilon_b-(\varepsilon_b-\varepsilon^*)(2t-t^2),\qquad t=\min(1,d/r_p).
$$

For $r_p=0.42$ nm the shell fills 89% of the cross-section, as drawn in Figure 4d.

### 2.5 Water flux and the wall concentration (Stage 4)

Sherwood correlations for flat channels, spacer-filled channels (Schock and Miquel, 1987) and stirred cells give the mass-transfer coefficient $k_{\rm mt}$ (Table S1). Where the water flux $J_w$ was not measured, the model solves for it together with the osmotic load at the wall:

$$
J_w=A(T)\left[\Delta P-\sigma_{\rm salt}\,\pi_b\exp\!\left(\frac{J_w}{k_{\rm mt}}\right)\right].
$$

The exponential links flux and wall concentration in both directions, an effect visible in the flux decline of RO cells fed with salt (Sutzkover et al., 2000). A damped fixed-point iteration of at most 16 steps solves the equation. The expression takes the background salt to be fully retained at the wall and uses the mass-transfer coefficient of the trace solute for it. The coefficient $\sigma_{\rm salt}$ describes the background salt and is set by membrane class. The osmotic pressure $\pi_b$ treats the electrolyte as a mixture of 1:1 and 2:1 salts. This overstates the ion count, and therefore $\pi_b$, by a factor of 2 for Na$_2$SO$_4$ and 2.5 for MgSO$_4$.

### 2.6 How a pore excludes a solute (Stage 6, porous routes)

Four effects reduce passage through a pore, and Figure 4 shows the geometry behind each.

![Geometry of steric, pore-size, Donnan and dielectric effects](figures_v3/f3_mechanisms3d.png)

**Figure 4.** Geometry of the four effects. (a) The centre of a solute can only occupy the inner cylinder of radius $r_p-r_e$. (b) Water velocity grows as $r^2$ and flow per pore as $r^4$; arrow lengths follow $r^2$. (c) Negative wall charge admits cations (blue) and repels an anion (red). (d) Ordered water (dark) and free water (light) at the true ratio for a 0.42 nm pore.

**Steric access and hindrance.** The accessible share of the cross-section gives $\Phi_s=(1-\lambda)^2$ for $\lambda<1$ and zero otherwise. Inside the pore, drag slows diffusion by $K_d(\lambda)$ and changes convection by $K_c(\lambda)$, for which we use the correlations of Dechadilok and Deen (2006).

**Charge.** With $L_D=-\bar z\,\operatorname{asinh}[X_d/(2I)]$, the Donnan factor is

$$
\Phi_D=\begin{cases}\exp(L_D), & L_D\le0\quad\text{(like charge)},\\[2pt] 1+\beta\tanh(L_D/\beta), & L_D>0\quad\text{(opposite charge)}.\end{cases}
$$

Charge repulsion raises the rejection of ionized organics well above the size-based value (Verliefde et al., 2008). The first line is the ideal Donnan result for a trace ion in a 1:1 electrolyte. The second limits the enrichment of oppositely charged solutes, which must also leave the pore. The parameter $\beta$ is an approximation introduced here in place of solving the full multicomponent problem. Using the mean charge $\bar z$ for a partly ionized solute is a further approximation, since each protonation state partitions differently. It is least accurate near the $\mathrm{p}K_a$.

**Dielectric exclusion.** Moving a charge from bulk water into the pore costs Born energy,

$$
\Phi_B=\exp\!\left[-\frac{z_{\rm rms}^2e^2}{8\pi\varepsilon_0k_BT\,r_s}\left(\frac{1}{\varepsilon_p}-\frac{1}{\varepsilon_b}\right)\right],
$$

where the Stokes radius stands in for the radius of the charge. A further image-charge factor $\Phi_{\rm im}$ applies at low salinity (Yaroshchuk, 2000; Section S2). The total partition multiplies these terms by a pore-wall affinity $\Phi_{\rm aff}$. Affinity between solute and membrane improves pore-model predictions for uncharged organics (Verliefde et al., 2009), and here it is derived from the partition estimate in Section 2.7:

$$
\Phi=\Phi_s\,\Phi_D\,\Phi_B\,\Phi_{\rm im}\,\Phi_{\rm aff}.
$$

**Passage.** Combining partition at the entrance with diffusion and convection along the pore gives the passage of a pore of radius $r$ with local flux $J(r)$,

$$
P=\frac{K_c\Phi}{1-(1-K_c\Phi)\,e^{-Pe}},\qquad Pe=\frac{K_c\,J(r)\,\ell_p}{K_dD_\infty}.
$$

This is the trace-solute limit of the hindered Nernst–Planck equation. It is algebraically identical to the Spiegler and Kedem (1966) expression with reflection coefficient $\sigma=1-K_c\Phi$ and permeability $K_d\Phi D_\infty/\ell_p$ whenever $K_c\Phi\le1$. At high flux $P$ tends to $K_c\Phi$, and at low flux it tends to one. If enrichment of a counter-ion makes $K_c\Phi$ exceed one, $P$ is limited to one, so negative rejection is not predicted. No coupled electric field is solved, so the model treats every ion as a tracer.

**Spread of pore sizes.** Pore radii follow a log-normal distribution with median $r_p$ and geometric spread $\sigma^*$ between 1.15 and 1.35. Water moves faster in wide pores, with $J(r)=J_w\,r^2\langle r^2\rangle/\langle r^4\rangle$ so that the total flux is preserved. The passage is averaged with flow as the weight:

$$
\bar P=\frac{\int f(r)\,r^4P(r)\,dr}{\int f(r)\,r^4\,dr}.
$$

An 11-point Gauss–Hermite rule evaluates the integral within 0.3 percentage points of a fine numerical integration over the registry range of $\sigma^*$. For a solute as wide as the median pore, a uniform pore population rejects everything. With $\sigma^*=1.30$ the intrinsic rejection falls to 72%, because the widest pores carry most of the flow (Figure 5). The same effect was noted by Bowen and Welfoot (2002b) and explains much of the carbamazepine result in Figure 2.

![Passage by pore radius and the effect of pore-size spread](figures_v3/f6_psd3d.png)

**Figure 5.** Effect of the pore-size distribution for a neutral solute ($r_p=0.42$ nm, $J_w=30$ L m$^{-2}$ h$^{-1}$, $\ell_p=0.6$ µm). (a) Solute carried by each pore radius for five solute sizes, $\sigma^*=1.30$. The grey curve is the flow distribution. (b) Intrinsic rejection for four spreads.

### 2.7 Routes for different solutes (Stages 5 and 6)

The model holds six routes for different kinds of solute (Figure 6). It mixes their passages with weights that depend on charge, $\lambda$, screening and membrane class.

- **R1, dense RO.** Neutral solutes dissolve in the polymer and diffuse through it. With partition coefficient $K_m$, diffusivity $D_m$ and thickness $\delta_m$, the permeability is $B=D_mK_m/\delta_m$ and the passage is $P_1=B/(J_w+B)$. $K_m$ comes from a linear relation in Abraham solute descriptors (Abraham, 1993; Endo and Goss, 2014) whose coefficients were set within this project.
- **R2, neutral pore.** The passage of Section 2.6 with $\Phi_D=\Phi_B=\Phi_{\rm im}=1$. The fitted model adds a parallel path through the polymer, which lets a solute wider than the pore still pass.
- **R3, charged pore.** All terms of Section 2.6. The fitted model allows separate charge scales for repelled and attracted solutes.
- **R5, zwitterion.** Dielectric terms without a net Donnan term.
- **R6, PFAS.** The charged-pore expression with its own size, charge, permittivity and affinity parameters in the fitted model.
- **R7, sieve limit.** Neutral solutes much larger than the pore pass only through defects.

![Six transport routes shown as cut-away pores and polymer](figures_v3/f4_routes3d.png)

**Figure 6.** The six routes. Example solutes are caffeine (R1, R2), ibuprofen (R3), glycine (R5), PFOS (R6) and a steroid (R7), on one scale. The polymer network in R1 and R2 is schematic.

(R4 names the sorption correction of Section 2.8 and is applied later.) The weights $w_k$ are positive and sum to one. They are computed from scores with smooth thresholds, so a small change in an input cannot switch the route abruptly (Table S2). A defect passage $p_{\rm def}$, between 0.4% and 2.5% depending on membrane class and model, acts in parallel with every route:

$$
R_{\rm int}=1-\left[p_{\rm def}+(1-p_{\rm def})\sum_kw_k\bar P_k\right].
$$

Only R1 is specific to RO. A charged solute, a PFAS or a large neutral solute on an RO membrane is handled by the pore or sieve routes, using the small nominal radius of that membrane.

### 2.8 From intrinsic to reported rejection (Stages 7 and 8)

Film theory gives the apparent rejection from the intrinsic value (Brian, 1965):

$$
R=\frac{R_{\rm int}\,e^{-J_w/k_{\rm mt}}}{1-R_{\rm int}\left(1-e^{-J_w/k_{\rm mt}}\right)} .
$$

Hydrophobic neutral solutes also adsorb to the membrane, and a short test then overstates rejection (Kimura et al., 2003). Where the test duration is reported, the model compares it with an estimated breakthrough time from a Langmuir isotherm and raises the predicted apparent rejection accordingly. The correction decays exponentially with time and is negligible for solutes with $\log D$ well below 2.

### 2.9 Behaviour of the reference model

Figure 7 shows how the reference model responds to three pairs of inputs. For bromoacetic acid on NF270 (Figure 7a), rejection rises steeply once pH passes the isoelectric point of the membrane, and salt removes most of the gain by screening the charge. At 1 mM and high pH rejection exceeds 90%. For neutral solutes (Figure 7b) it follows the ratio of the two radii. Operating conditions act through two opposing effects (Figure 7c). Higher flux dilutes the permeate, which raises intrinsic rejection, but it also concentrates solute at the wall. For caffeine on NF270 rejection therefore peaks at a few bar and then declines, and stronger cross-flow delays the decline.

![Predicted rejection surfaces over pH and salinity, solute and pore radius, pressure and cross-flow](figures_v3/f5_response3d.png)

**Figure 7.** Response of the reference model, as surfaces (top) and contour maps of the same values (bottom). (a) Bromoacetic acid on NF270. (b) A neutral solute at 5 bar with caffeine's other properties. (c) Caffeine on NF270. Remaining inputs are those of the corresponding observation in the primary dataset.

Table 1 follows two observations through the calculation. Caffeine is neutral and nearly as wide as the pore, with $\lambda=0.92$. Pores in the upper tail pass 26% of it, and polarization then lowers the apparent rejection from 73% to 54%. Sulfamethoxazole at pH 10 is fully ionized. It is smaller than caffeine ($\lambda=0.79$), so size alone would let more of it pass. The Donnan, Born and image factors together reduce its partition by a factor of about 200, and the predicted rejection is 91%.

**Table 1.** Two observations on NF270 traced through the reference model.

| Quantity | Caffeine | Sulfamethoxazole |
|---|---:|---:|
| Feed pH | 6.0 | 10.0 |
| Entry radius $r_e$ / operating pore radius $r_p$ (nm) | 0.374 / 0.406 | 0.315 / 0.401 |
| Mean charge $\bar z$ | 0 | −1.00 |
| Membrane charge $X_d$ (mol m$^{-3}$) | −295 | −300 |
| $\Phi_D$ / $\Phi_B$ / $\Phi_{\rm im}$ | 1 / 1 / 1 | 0.033 / 0.25 / 0.63 |
| Dominant route (weight) | R2 (0.96) | R3 (1.00) |
| Water flux (L m$^{-2}$ h$^{-1}$) | 72 | 100 |
| $J_w/k_{\rm mt}$ | 0.81 | 1.00 |
| Intrinsic rejection (%) | 72.8 | 96.5 |
| Apparent rejection, predicted (%) | 54.3 | 91.0 |
| Apparent rejection, observed (%) | 57.0 | 90.0 |

### 2.10 Established relations and assumptions

Table 2 separates relations taken from the literature from choices made for this model. A fitted parameter that corrects one of these choices is not a measurement of the membrane. Baseline values are listed in Table S3, and Figures S1 and S2 show the feed and hydraulic calculations.

**Table 2.** Origin of the main relations.

| Established relation | Assumption or fitted form of this model |
|---|---|
| Stokes–Einstein, Hayduk–Laudie | Entry-radius blend and its 0.35 limit |
| Protonation equilibria, Davies-type activity term, Debye length | One nominal reaction enthalpy per class; zwitterion counted as two charges; mean charge in the Donnan term |
| Grahame relation | Volumetric charge $2/r_p$; amphoteric curve; cap of 300 mol m$^{-3}$; divalent binding constant |
| Hagen–Poiseuille; Sherwood correlations; film theory | Compaction moduli; class values of $\sigma_{\rm salt}$; full salt retention at the wall; median radius in $\ell_p$ |
| Steric partition; Dechadilok–Deen hindrance; Born energy with ordered water layer | Stokes radius in the Born term; counter-ion factor $\beta$; low-salinity gate on the image term; wall affinity |
| Solution–diffusion passage | Coefficients of $K_m$ and $D_m$; parallel NF matrix path; defect floor |
| Langmuir isotherm | Breakthrough form of the sorption correction |
| None | Route scores and thresholds; PFAS aggregation rule; temperature coefficients of permeance (no primary source found) |

## 3. Learning bounded parameters

### 3.1 What may be learned

Nineteen coordinates $\delta_j$ describe departures from the literature values (Table 3). Each has a limit $L_j$, and the solver receives the bounded value

$$
d_j=L_j\tanh(\delta_j/L_j),\qquad |\delta_j|\le L_j .
$$

Because $\delta_j$ is itself limited, the largest shift that can reach the solver is $0.762\,L_j$. Table 3 lists the resulting reachable ranges. Most coordinates multiply a parameter by $e^{d_j}$. Pore radius, for example, can change by a factor between 0.73 and 1.38. The corrected parameters pass through every later stage of the calculation, so a change in pore radius also alters $\ell_p$, the volumetric charge, the pore permittivity and the route weights. The output is always a solution of the transport equations.

### 3.2 Training targets from sensitivities

Rejection is observed, but the 19 parameters are not. Training targets for them are derived from the sensitivity of the solver. For observation $i$ let $e_i=R_i-\hat R_i$ be the error in percentage points and

$$
s_{ij}=L_j\,\frac{\partial\hat R_i}{\partial\delta_{ij}}
$$

the sensitivity to coordinate $j$. A damped Gauss–Newton step, in the spirit of Levenberg (1944) and Marquardt (1963), distributes the error over the coordinates in proportion to their influence:

$$
\Delta\delta_{ij}^{*}=L_j\,\operatorname{clip}\!\left(\frac{a_{ij}^2s_{ij}e_i}{\kappa+\sum_ka_{ik}^2s_{ik}^2},\,-0.55,\,0.55\right),\qquad \kappa=22 .
$$

The allowance $a_{ij}$ is zero for mechanisms that do not apply to the observation, such as Donnan parameters for a neutral solute, and otherwise expresses how freely the coordinate may move (Table S4). Pore radius has a low allowance of 0.35 so that errors caused by the solute are not absorbed by the membrane. The damping constant $\kappa$ keeps targets small where the prediction is insensitive to every parameter.

As an illustration, suppose a neutral solute on NF270 is rejected 20 points less than predicted. If only its effective size and wall affinity influence the prediction, both receive a target, and the more influential one receives the larger share. Nothing in the data says that this division is the true one. Several parameter combinations can fit the same rejection, a problem known in hydrology as equifinality (Beven, 2006), so fitted coordinates are treated here as effective corrections and never as measurements.

**Table 3.** The 19 learned coordinates and the range each can reach. Multipliers apply to the literature or registry value unless stated.

| Group | Coordinate | Reachable range | Active for |
|---|---|---|---|
| Membrane | Pore radius | 0.73–1.38 × | all |
| | Pore-size spread, $\sigma^*-1.05$ | 0.77–1.31 × | all |
| | Defect passage | 0.43–2.3 × | all |
| Solute size | Neutral and zwitterionic solutes; PFAS (two coordinates) | 0.61–1.64 × | NF |
| | Ions and charged organics | 0.45–2.2 × | NF |
| Electrostatics | Charge scale: repelled, attracted, PFAS (three) | 0.31–3.3 × | NF |
| | Counter-ion factor $\beta$ | 0.21–1.40 | NF |
| | Wall permittivity $\varepsilon^*$: ions, PFAS (two) | 15–63 | NF |
| Transport | RO partition $K_m$ and diffusivity $D_m$ (two) | ±1.5 decades; 0.22–4.6 × | RO |
| | Wall affinity: neutral, ions, PFAS (three) | 0.25–3.9 × | NF |
| | Polymer matrix permeability | 0.10–61 µm s$^{-1}$ | NF, neutral |
| | Mass-transfer coefficient | 0.50–2.0 × | all |

### 3.3 Tree ensembles

A tree ensemble predicts a quantity by combining many decision trees, each of which splits the training data by thresholds on the descriptors. Two kinds are used here, extremely randomized trees (Extra Trees; Geurts et al., 2006) and XGBoost (Chen and Guestrin, 2016). Each is trained to predict the targets of Section 3.2 from descriptors of the solute, membrane and operation (listed in Section S4), with one regressor per group in Table 3. The descriptors are restricted in three ways.

- **Membrane coordinates see membrane descriptors only.** A pore radius cannot depend on which solute is being filtered.
- **pH and ionic strength are withheld from the trees.** Their effects reach the prediction through speciation, membrane charge and screening. Descriptors derived from them, such as the solute's mean charge, are available.
- **PFAS coordinates have their own regressor** when at least 40 PFAS observations on NF membranes are available for fitting.

Two safeguards were added. Membranes with at least four training observations start from a shrunken offset, the median target multiplied by $n/(n+16)$ in the manner of empirical Bayes estimation (Efron and Morris, 1975). A membrane absent from training starts from zero. A support factor $G_i$ between 0.2 and 1 scales down the tree correction when descriptors fall outside the 1st–99th percentile range of the training data or are missing (Section S4).

Fitting proceeds in rounds. In each round the solver is run with the current coordinates, new targets are computed, the trees are fitted to them, and a fraction of their prediction (the step size) is added to the coordinates. About 18% of the training groups are set aside as an inner validation set. They choose the step size, stop the procedure when a round no longer lowers the validation error, and finally scale the sum of all rounds by an overall strength. Up to four rounds are allowed. Across the ten folds of the study and molecule tests, the number accepted varied from one to four.

The two tree models are averaged at the level of parameters, and the solver is run once more with the averaged values. That final run is the prediction called HeatDraft below.

### 3.4 Weighting the rare low-rejection cases

Highly rejected observations outnumber the others and dominate an unweighted fit. This is a regression form of class imbalance (Branco et al., 2016). Training rows are weighted by $n_b^{-\gamma}$, where $n_b$ is the number of rows in their 20-point rejection band. We report $\gamma=0.45$ as the main model and $\gamma=0$ as the unweighted variant. The inner validation score combines overall and band-averaged error and gives the bands slightly more weight in the $\gamma=0.45$ model (0.45 against 0.35), so the two variants differ in both respects.

## 4. Data and evaluation

### 4.1 Sources

The primary dataset holds 1,501 observations of trace organic contaminants from 58 publications, covering 172 molecular structures and 39 membranes. Further sources test or extend the model (Table 4). They are a second compilation of organics (Wang et al., 2024), two data sheets on mixed ions and single salts from one study (Jeong et al., 2023), a compilation for PFAS (Tomsovic et al., 2026) and a single study of contaminants of emerging concern, CECs (Šurlan et al., 2025a, 2025b). The single salts are used for training only. PFAS values reported as limits because the permeate was below the detection limit (censored values) are left out. The last row of the table holds additional training records described in Section 4.3.

**Table 4.** Data sources and observations by rejection band. Sources overlap, so the rows cannot be summed.

| Source | Total | <20% | 20–40% | 40–60% | 60–80% | 80–100% |
|---|---:|---:|---:|---:|---:|---:|
| Primary organics | 1,501 | 107 | 99 | 115 | 202 | 978 |
| Wang et al. organics | 2,160 | 148 | 139 | 133 | 289 | 1,451 |
| Jeong et al. mixed ions | 941 | 108 | 110 | 104 | 129 | 490 |
| Jeong et al. single salts | 644 | 17 | 56 | 71 | 115 | 385 |
| Tomsovic et al. PFAS (uncensored) | 2,210 | 8 | 27 | 88 | 257 | 1,830 |
| Šurlan et al. CECs | 120 | 6 | 1 | 14 | 18 | 81 |
| Added aqueous records | 2,315 | 477 | 150 | 85 | 109 | 1,494 |

For neutral solutes on NF membranes, rejection generally increases with solute radius, but solutes of one size span most of the rejection range (Figure 8a). Of these 426 observations, 91 lie within 10 points of the size-based surface. More points lie above the surface than below it, partly because the surface is drawn for the high permeance of NF270 and most other membranes are tighter. When each observation is computed with its own inputs, the mean bias of the reference model for this group is −2.8 pp.

![Observed rejection of neutral solutes against a size-based surface, and rejection bands by source](figures_v3/f7_landscape3d.png)

**Figure 8.** (a) Neutral, non-PFAS solutes on NF membranes in the primary dataset (426 observations) against the reference-model surface for a neutral solute at the median pressure of 6.9 bar. Points are coloured by their distance from the surface. (b) Share of each source in five rejection bands.

### 4.2 What the sources do not report

The primary compilation contains no measured water flux, permeance, temperature, ionic strength or cross-flow velocity. The calculation therefore uses 25 °C, 10 mM and default cell hydraulics for all its rows, together with registry values of permeance and pore radius. Some recorded values also look like defaults: pH is exactly 7.0 in 56% of rows and the test duration is exactly 10 minutes in 51%.

Several errors in the source files had to be corrected before use. Diffusivities under one heading came in two groups that differ by about four orders of magnitude (817 and 538 rows), which indicates mixed units. The tabulated pore and Stokes radii turned out to be power laws of molecular-weight cut-off and molar mass on inconsistent scales, so the solute appeared larger than the pore in 77.5% of rows. We replaced the first with registry radii and recomputed the second from diffusivity. Structures that disagreed with the reported molar mass were repaired or excluded. That check missed 102 rows of the second organics compilation in which perfluorinated acids are written without fluorine, because the reported molar masses contain the same error. These and 17 rows of three other compounds were repaired. In the CEC source, six results for malathion and carbofuran at pH 10 are coded as 0% although neither stream contained a detectable amount, and the feed concentration was entered 1,000 times too high in our input. Both problems were found after the calculations. Results for this source are therefore exploratory, and Section 6.6 gives the effect of removing the six rows. The wrong feed concentration does not change the predictions of the reference model for these solutes.

### 4.3 Tests

Each test withholds whole groups.

1. **New membranes.** Each of the 19 membranes with at least 20 observations is held out in turn (1,348 test rows). Registry properties of the held-out membrane remain available, as they would be for a new commercial product.
2. **New studies.** Five folds grouped by publication (1,501 rows).
3. **New molecules.** Five folds grouped by molecular structure (1,501 rows). Nearly all test rows (1,498) involve a membrane that is also present in training, so this test asks about new compounds on familiar membranes.
4. **Other solute classes.** Models are trained on a pool of 4,606 rows from the organic, ion and PFAS sources, and tested on studies withheld from that pool: 353 ion rows from 7 studies, 645 PFAS rows from 16 studies, and the 120 CEC rows.
5. **Amount of data.** The new-studies test is repeated with 25% and 50% of the training publications. Separately, 2,315 observations in water from four additional compilations (Ritt et al., 2022; Van Buggenhout et al., 2025; Zhang et al., 2025; Hu et al., 2026) are added to the pool of test 4.

Matching of publications uses normalized citation text, so related papers from one laboratory can fall on both sides of a split. In test 4 the compilations cite the same paper in different formats. Two withheld PFAS studies were therefore traced by title and removed from the pool (45 rows), together with 17 rows that repeat a test measurement reported in another paper. In the primary dataset, 26 rows have the same value under nearly the same conditions in another publication. Leaving them out changes the errors on new studies by at most 0.2 pp.

### 4.4 Models compared

Every model is given the same training and test rows. (The transport model returns no prediction for 409 of the 2,210 PFAS rows, mostly because pH is not reported. HeatDraft ignores the 310 of these that fall in the training pool of test 4, and the 99 in the test set are excluded for all models.) The comparators fall into three groups.

- **Transport only:** the reference model.
- **Direct regression:** XGBoost, XGBoost with band weights, random forest (Breiman, 2001) and, in test 4, a neural network.
- **Additive correction:** a learned model predicts the error of the reference model, and the prediction is added to its output. *Additive trees* use the same Extra Trees and XGBoost learners, settings and band weights as HeatDraft. They are the closest test of the design choice. Two differences remain: they use the descriptors of the comparators, and they are fitted once without inner validation. The *additive network* uses a small neural network.

The comparators receive all recorded descriptors, including pH and ionic strength, which the HeatDraft trees do not. Constant predictions show what can be achieved without any model. Settings are given in Section S5.

### 4.5 Scores and uncertainty

The main score is the mean absolute error (MAE) in percentage points (pp). Because most observations are highly rejected, we also report MAE within each 20-point band and its unweighted mean over the bands, the *equal-band MAE*.

Two models tested on the same rows make correlated errors, so separate confidence intervals say little about their difference. We therefore repeated the comparisons with every prediction stored and computed the difference in absolute error row by row. The repeated runs reproduced the MAEs of the original benchmark to the second decimal. Intervals of 95% come from the bootstrap. The publications in the test set are drawn at random with replacement 4,000 times, and the difference is recomputed each time. Whole publications are drawn because rows from one publication are not independent (for the single CEC study, solutes are drawn). The intervals reflect the choice of studies and exclude variation from refitting. An interval that contains zero is described as unresolved.

The tests were run repeatedly during development, and choices informed by them can favour the final model (Cawley and Talbot, 2010). The comparisons are therefore retrospective. Confirming them requires data that played no part in the design.

Prediction intervals with a nominal level of 80% were built by split conformal calibration (Lei et al., 2018; Angelopoulos and Bates, 2023). The half-width is the error that 80% of a set of withheld calibration observations do not exceed (Section S6).

## 5. How the design was reached

The final model is the last of a series, and its restrictions answer specific failures of the earlier ones. Table 5 lists the stages. The first five used different test sets, so their errors cannot be compared with later rows or with each other.

**Table 5.** Stages of development. Errors are MAE in percentage points on held-out data, recomputed from stored predictions where these exist.

| Stage | How learning entered | Evidence | What it changed |
|---|---|---|---|
| Regression on workbook columns | Rejection predicted directly; model selected by its fit above 90% rejection | Random split, 301 rows: MAE 14.6 overall, 28.2 below 90% rejection; 57% of the latter predicted above 90% | Report errors by rejection band; split by group |
| First transport engine | None | 1,501 rows, partly used for calibration: 13.9. Refitted coefficients on 277 rows from new studies: 30.4, against 19.0 for a constant | Global refitting does not transfer |
| Additive residual on that engine | Correction added to the output | 158 rows, new molecules: engine 29.3, hybrid 12.8, after a data-cleaning step that had used the observed values | The engine had saturated near 100%; the residual hid it |
| The same hybrid on PFAS | None (transfer) | 2,170 rows: hybrid 10.6, constant median 8.9 | Always compare with a constant |
| Simplified transport graph with bounded parameters | Trees adjust 13 parameters | 369 rows, new molecules: 12.3; additive version 12.7 | Similar error with every correction traceable, but worse below 80% rejection |
| Rebuilt transport model (Section 2) | Global refit, then neural networks that set parameters | Figure 9 | Tighter limits and tree models |
| This paper | Trees on sensitivity targets | Section 6 | – |

**A saturated physical model.** In the first engine, one steric factor multiplied every path through the membrane, including those meant to represent the polymer. In the 34 worst cases its median value was $6\times10^{-4}$, and raising the polymer permeability tenfold changed the predictions by less than $10^{-6}$ pp on average. An attribution of the predicted rejection in these cases gave the steric factor 66 points on average, and dehydration, dielectric and Donnan terms together 6. The engine returned nearly 100% for most solutes, and the additive correction then acted as an ordinary regression around a constant. Its accuracy looked acceptable while the physics contributed nothing. The present model combines routes as parallel passages, and restricting learning to parameters makes this kind of failure visible, because a saturated solver has zero sensitivity.

**Errors in equations and inputs.** The audit that preceded the rebuild found a wrong exponent in the Spiegler–Kedem equation. At $\sigma=0.95$ and $J/P_s=1$ it returned a rejection of 0.92 where the correct value is 0.48. The conversion from intrinsic to apparent rejection was missing, and ionic strength had been taken from the trace solute concentration. A separate numerical solution of the extended Nernst–Planck equations for NaCl, without dielectric exclusion, was then compared with 67 published measurements. It underpredicted rejection by 42 to 58 points for pore lengths fixed in advance. Choosing the best length after seeing the data left an error of 23 points, still above the 15 points of a constant. Donnan and steric terms with literature parameters were therefore insufficient for salts, although that test cannot say which missing term was responsible.

**Unstable parameters.** After the rebuild the transport equations stayed fixed while the learned part changed (Figure 9). A global refit of the parameters was worse than no fit on all three tests. Neural networks that set the parameters gave gains on one test and losses on another. In the last network version, one weighting of low-rejection cases shrank the effective pore radius of NF270 from 0.42 to 0.22 nm and raised the error on withheld ion studies from 19.1 to 28.3 pp. The network had used the membrane to absorb errors that belonged to the ions. This led to the low allowance on pore radius, the separate groups for ions and PFAS, and the exclusion of solute descriptors from membrane coordinates.

**Correcting the output afterwards.** Rescaling the predicted rejection separately for each solute class was also tried with the network versions. It lowered the error on withheld ions from 29.0 to 25.9 pp but raised it on new studies from 14.8 to 15.9 pp and on new membranes from 13.8 to 14.7 pp. The final model therefore has no such step.

![Error on three held-out tests across development stages](figures_v3/f13_development.png)

**Figure 9.** MAE on the primary dataset for successive versions of the learned part, with the same transport equations and test folds. Several choices changed between versions, so the steps do not isolate single causes. The last network version is shown with a band weight of 0.50 and the trees with 0.45.

## 6. Results

### 6.1 The transport model without learning

With literature and registry values only, the reference model predicts the 1,501 organic observations with an MAE of 14.7 pp and a mean bias of +2.5 pp. A constant equal to the training median gives 18.1 to 19.3 pp, depending on the test. No observation falls outside the model's admissible range.

Accuracy differs by membrane class and mechanism. The MAE is 9.5 pp for RO, 16.7 for tight NF and 18.2 for loose NF. Grouped by their dominant route, charged organics (R3) have an MAE of 12.2 pp and are overpredicted by 7.4 pp, while neutral solutes on the pore route (R2) have 21.2 pp and are underpredicted by 2.7 pp. Neutral solutes in RO are few (55 on the dense route) and poorly predicted, at 28.7 pp.

Removing the spread of pore sizes makes the model worse. Setting $\sigma^*$ to 1.05 for every membrane, which makes the pores nearly uniform, raises the MAE to 16.2 pp and the bias to +11.1 pp. A single pore radius excludes solutes that the data show passing.

### 6.2 New membranes, studies and molecules

HeatDraft improves on the reference model in all three tests, by 0.7 pp on new membranes, 1.1 pp on new studies and 1.8 pp on new molecules (Table 6). The 95% intervals exclude zero for studies and molecules but not for membranes (Figure 10).

- **New membranes.** HeatDraft has the lowest MAE, but no difference from another fitted model or the reference model is resolved. Its lead over the additive trees with the same weighting is 1.4 pp (−0.5 to 3.1), and over the additive network 0.4 pp (−1.2 to 1.8).
- **New studies.** HeatDraft again has the lowest MAE. Among the learned comparators, the difference is resolved only against band-weighted XGBoost (2.4 pp, 0.2 to 4.2). The additive trees are 0.9 pp behind (−0.9 to 2.5). Of the learned models, the five built on the transport model have the five lowest errors.
- **New molecules.** The order reverses. XGBoost and the additive trees are more accurate than HeatDraft by 1.5 to 1.7 pp, and these differences are resolved. Their training data contain related compounds measured on the same membranes, and they can use them without passing through the transport equations.

**Table 6.** MAE and equal-band MAE (pp) on the primary dataset. The lowest unrounded value in each column is in bold.

<!--T6-->
<table class="num"><thead><tr><th rowspan="2">Model</th><th colspan="2" class="g">New membranes (1,348)</th><th colspan="2" class="g">New studies (1,501)</th><th colspan="2" class="g">New molecules (1,501)</th></tr><tr><th>MAE</th><th>Equal-band</th><th>MAE</th><th>Equal-band</th><th>MAE</th><th>Equal-band</th></tr></thead><tbody><tr><td>Constant (training median)</td><td>18.1</td><td>40.6</td><td>19.3</td><td>41.0</td><td>18.8</td><td>40.4</td></tr><tr><td>Reference transport</td><td>14.0</td><td>23.1</td><td>14.7</td><td>23.6</td><td>14.7</td><td>23.6</td></tr><tr><td>HeatDraft, γ = 0.45</td><td><b>13.3</b></td><td>18.6</td><td>13.6</td><td>20.3</td><td>12.9</td><td>18.6</td></tr><tr><td>HeatDraft, γ = 0</td><td>13.3</td><td>19.3</td><td><b>13.4</b></td><td>20.4</td><td>12.6</td><td>19.3</td></tr><tr><td>Additive trees, γ = 0.45</td><td>14.6</td><td><b>18.1</b></td><td>14.5</td><td><b>19.8</b></td><td>11.4</td><td><b>16.0</b></td></tr><tr><td>Additive trees, γ = 0</td><td>14.5</td><td>18.7</td><td>13.9</td><td>20.4</td><td><b>11.2</b></td><td>17.0</td></tr><tr><td>Additive network</td><td>13.7</td><td>20.1</td><td>14.7</td><td>21.9</td><td>12.4</td><td>20.3</td></tr><tr><td>XGBoost</td><td>15.1</td><td>19.5</td><td>15.4</td><td>22.5</td><td>11.3</td><td>17.5</td></tr><tr><td>Band-weighted XGBoost</td><td>14.3</td><td>18.7</td><td>16.0</td><td>21.8</td><td>11.9</td><td>16.6</td></tr><tr><td>Random forest</td><td>14.7</td><td>20.0</td><td>15.1</td><td>21.9</td><td>12.2</td><td>18.8</td></tr></tbody></table>
<!--/T6-->

![Differences in error between HeatDraft and each comparator with 95% intervals](figures_v3/f8_paired.png)

**Figure 10.** MAE of HeatDraft (γ = 0.45) minus that of each comparator, with 95% intervals from resampling whole publications. Negative values favour HeatDraft. Filled markers have intervals that exclude zero. (a–c) All rows. (d–f) Rows with observed rejection below 20%. Additive trees use γ = 0.45.

The additive trees share the learners, their settings and the row weights with HeatDraft, so they are the closest available test of where the correction enters, although their descriptors and fitting procedure still differ (Section 4.4). Correcting parameters instead of the output gave no resolved change on new membranes and studies and cost accuracy on new molecules. The additive trees also have the lowest equal-band MAE in all three tests. Accuracy alone is therefore no argument for restricting the correction to parameters.

### 6.3 Low rejection and the ranking of membranes

All models overpredict poorly rejected solutes. Errors below 20% rejection are two to five times those above 80% (Figure 11). HeatDraft has the smallest error in this band for new membranes and new studies. On new studies it is 30.3 pp, against 33.8 for the additive trees, 38.0 for the additive network, 39.9 for XGBoost and 41.5 for random forest. The gains over the last three are resolved (Figure 10e), and the gain over the additive trees is not (3.5 pp, −1.4 to 7.9). The band holds 107 observations from 20 studies. Between 60% and 80%, random forest is more accurate than HeatDraft by 6.4 pp on new membranes and 5.5 pp on new studies.

![Error by observed rejection band for seven models in three tests](figures_v3/f9_bands.png)

**Figure 11.** MAE by band of observed rejection. The lowest value in each band is in bold. Numbers below the bands are observations. Additive trees use γ = 0.45.

A smaller error among truly low cases does not mean that a low prediction can be trusted. Figure 12a groups the same predictions by their own value. HeatDraft predicted less than 20% for 62 observations of new studies, and their mean observed rejection was 37%. XGBoost made such a prediction only 14 times, and the mean observed value was 16%. Of the 107 observations that truly lie below 20%, HeatDraft identifies 29, the additive trees 22 and XGBoost 8. HeatDraft also raises 33 false alarms, against 8 and 6. The reference model behaves like HeatDraft, with 31 correct and 28 false.

For choosing a membrane, the order of candidates matters more than the exact value. Figure 12b tests this with pairs of membranes used for one compound in one study. On new studies (1,710 pairs from 31 studies) HeatDraft orders 82% correctly, the reference model 81%, XGBoost 80% and the additive trees 79%. Of these differences only the lead of HeatDraft over the additive trees is resolved (3.5 percentage points, 1.1 to 7.7). When the membrane itself is new (1,598 pairs from 27 studies), the reference model is still correct in 82% of pairs. HeatDraft drops to 77% and the models that learn rejection or its error to between 67% and 72%. The leads of the reference model over HeatDraft (5.2 points, 1.5 to 12.7), the additive trees and XGBoost are resolved. Learning improved the values of the predictions but not the ranking of unfamiliar membranes, for which the unfitted transport model is the best guide.

![Reliability of predictions by predicted band, and share of membrane pairs ranked correctly](figures_v3/f14_reliability.png)

**Figure 12.** (a) Mean observed against mean predicted rejection on new studies, grouped by predicted band. Marker area is proportional to the number of observations. The dashed line shows agreement. (b) Share of membrane pairs ordered correctly for the same compound in the same study, for pairs whose observed rejections differ by at least 10 pp and whose pH differs by at most 0.3.

### 6.4 What each component contributes

Table 7 shows the effect of removing or changing one component at a time. "No learning" sets every coordinate to zero and leaves only the structural differences between the fitted and the reference model (Section S2).

**Table 7.** Change in MAE (pp) when one component of HeatDraft (γ = 0.45) is altered, with 95% intervals over publications. Positive values mean a larger error than the full model.

| Variant | New membranes | New studies | New molecules |
|---|---:|---:|---:|
| Full model, MAE | 13.3 | 13.6 | 12.9 |
| No learning (all coordinates zero) | +0.6 (−1.1 to +2.3) | +1.1 (+0.2 to +2.0) | +1.8 (0.0 to +3.6) |
| Membrane offsets only, no trees | +0.6 (−1.1 to +2.3) | +1.0 (+0.2 to +1.9) | +1.7 (0.0 to +3.5) |
| Trees only, no membrane offsets | +0.1 (0.0 to +0.1) | −0.1 (−0.1 to 0.0) | 0.0 (−0.1 to +0.2) |
| No support factor | +0.1 (−0.1 to +0.3) | 0.0 (−0.1 to +0.1) | −0.1 (−0.2 to 0.0) |
| Extra Trees alone | +0.9 (+0.5 to +1.4) | +0.5 (+0.1 to +0.9) | −0.2 (−0.7 to +0.2) |
| XGBoost alone | −0.2 (−0.7 to +0.2) | 0.0 (−0.4 to +0.3) | +0.8 (+0.4 to +1.2) |
| Corrected category labels | +0.2 (0.0 to +0.3) | −0.1 (−0.2 to 0.0) | −0.1 (−0.3 to 0.0) |

Without trees the error returns to that of the unfitted model. The membrane offsets and the support factor, both introduced as safeguards, have no measurable effect on these tests and could be removed. XGBoost alone is as good as the average of the two tree methods on new membranes and studies but worse on new molecules, and Extra Trees alone shows the opposite pattern.

The run with corrected labels concerns an error in the encoding of membrane material that was found after the benchmark was finished (Section S4). Correcting it changes the MAE by 0.2 pp or less in either direction.

### 6.5 What the corrections do

On new studies the learned coordinates change the prediction by 6.9 pp on average and by 2.1 pp at the median, so a minority of observations receive most of the correction. Solutes that the uncorrected model predicts above 80% are mainly shifted down, and those it predicts below 50% mainly up (Figure 13c).

Applied one at a time (Figure 13a), the largest effects come from the effective size of neutral solutes on NF membranes (1.8 pp on average), the effective size of charged organics (1.4 pp) and the partition coefficient in RO (0.6 pp). Their value on new studies differs (Figure 13b). Removing the neutral size correction raises the error by 0.3 pp and removing the partition correction by 0.2 pp. Removing the size correction for charged organics lowers it by 0.1 pp, so that correction did not transfer between studies.

![Size and value of each learned correction, and where corrections act](figures_v3/f11_learned.png)

**Figure 13.** Learned corrections on new studies. (a) Mean absolute change in predicted rejection when a coordinate is applied alone. (b) Rise in MAE when it is removed from the full set; red marks corrections that increased the error. (c) Total shift against the uncorrected prediction. The 12 largest coordinates are shown.

Pore radius alone shifts these predictions by 0.6 pp on average. In the separate model trained on the base pool of test 4, the fitted radii of 12 commercial membranes stayed within 1% of the registry. This follows from the design and is no evidence that the registry values are right. The validation step rejected every tree update to membrane coordinates in that model, so only the small membrane offsets remained.

### 6.6 Amount and mix of training data

**Fewer studies.** With a quarter of the training publications (about 12 per fold), HeatDraft has an MAE of 14.5 pp on new studies, close to the reference model at 14.7 (Figure 14a). XGBoost, random forest and the additive network are at 18.2 to 19.4 pp, worse than the unfitted transport equations. With all publications they come within 1.1 to 1.8 pp of HeatDraft. When data are scarce the benefit comes from the transport equations, and HeatDraft keeps it, probably because its corrections are limited. The additive trees were not included in this experiment, and each fraction was sampled once per fold.

**Other solute classes.** Table 8 and Figure 14b show the transfer tests. A result on one source can hinge on a few fitting decisions, so every learned model was fitted five times with different random seeds. For HeatDraft the seed changes the inner validation groups as well as the trees.

- **Ions.** Learning helped. The error fell from 23.7 pp with all coordinates at zero to 17.8 pp on average over the five fits. Random forest (14.7 pp) and the additive trees with $\gamma=0$ (15.6 pp) had lower errors, but with seven withheld studies these differences are not resolved.
- **PFAS.** Learning did not help, and it was unstable. With all coordinates at zero the error is 9.0 pp, about the same as for a constant equal to the median of the PFAS training rows (9.2 pp). The five fits ranged from 9.3 to 17.4 pp. The lowest value came from the only fit in which the inner validation rejected every PFAS-specific update. In the other four, updates that reduced the error on the validation studies raised it on the withheld ones. The other learned models had mean errors from 8.0 pp (XGBoost) to 10.6 pp and varied by about 1 pp or less between fits.
- **CECs.** No model was clearly better than a constant. Six of the 120 values are the doubtful zeros described in Section 4.2. Without them the errors of HeatDraft and the reference model fall to 13.4 and 11.6 pp.

![Error against number of training studies, and error on withheld sources with two training pools](figures_v3/f10_data.png)

**Figure 14.** (a) MAE on new studies for three amounts of training data. (b) MAE on the withheld sources after training on the base and expanded pools. Small blue dots are five HeatDraft fits that differ only in the random seed, and the dark bar is their mean. Other markers are means of five fits. Additive trees use γ = 0.45.

**Table 8.** MAE (pp) on withheld sources after training on the base pool (4,606 rows) and the expanded pool (6,921 rows). For learned models the mean of five fits with different random seeds is given, with the range in brackets. The constant is the median of the mixed-ion training rows for ions, of the PFAS training rows for PFAS and of the organic training rows for CECs.

<!--T8-->
<table class="num small"><thead><tr><th rowspan="2">Model</th><th colspan="2" class="g">Ions (353)</th><th colspan="2" class="g">PFAS (645)</th><th colspan="2" class="g">CECs (120)</th></tr><tr><th>Base</th><th>Expanded</th><th>Base</th><th>Expanded</th><th>Base</th><th>Expanded</th></tr></thead><tbody><tr><td>Constant (training median of the class)</td><td>21.1</td><td>21.1</td><td>9.2</td><td>9.2</td><td>15.6</td><td>15.6</td></tr><tr><td>Reference transport</td><td>22.2</td><td>22.2</td><td>12.1</td><td>12.1</td><td>15.4</td><td>15.4</td></tr><tr><td>HeatDraft, all coordinates zero</td><td>23.7</td><td>23.7</td><td>9.0</td><td>9.0</td><td>15.7</td><td>15.7</td></tr><tr><td><b>HeatDraft, γ = 0.45</b></td><td>17.8 (16.5–19.0)</td><td>16.2 (15.8–16.6)</td><td>12.7 (9.3–17.4)</td><td>15.1 (13.6–16.3)</td><td>16.8 (16.3–17.8)</td><td>18.1 (16.6–19.3)</td></tr><tr><td>Additive trees, γ = 0.45</td><td>17.7 (17.2–18.1)</td><td>19.0 (18.4–19.3)</td><td>10.6 (10.4–10.9)</td><td>10.9 (10.7–11.0)</td><td>16.9 (16.8–17.0)</td><td>17.6 (17.2–18.2)</td></tr><tr><td>Additive trees, γ = 0</td><td>15.6 (15.5–15.7)</td><td>17.8 (17.2–18.2)</td><td>9.5 (9.4–9.8)</td><td>10.1 (9.9–10.4)</td><td>16.2 (16.1–16.3)</td><td>16.2 (16.1–16.3)</td></tr><tr><td>Additive network</td><td>18.1 (17.0–19.6)</td><td>18.9 (18.4–19.4)</td><td>9.9 (9.3–10.4)</td><td>10.8 (10.5–11.3)</td><td>15.7 (15.3–16.1)</td><td>16.5 (16.0–17.0)</td></tr><tr><td>XGBoost</td><td>16.6 (15.5–17.4)</td><td>17.5 (17.1–18.1)</td><td>8.0 (7.8–8.2)</td><td>8.3 (7.9–8.9)</td><td>16.4 (16.3–16.6)</td><td>16.2 (15.9–16.4)</td></tr><tr><td>Band-weighted XGBoost</td><td>20.4 (19.4–21.5)</td><td>21.7 (20.7–22.5)</td><td>9.1 (8.8–9.4)</td><td>9.7 (9.5–9.8)</td><td>17.2 (16.9–17.6)</td><td>18.9 (18.4–19.2)</td></tr><tr><td>Random forest</td><td>14.7 (14.4–15.0)</td><td>15.6 (15.5–15.9)</td><td>8.5 (8.4–8.6)</td><td>9.3 (9.1–9.5)</td><td>15.5 (15.4–15.6)</td><td>15.2 (15.1–15.4)</td></tr><tr><td>Neural network</td><td>21.0 (20.4–22.4)</td><td>22.9 (21.4–24.6)</td><td>10.4 (9.9–10.9)</td><td>11.2 (10.3–11.6)</td><td>44.7 (41.8–46.6)</td><td>33.6 (29.3–36.2)</td></tr></tbody></table>
<!--/T8-->

**More data.** The added records, mostly NaCl on RO membranes and salts and dyes on loose NF, tripled the number of training rows below 20% rejection. For HeatDraft the average ion error fell from 17.8 to 16.2 pp. A bootstrap over the seven ion studies does not resolve this change (−11.0 to +5.0 pp for the first pair of fits). The average PFAS error rose from 12.7 to 15.1 pp, less than the spread between fits, and the CEC error from 16.8 to 18.1 pp. Most other models changed by less than 2 pp, more often for the worse. More data from other sources did not improve transfer in general.

### 6.7 Prediction intervals and response to operating conditions

Nominal 80% intervals covered 77% of the ion, 75% of the PFAS and 76% of the CEC observations after training on the base pool, with mean half-widths of 16 to 26 pp (Table S6). With the expanded pool the coverage was 77%, 61% and 73%. The shortfall is expected when new studies differ from those used for calibration.

The fitted model keeps the expected directions for bromoacetic acid on NF270 (Figure S3). Rejection rises with pH above the isoelectric point and falls from 94% to 7% as ionic strength grows from 1 to 200 mM. With pressure it peaks near 5 bar and falls to 25% at 40 bar. The decline comes from the film correction. At 40 bar the reference model computes a flux of about 500 L m$^{-2}$ h$^{-1}$ and $J_w/k_{\rm mt}\approx4$, so the wall concentration is many times the bulk value although the intrinsic rejection keeps rising. Such fluxes are outside normal NF operation, and predictions there are extrapolations.

## 7. Discussion

### 7.1 Correcting parameters or correcting the output

The transport equations themselves brought most of the benefit on new studies. Without any fitting, the reference model had a lower error there than XGBoost and random forest, although neither difference is resolved. Four of the five models that added learning to it improved on it. This agrees with the general case for hybrid models when data are limited (von Stosch et al., 2014).

Where the learned correction enters made less difference than expected. With the same tree learners and weights, correcting 19 parameters and correcting the output gave similar errors on new studies. Correcting the output was better for new molecules. HeatDraft can only express changes that its parameters allow in fixed equations, and a regressor that sees close analogues on the same membrane has no such restriction.

The restriction also affects traceability, ranking and stability. The predictions remain solutions of the transport equations, so a correction can be traced to a parameter and its value inspected, as in Section 6.5. On new studies the order of membranes was preserved better than by the additive trees, by about 4 percentage points. The 5-point difference on new membranes is not resolved. On PFAS, HeatDraft was the least stable of all learned models. Bounds on parameters do not bound the error, because a small change in an effective radius can move a solute from excluded to admitted.

Which approach to use depends on the question. For a compound with analogues already measured on the membrane of interest, a tree model trained on those data is the better tool. For ranking unfamiliar membranes, the unfitted transport model is enough and was the most reliable. HeatDraft is preferable where a new study is to be predicted and the reason for the prediction matters.

### 7.2 Ions and PFAS

The reference model overpredicts the rejection of the withheld ions by 19 pp on average, mostly for poorly rejected ions. Its equations treat each ion as a tracer in a 1:1 electrolyte. In a real salt mixture, ions are coupled by electroneutrality, and a well-retained divalent ion can drive a monovalent one through the membrane until its rejection becomes negative (Yaroshchuk, 2008). Partial loss of the hydration shell in narrow pores also depends on the ion (Richards et al., 2012). The fitted model can imitate these effects only by changing an effective radius, charge or affinity. This is a plausible reason why random forest, which is free of the tracer assumption, had a lower error, but the present tests do not prove it.

Most PFAS are rejected above 80%, so a constant is hard to beat, and none of the 645 test rows lies below 20%. High rejection of anionic PFAS is well documented for NF (Steinle-Darling and Reinhard, 2008), and a model adds value mainly if it can identify the exceptions. The PFAS coordinates are chosen on a handful of validation studies in which almost every value is high, so a small gain there says little about new studies. Leaving these coordinates at zero is the safer setting until more low-rejection data exist. Our tests also omit censored PFAS values, reported only as above a detection-limited rejection. Models that account for them use more of the available information (Tomsovic et al., 2026).

### 7.3 How much of the error lies in the records

Laboratories that test the same compound on the same membrane sometimes disagree widely. The primary dataset contains 98 compound–membrane combinations reported by more than one publication. For carbamazepine on NF270, study means run from 6% to 87%.

The size of this effect can be estimated from observations with nearly the same recorded conditions. In 48 pairs of publications, covering 45 combinations, pH agrees within 0.1 and pressure within 10%. Half of these pairs differ by less than 1.5 pp, in some cases perhaps because the same measurement was reported twice. The rest include large differences, and the average is 9.6 pp. A model that knows only the solute, the membrane name, pH and pressure must give both members of a pair nearly the same value. Its mean absolute error over the two is then at least half their difference, or 4.8 pp on average. HeatDraft's error on the same observations is 15.2 pp (Figure 15a). About a third of the error on these observations is therefore beyond any model restricted to those four inputs. The estimate rests on few pairs and on compounds popular enough to be measured twice.

![Half the difference between studies compared with model error on the same observations, and the largest disagreements](figures_v3/f12_between.png)

**Figure 15.** (a) Cumulative distributions over 48 pairs of publications that report the same compound and membrane at nearly the same pH and pressure: half the difference between the two studies, which is the smallest possible mean error of a model that cannot tell them apart, and the mean error of HeatDraft on the same observations. (b) Study means for the largest disagreements when pH may differ by one unit and pressure by a factor of two. Each point is one publication.

Variation between coupons, unreported salinity and cross-flow, short tests with adsorbing compounds and analytical error can all contribute, and the data do not separate them. Reporting water flux, salinity, temperature, cross-flow velocity, test duration and the NaCl rejection of the coupon would allow this. All but the last are already inputs of the transport model.

### 7.4 Limitations

**Physics.** The model contains no coupled ion transport, no swelling of the pore with pH or salinity, no fouling and no recovery along a module. Passage is limited to one, so negative rejection cannot be predicted; the limit was active for one primary observation. The Donnan and dielectric terms use the average charge of a partly ionized solute, which is inaccurate near its $\mathrm{p}K_a$ and concerns about 12% of the primary rows. The Stokes radius stands in for the Born radius. The wall osmotic pressure assumes complete salt retention at the wall. Several constants are assumptions (Table 2). Pressure-induced narrowing of the pore lacks direct support.

**Inputs.** Registry properties replace coupon properties. For the primary dataset, salinity, temperature and hydrodynamics are defaults, so errors in them are absorbed by the learned coordinates. A coordinate fitted under these conditions should not be read as a membrane property.

**Evaluation.** The splits were reused during development of HeatDraft, which favours it over comparators that were not tuned. The additive tree comparison and the reliability and ranking tests were added after the benchmark was complete. Many differences were examined without correction for multiple comparisons, so single intervals that narrowly exclude zero carry little weight. Publications are matched by citation text. The bootstrap reflects which studies were sampled but not the variation from refitting. Over three fits with different seeds, the MAE of HeatDraft was 12.9 to 13.3 pp on new membranes, 13.6 to 13.9 on new studies and 12.9 to 13.1 on new molecules. This spread is smaller than most differences in Table 6 but not negligible beside them.

### 7.5 Use in practice

The tests support two uses. The first is ranking candidate membranes for a compound, where the unfitted model ordered about four of five pairs that differ by at least 10 pp correctly, for new studies and new membranes alike. The second is planning measurements. The model shows which mechanism controls a prediction. A high predicted rejection that rests on charge calls for tests across pH and salinity, and one that rests on size calls for a neutral tracer of similar radius to check the effective pore size of the coupon. Where film effects dominate, flux and mixing must match between tests.

Individual predicted values are less reliable than the ranking. The average error is about 13 pp for organic contaminants, 25 to 30 pp for those that are poorly rejected and larger still for poorly rejected ions. More than half of the predictions below 20% were wrong, so a predicted low rejection should be confirmed by measurement. The intervals of Section 6.7 are too optimistic to support a treatment guarantee, and the model does not replace a pilot test.

## 8. Conclusions

This work asked when correcting the parameters of a transport model predicts solute rejection better than learning rejection directly, and what limits both.

1. **Transport calculation.** With literature and registry values alone, the nine-stage model predicted 1,501 observations of organic contaminants with an MAE of 14.7 pp, against 18 to 19 pp for a constant. Making the pores nearly uniform raised the error to 16.2 pp, so the spread of pore sizes has to be part of the model.
2. **Learning restricted to parameters.** Nineteen bounded coordinates, fitted to targets derived from the solver's sensitivities, lowered the error by 1.1 pp on new studies and 1.8 pp on new molecules. On new membranes the reduction of 0.7 pp was within its uncertainty. The largest corrections were to effective solute size.
3. **Comparison on unseen cases.** HeatDraft had the lowest average error on new studies (13.6 pp) and new membranes (13.3 pp), but its lead over the best alternatives was not resolved. The same tree learners applied to the output did as well on new studies and better on new molecules. Below 20% rejection HeatDraft had the smallest error for new membranes and new studies, at the cost of more false low predictions. It ordered 82% of membrane pairs correctly on new studies. For new membranes the unfitted model ranked best, with 82% against 77%.
4. **Limits.** Where two studies report the same compound and membrane at nearly the same pH and pressure, about a third of the model's error on those observations could not be removed by any model using those inputs. Adding 2,315 observations from other sources gave no resolved improvement. Parameter learning lowered the error for ions but not for PFAS, where results changed strongly between refits.

The transport equations carry most of the predictive value when the study or membrane is new. Learning parameters inside them keeps predictions traceable and does not make them generally more accurate than correcting the output. For new molecules on familiar membranes, direct learning is the better choice.

Two pieces of further work are most needed. One is a prospective test on measurements made after the model is fixed, with flux, salinity and NaCl rejection recorded for every coupon. The other is to replace the tracer treatment of ions with a coupled multicomponent solution in the same framework and to see how much of the ion error it removes.

## Data and code availability

Public data sources are linked in the references. The primary compilation, the model code and the scripts for all tests, tables and figures are in the project folder (Section S7). Row-level predictions are stored with the runs and are not part of the version-controlled repository. A citable archive has not yet been deposited.

## Nomenclature

| Symbol | Meaning | Symbol | Meaning |
|---|---|---|---|
| $A$ | water permeance, m Pa$^{-1}$ s$^{-1}$ | $V_b$ | molar volume at the boiling point, cm$^3$ mol$^{-1}$ |
| $A,B,E,S,V$ | Abraham solute descriptors (Section S2 only) | $w_k$ | weight of route $k$ |
| $a_{ij}$ | allowance of coordinate $j$ | $X_d$ | fixed membrane charge, mol m$^{-3}$ |
| $B$ | solute permeability, m s$^{-1}$ | $\bar z,\ z_{\rm rms}$ | mean and root-mean-square charge |
| $c_b,\ c_m,\ c_p$ | bulk, wall and permeate concentration | $\alpha_j$ | fraction of protonation state $j$ |
| $D_\infty,\ D_m$ | diffusivity in water, in polymer, m$^2$ s$^{-1}$ | $\beta$ | counter-ion factor |
| $d_j,\ \delta_j$ | bounded and raw learned coordinate | $\gamma$ | exponent of the band weights |
| $E_c$ | compaction modulus, Pa | $\delta_m$ | active-layer thickness, m |
| $e,\ F,\ k_B$ | elementary charge, Faraday and Boltzmann constants | $\varepsilon_0$ | vacuum permittivity |
| $I$ | ionic strength, mol m$^{-3}$ | $\varepsilon_b,\ \varepsilon_p,\ \varepsilon^*$ | relative permittivity: bulk, pore, wall layer |
| $J_w$ | water flux, m s$^{-1}$ | $\zeta$ | zeta potential, V |
| $K_c,\ K_d$ | hindrance factors, convection and diffusion | $\lambda$ | $r_e/r_p$ |
| $K_m$ | membrane–water partition coefficient | $\lambda_D$ | Debye length, m |
| $k_{\rm mt}$ | mass-transfer coefficient, m s$^{-1}$ | $\pi_b$ | bulk osmotic pressure, Pa |
| $L_j$ | limit of coordinate $j$ | $\sigma^*$ | geometric spread of pore radii |
| $\ell_p$ | pore length per porosity, m | $\Phi_s,\ \Phi_D,\ \Phi_B,\ \Phi_{\rm im},\ \Phi_{\rm aff}$ | partition factors: steric, Donnan, Born, image, affinity |
| $P,\ \bar P$ | passage of one pore, of the distribution | CEC | contaminant of emerging concern |
| $p_{\rm def}$ | defect passage | MAE | mean absolute error |
| $R_g$ | gas constant | $S(x)$ | logistic function |
| $R,\ R_{\rm int}$ | apparent and intrinsic rejection | NF, RO | nanofiltration, reverse osmosis |
| $r_e,\ r_s$ | entry and Stokes radius, m | PFAS | per- and polyfluoroalkyl substances |
| $r_p,\ r_{p,0}$ | pore radius under pressure, uncompacted, m | pp | percentage points |

## References

- Abraham, M. H. (1993). Scales of solute hydrogen-bonding: Their construction and application to physicochemical and biochemical processes. *Chemical Society Reviews*, 22(2), 73. [Article](https://doi.org/10.1039/CS9932200073)
- Angelopoulos, A. N., & Bates, S. (2023). Conformal prediction: A gentle introduction. *Foundations and Trends in Machine Learning*, 16(4), 494–591. [Article](https://doi.org/10.1561/2200000101)
- Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2023). Conformal prediction beyond exchangeability. *The Annals of Statistics*, 51(2), 816–845. [Article](https://doi.org/10.1214/23-AOS2276)
- Bellona, C., Drewes, J. E., Xu, P., & Amy, G. (2004). Factors affecting the rejection of organic solutes during NF/RO treatment—a literature review. *Water Research*, 38(12), 2795–2809. [Article](https://doi.org/10.1016/j.watres.2004.03.034)
- Beven, K. (2006). A manifesto for the equifinality thesis. *Journal of Hydrology*, 320(1–2), 18–36. [Article](https://doi.org/10.1016/j.jhydrol.2005.07.007)
- Bowen, W. R., & Mukhtar, H. (1996). Characterisation and prediction of separation performance of nanofiltration membranes. *Journal of Membrane Science*, 112(2), 263–274. [Article](https://doi.org/10.1016/0376-7388%2895%2900302-9)
- Bowen, W. R., & Welfoot, J. S. (2002a). Modelling the performance of membrane nanofiltration—critical assessment and model development. *Chemical Engineering Science*, 57(7), 1121–1137. [Article](https://doi.org/10.1016/S0009-2509%2801%2900413-4)
- Bowen, W. R., & Welfoot, J. S. (2002b). Modelling of membrane nanofiltration—pore size distribution effects. *Chemical Engineering Science*, 57(8), 1393–1407. [Article](https://doi.org/10.1016/S0009-2509%2801%2900412-2)
- Bowen, W. R., Mohammad, A. W., & Hilal, N. (1997). Characterisation of nanofiltration membranes for predictive purposes—use of salts, uncharged solutes and atomic force microscopy. *Journal of Membrane Science*, 126(1), 91–105. [Article](https://doi.org/10.1016/S0376-7388%2896%2900276-1)
- Branco, P., Torgo, L., & Ribeiro, R. P. (2016). A survey of predictive modeling on imbalanced domains. *ACM Computing Surveys*, 49(2), 1–50. [Article](https://doi.org/10.1145/2907070)
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. [Article](https://doi.org/10.1023/A:1010933404324)
- Brian, P. L. T. (1965). Concentration polarization in reverse osmosis desalination with variable flux and incomplete salt rejection. *Industrial & Engineering Chemistry Fundamentals*, 4(4), 439–445. [Article](https://doi.org/10.1021/i160016a014)
- Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11, 2079–2107. [Article](https://jmlr.org/papers/v11/cawley10a.html)
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794. [Article](https://doi.org/10.1145/2939672.2939785)
- Childress, A. E., & Elimelech, M. (2000). Relating nanofiltration membrane performance to membrane charge (electrokinetic) characteristics. *Environmental Science & Technology*, 34(17), 3710–3716. [Article](https://doi.org/10.1021/es0008620)
- Davenport, D. M., Ritt, C. L., Verbeke, R., Dickmann, M., Egger, W., Vankelecom, I. F. J., & Elimelech, M. (2020). Thin film composite membrane compaction in high-pressure reverse osmosis. *Journal of Membrane Science*, 610, 118268. [Article](https://doi.org/10.1016/j.memsci.2020.118268)
- Davies, C. W. (1938). The extent of dissociation of salts in water. Part VIII. An equation for the mean ionic activity coefficient of an electrolyte in water, and a revision of the dissociation constants of some sulphates. *Journal of the Chemical Society*, 2093–2098. [Article](https://doi.org/10.1039/JR9380002093)
- Dechadilok, P., & Deen, W. M. (2006). Hindrance factors for diffusion and convection in pores. *Industrial & Engineering Chemistry Research*, 45(21), 6953–6959. [Article](https://doi.org/10.1021/ie051387n)
- Efron, B., & Morris, C. (1975). Data analysis using Stein's estimator and its generalizations. *Journal of the American Statistical Association*, 70(350), 311–319. [Article](https://doi.org/10.1080/01621459.1975.10479864)
- Endo, S., & Goss, K.-U. (2014). Applications of polyparameter linear free energy relationships in environmental chemistry. *Environmental Science & Technology*, 48(21), 12477–12491. [Article](https://doi.org/10.1021/es503369t)
- Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning*, 63(1), 3–42. [Article](https://doi.org/10.1007/s10994-006-6226-1)
- Grahame, D. C. (1947). The electrical double layer and the theory of electrocapillarity. *Chemical Reviews*, 41(3), 441–501. [Article](https://doi.org/10.1021/cr60130a002)
- Hayduk, W., & Laudie, H. (1974). Prediction of diffusion coefficients for nonelectrolytes in dilute aqueous solutions. *AIChE Journal*, 20(3), 611–615. [Article](https://doi.org/10.1002/aic.690200329)
- Heiranian, M., Fan, H., Wang, L., Lu, X., & Elimelech, M. (2023). Mechanisms and models for water transport in reverse osmosis membranes: History, critical assessment, and recent developments. *Chemical Society Reviews*, 52(24), 8455–8480. [Article](https://doi.org/10.1039/D3CS00395G)
- Hu, A., Wei, X., Liu, Y., Zhang, K., Wang, X., Zhai, C., Duan, L., Lu, D., Van der Bruggen, B., Xia, S., & Tang, C. Y. (2026). Optimizing ternary preparation parameters of thin-film nanocomposite membranes for tailored selectivity via interpretable machine learning. *Environmental Science & Technology*, 60(17), 12978–12991. [Article](https://doi.org/10.1021/acs.est.5c17147) · [Supplementary data](https://doi.org/10.1021/acs.est.5c17147.s002)
- Jeong, N., Chung, T.-h., & Tong, T. (2021). Predicting micropollutant removal by reverse osmosis and nanofiltration membranes: Is machine learning viable? *Environmental Science & Technology*, 55(16), 11348–11359. [Article](https://doi.org/10.1021/acs.est.1c04041)
- Jeong, N., Epsztein, R., Wang, R., Park, S., Lin, S., & Tong, T. (2023). Exploring the knowledge attained by machine learning on ion transport across polyamide membranes using explainable artificial intelligence. *Environmental Science & Technology*, 57(46), 17851–17862. [Article](https://doi.org/10.1021/acs.est.2c08384) · [Supplementary data](https://doi.org/10.1021/acs.est.2c08384.s002)
- Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804. [Article](https://doi.org/10.1016/j.patter.2023.100804)
- Kimura, K., Amy, G., Drewes, J., & Watanabe, Y. (2003). Adsorption of hydrophobic compounds onto NF/RO membranes: An artifact leading to overestimation of rejection. *Journal of Membrane Science*, 221(1–2), 89–101. [Article](https://doi.org/10.1016/S0376-7388%2803%2900248-5)
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free predictive inference for regression. *Journal of the American Statistical Association*, 113(523), 1094–1111. [Article](https://doi.org/10.1080/01621459.2017.1307116)
- Levenberg, K. (1944). A method for the solution of certain non-linear problems in least squares. *Quarterly of Applied Mathematics*, 2(2), 164–168. [Article](https://doi.org/10.1090/qam/10666)
- Luo, Y., Guo, W., Ngo, H. H., Nghiem, L. D., Hai, F. I., Zhang, J., Liang, S., & Wang, X. C. (2014). A review on the occurrence of micropollutants in the aquatic environment and their fate and removal during wastewater treatment. *Science of the Total Environment*, 473–474, 619–641. [Article](https://doi.org/10.1016/j.scitotenv.2013.12.065)
- Marquardt, D. W. (1963). An algorithm for least-squares estimation of nonlinear parameters. *Journal of the Society for Industrial and Applied Mathematics*, 11(2), 431–441. [Article](https://doi.org/10.1137/0111030)
- Nghiem, L. D., Schäfer, A. I., & Elimelech, M. (2005). Pharmaceutical retention mechanisms by nanofiltration membranes. *Environmental Science & Technology*, 39(19), 7698–7705. [Article](https://doi.org/10.1021/es0507665)
- Psichogios, D. C., & Ungar, L. H. (1992). A hybrid neural network-first principles approach to process modeling. *AIChE Journal*, 38(10), 1499–1511. [Article](https://doi.org/10.1002/aic.690381003)
- Richards, L. A., Schäfer, A. I., Richards, B. S., & Corry, B. (2012). The importance of dehydration in determining ion transport in narrow pores. *Small*, 8(11), 1701–1709. [Article](https://doi.org/10.1002/smll.201102056)
- Ritt, C. L., Stassin, T., Davenport, D. M., DuChanois, R. M., Nulens, I., Yang, Z., Ben-Zvi, A., Segev-Mark, N., Elimelech, M., Tang, C. Y., Ramon, G. Z., Vankelecom, I. F. J., & Verbeke, R. (2022). The Open Membrane Database: Synthesis–structure–performance relationships of reverse osmosis membranes. *Journal of Membrane Science*, 641, 119927. [Article](https://doi.org/10.1016/j.memsci.2021.119927) · [Database repository](https://github.com/Open-Membrane-Database/membranes)
- Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort, J. J., Schröder, B., Thuiller, W., Warton, D. I., Wintle, B. A., Hartig, F., & Dormann, C. F. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929. [Article](https://doi.org/10.1111/ecog.02881)
- Schock, G., & Miquel, A. (1987). Mass transfer and pressure loss in spiral wound modules. *Desalination*, 64, 339–352. [Article](https://doi.org/10.1016/0011-9164%2887%2990107-X)
- Schwarzenbach, R. P., Escher, B. I., Fenner, K., Hofstetter, T. B., Johnson, C. A., von Gunten, U., & Wehrli, B. (2006). The challenge of micropollutants in aquatic systems. *Science*, 313(5790), 1072–1077. [Article](https://doi.org/10.1126/science.1127291)
- Spiegler, K. S., & Kedem, O. (1966). Thermodynamics of hyperfiltration (reverse osmosis): Criteria for efficient membranes. *Desalination*, 1(4), 311–326. [Article](https://doi.org/10.1016/S0011-9164%2800%2980018-1)
- Steinle-Darling, E., & Reinhard, M. (2008). Nanofiltration for trace organic contaminant removal: Structure, solution, and membrane fouling effects on the rejection of perfluorochemicals. *Environmental Science & Technology*, 42(14), 5292–5297. [Article](https://doi.org/10.1021/es703207s)
- Šurlan, J., Galinha, C. F., Maravić, N., Brazinha, C., Antić, I., Živančev, J., Đurišić-Mladenović, N., Šereš, Z., & Crespo, J. (2025b). Raw and analyzed data for manuscript “Pharmaceuticals, Pesticides, and Poly- and Perfluoroalkyl Substances at Surface Water Occurrence Levels—Impact of Compound Specific Physicochemical Properties on Nanofiltration and Reverse Osmosis Processes” [Data set]. Zenodo. [Data set](https://doi.org/10.5281/zenodo.17732831)
- Šurlan, J., Galinha, C. F., Maravić, N., Brazinha, C., Antić, I., Živančev, J., Đurišić-Mladenović, N., Šereš, Z., & Crespo, J. G. (2025a). Pharmaceuticals, pesticides, and poly- and perfluoroalkyl substances at surface water occurrence levels—impact of compound specific physicochemical properties on nanofiltration and reverse osmosis processes. *Membranes*, 15(12), 358. [Article](https://doi.org/10.3390/membranes15120358)
- Sutzkover, I., Hasson, D., & Semiat, R. (2000). Simple technique for measuring the concentration polarization level in a reverse osmosis system. *Desalination*, 131(1–3), 117–127. [Article](https://doi.org/10.1016/S0011-9164%2800%2990012-2)
- Tomsovic, Y., Gu, S., Doudrick, K., & Straub, A. P. (2026). Mechanistic insights into PFAS rejection in nanofiltration and reverse osmosis from data-driven analysis. *Environmental Science & Technology*, 60(18), 13711–13723. [Article](https://doi.org/10.1021/acs.est.6c02287) · [Supplementary data](https://doi.org/10.1021/acs.est.6c02287.s002)
- Tsai, W.-P., Feng, D., Pan, M., Beck, H., Lawson, K., Yang, Y., Liu, J., & Shen, C. (2021). From calibration to parameter learning: Harnessing the scaling effects of big data in geoscientific modeling. *Nature Communications*, 12, 5988. [Article](https://doi.org/10.1038/s41467-021-26107-z)
- Van Buggenhout, S., Ignacz, G., Caspers, S., Dhondt, R., Lenaerts, M., Lenaerts, N., … Verbeke, R. (2025). Open and FAIR data for nanofiltration in organic media: A unified approach. *Journal of Membrane Science*, 713, 123356. [Article](https://doi.org/10.1016/j.memsci.2024.123356) · [Archived snapshot](https://github.com/Liubo-520/OSN-HiFT/blob/main/data/raw/external/OMD_SRNF_2026-10-23.csv)
- Verliefde, A. R. D., Cornelissen, E. R., Heijman, S. G. J., Hoek, E. M. V., Amy, G. L., Van der Bruggen, B., & van Dijk, J. C. (2009). Influence of solute-membrane affinity on rejection of uncharged organic solutes by nanofiltration membranes. *Environmental Science & Technology*, 43(7), 2400–2406. [Article](https://doi.org/10.1021/es803146r)
- Verliefde, A. R. D., Cornelissen, E. R., Heijman, S. G. J., Verberk, J. Q. J. C., Amy, G. L., Van der Bruggen, B., & van Dijk, J. C. (2008). The role of electrostatic interactions on the rejection of organic solutes in aqueous solutions with nanofiltration. *Journal of Membrane Science*, 322(1), 52–66. [Article](https://doi.org/10.1016/j.memsci.2008.05.022)
- von Stosch, M., Oliveira, R., Peres, J., & Feyo de Azevedo, S. (2014). Hybrid semi-parametric modeling in process systems engineering: Past, present and future. *Computers & Chemical Engineering*, 60, 86–101. [Article](https://doi.org/10.1016/j.compchemeng.2013.08.008)
- Wang, H., Zeng, J., Dai, R., & Wang, Z. (2024). Understanding rejection mechanisms of trace organic contaminants by polyamide membranes via data-knowledge codriven machine learning. *Environmental Science & Technology*, 58(13), 5878–5888. [Article](https://doi.org/10.1021/acs.est.3c08523) · [Supplementary data](https://doi.org/10.1021/acs.est.3c08523.s001)
- Wang, R., & Lin, S. (2021). Pore model for nanofiltration: History, theoretical framework, key predictions, limitations, and prospects. *Journal of Membrane Science*, 620, 118809. [Article](https://doi.org/10.1016/j.memsci.2020.118809)
- Wijmans, J. G., & Baker, R. W. (1995). The solution-diffusion model: A review. *Journal of Membrane Science*, 107(1–2), 1–21. [Article](https://doi.org/10.1016/0376-7388%2895%2900102-I)
- Yangali-Quintanilla, V., Sadmani, A., McConville, M., Kennedy, M., & Amy, G. (2010). A QSAR model for predicting rejection of emerging contaminants (pharmaceuticals, endocrine disruptors) by nanofiltration membranes. *Water Research*, 44(2), 373–384. [Article](https://doi.org/10.1016/j.watres.2009.06.054)
- Yangali-Quintanilla, V., Verliefde, A., Kim, T.-U., Sadmani, A., Kennedy, M., & Amy, G. (2009). Artificial neural network models based on QSAR for predicting rejection of neutral organic compounds by polyamide nanofiltration and reverse osmosis membranes. *Journal of Membrane Science*, 342(1–2), 251–262. [Article](https://doi.org/10.1016/j.memsci.2009.06.048)
- Yaroshchuk, A. E. (2000). Dielectric exclusion of ions from membranes. *Advances in Colloid and Interface Science*, 85(2–3), 193–230. [Article](https://doi.org/10.1016/S0001-8686%2899%2900021-4)
- Yaroshchuk, A. E. (2001). Non-steric mechanisms of nanofiltration: Superposition of Donnan and dielectric exclusion. *Separation and Purification Technology*, 22–23, 143–158. [Article](https://doi.org/10.1016/S1383-5866%2800%2900159-3)
- Yaroshchuk, A. E. (2008). Negative rejection of ions in pressure-driven membrane processes. *Advances in Colloid and Interface Science*, 139(1–2), 150–173. [Article](https://doi.org/10.1016/j.cis.2008.01.004)
- Zhang, Y., Han, B., Song, Q., Jin, S., Lu, Z., Lu, S., Zhang, X., Zhang, Y., & Li, D. (2025). Revealing key structural and operating parameters on salt/dye separation of loose nanofiltration membrane by ensemble machine learning. *Journal of Membrane Science*, 732, 124274. [Article](https://doi.org/10.1016/j.memsci.2025.124274) · [Data repository](https://github.com/yuanjiZhang717/loose-nanofiltration)
- Zhao, Z., Wu, M., Lu, D., Kong, Z., Ye, Z., Liang, L., & Zhang, L. (2026). A physics-informed machine learning framework for understanding the rejection mechanism of hydrophilic micropollutants in polyamide membranes. *Journal of Membrane Science*, 740, 124925. [Article](https://doi.org/10.1016/j.memsci.2025.124925)

## Supporting information

### S1. Input checks, limits and defaults

**Identity.** Structures are read as canonical SMILES. Salt counter-ions and hydrates are removed and documented errors repaired. A reported molar mass $M$ must agree with the structure within the larger of 5 Da and 10%.

**Admissible range.** The model returns no prediction for pH outside 0–14, temperature outside 273–353 K, molar mass outside 5–2,000 Da, ionic strength above 6 M, flux above $5\times10^{-3}$ m s$^{-1}$ or pressure above 15 MPa. These are computational limits. The range in which accuracy was tested is that of the datasets.

**Defaults.** Missing temperature is set to 298.15 K, ionic strength to 10 mol m$^{-3}$ and divalent cations to zero. Missing cross-flow velocity takes the value in Table S1. A missing contact angle is set to 55° and a missing zeta potential to −20 mV. The added aqueous records also use nominal pH 7, and nominal pressure and feed concentration where the source gives none.

**Diffusivity.** A reported value is tested in m² s$^{-1}$ and in cm² s$^{-1}$. The reading closer to the Hayduk and Laudie (1974) estimate, $D=1.326\times10^{-8}\mu^{-1.14}V_b^{-0.589}$ m² s$^{-1}$ with $\mu$ in cP and $V_b$ in cm³ mol$^{-1}$, is accepted if it lies within a factor of 1.75. Otherwise the estimate itself is used.

### S2. Transport relations not given in the main text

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

### S3. Feed and hydraulic calculations

Figures S1 and S2 show the intermediate quantities of Stages 1 to 4 for stated inputs.

![Temperature, speciation and screening calculations](figures_v3/fig_feed_state.png)

**Figure S1.** Feed-state calculations. (a) Diffusivity and Stokes radius against temperature. (b) Ionized fraction of an acid with $\mathrm{p}K_a$ 4.5. (c) Charge descriptors of an ampholyte with $\mathrm{p}K_a$ 3 and 9. (d) Debye length.

![Compaction, membrane charge, water flux and osmotic polarization](figures_v3/fig_membrane_hydraulics.png)

**Figure S2.** Membrane and hydraulic calculations. (a) Relative pore radius under pressure. (b) Fixed charge for $r_p=0.42$ nm, zeta potential −20 mV and isoelectric point 4. (c, d) Water flux and wall osmotic pressure for a tight NF membrane ($A_{25}=5$ L m$^{-2}$ h$^{-1}$ bar$^{-1}$) in 75 mM of a 1:1 salt. At 14 bar, polarization lowers the flux from 60.5 to 48.5 L m$^{-2}$ h$^{-1}$ at 0.15 m s$^{-1}$ and to 52.7 at 0.50 m s$^{-1}$.

### S4. Learning procedure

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

### S5. Comparator settings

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

### S6. Prediction intervals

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

### S7. Files and reproduction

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
