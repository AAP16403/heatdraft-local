# Bounded parameter learning in a transport model for predicting solute rejection by nanofiltration and reverse osmosis membranes

## Abstract

Predicting how well a nanofiltration (NF) or reverse osmosis (RO) membrane rejects a contaminant is hardest for untested combinations and for poorly rejected solutes, which are rare in published data. This work asks in which situations correcting the parameters of a transport model predicts rejection better than learning rejection directly. The model, HeatDraft, computes rejection in nine stages, from solute size and speciation through pore exclusion to concentration polarization. Tree ensembles adjust 19 bounded physical parameters, and nothing is added to the predicted rejection. It was compared with direct regression and with an additive model that uses the same learners and fitting procedure but corrects the predicted rejection. Whole membranes, studies or molecules were withheld from 1,501 observations of organic contaminants, and every learned model was fitted five times. The transport model without learning had a mean absolute error of 14.6 percentage points (pp) on new studies. HeatDraft reached 13.8 pp and the additive model 13.2 pp, a difference within statistical uncertainty. On new membranes the two were close (13.3 and 13.6 pp). XGBoost and random forest had 15.1 pp. For new molecules on familiar membranes the additive model was better (11.0 against 12.6 pp). Parameter learning lowered the error on withheld ion studies, although random forest was more accurate there. For per- and polyfluoroalkyl substances (PFAS) parameter learning raised the error from 9.0 to 14.3 pp, while the additive model stayed at 9.8 pp. No model ordered membranes better than the molecular-weight cut-off on the data sheet. Correcting parameters thus gave no resolved gain in average accuracy over correcting the output by the same procedure. Its benefit is that each correction belongs to a named physical quantity and can be inspected. The transport equations themselves were most useful when the study or the membrane was new.

**Keywords:** nanofiltration, reverse osmosis, solute rejection, transport model, hybrid modelling, parameter learning, grouped validation, PFAS

## 1. Introduction

Conventional wastewater treatment removes many pharmaceuticals, pesticides and industrial chemicals only partly, and trace contaminants of this kind are now found widely in surface water (Schwarzenbach et al., 2006; Luo et al., 2014). Nanofiltration (NF) and reverse osmosis (RO) can remove a large share of them, but the share depends on the solute, the membrane and the water (Bellona et al., 2004). In the data used here, the median rejection of caffeine is 56% on the NF membrane NF270 and 93% on NF90. Rejection of sulfamethoxazole on NF270 ranges from about 10% to 95% between studies. A designer choosing a membrane for a new contaminant therefore needs a prediction for a combination that nobody has tested.

The consequence of a wrong prediction depends on where it falls. At a fixed feed concentration, an error between 95% and 99% rejection changes the permeate concentration fivefold, and an error that turns 20% into 70% changes the choice of process. Poorly rejected compounds are also the rare cases in published data. Between 52% and 83% of the observations in the six datasets assembled for this work lie above 80% rejection.

### 1.1 What existing approaches leave open

Transport models describe how size, charge and dielectric effects exclude a solute from a pore or a polymer. The Donnan–steric pore model and its extension with dielectric exclusion are the standard description for NF (Bowen and Mukhtar, 1996; Bowen et al., 1997; Bowen and Welfoot, 2002a; Yaroshchuk, 2001), and solution–diffusion is widely used for solutes in RO membranes (Wijmans and Baker, 1995), although its account of water transport is debated (Heiranian et al., 2023). Each term has a physical meaning, so a prediction can be inspected. The drawback is the inputs. Effective pore radius, fixed charge and pore permittivity are usually fitted to rejection data for one membrane and one set of conditions (Wang and Lin, 2021). Studies that screen contaminants seldom report them.

Statistical models avoid that need by learning rejection directly from descriptors of the solute, membrane and operation. Early quantitative structure–activity models for NF and RO (Yangali-Quintanilla et al., 2009, 2010) have been followed by tree ensembles and neural networks for organic micropollutants (Jeong et al., 2021; Wang et al., 2024; Zhao et al., 2026), ions (Jeong et al., 2023) and per- and polyfluoroalkyl substances, PFAS (Tomsovic et al., 2026). Their reported accuracy depends strongly on how the test data are chosen. If rows from one paper, or one compound, appear in both training and test sets, the score measures recall of familiar cases (Jeong et al., 2021; Kapoor and Narayanan, 2023). Splits that hold out whole groups give a fairer estimate of performance on new ones (Roberts et al., 2017).

Hybrid models combine the two. The simplest form adds a learned correction to the output of a physical model. A second form, used in process engineering since Psichogios and Ungar (1992) and reviewed by von Stosch et al. (2014), lets the learned part supply uncertain parameters while the physical equations still compute the output. Tsai et al. (2021) showed with hydrological models that learning parameters through a differentiable simulator can extrapolate better than site-by-site calibration. For NF and RO it remains open whether learned parameters transfer to membranes, studies and compounds outside the training data better than learned rejections or learned corrections of the output. Many comparisons also change the learner, the descriptors and the place of the correction at the same time, so the effect of the last cannot be seen. And an average dominated by highly rejected cases can hide where a gain or loss occurs.

### 1.2 Aim and objectives

The model developed here is called HeatDraft. It is used to find out in which situations correcting the parameters of a transport model predicts rejection better than learning rejection directly. The work has four objectives.

1. **Build a transport calculation that runs on the inputs published studies report.** It must go from structure, membrane name and operating conditions to rejection through explicit intermediate quantities (Sections 2 and 6.1).
2. **Restrict learning to named physical parameters.** Every learned quantity is a bounded change to a parameter in the transport equations. No learned term is added to the predicted rejection (Section 3).
3. **Test on membranes, studies and compounds withheld from training.** Errors are reported by rejection band and differences between models with their uncertainty. The ranking of membranes is tested as well as the values, also against rules that use only the data sheet (Sections 4 and 6).
4. **Identify what limits accuracy.** We examine the learned components, the amount and mix of training data and the disagreement between laboratories, and discuss the physics the model omits (Sections 6 and 7).

The scope is the apparent rejection of a dissolved solute in a clean-membrane laboratory test. Fouling, membrane ageing, module-scale recovery and cost are outside it. Section 5 summarizes the earlier versions from which the design developed.

## 2. Transport model

### 2.1 Physical picture

Figure 1 shows the system. Pressure drives water through a thin selective layer. Solute arrives with the water, and the part that is rejected collects in a film next to the membrane, so the wall concentration $c_m$ exceeds the bulk value $c_b$. The selective layer then passes a fraction of the solute at its surface to the permeate, $c_p$. Two rejections follow from this picture:

$$
R_{\rm int}=1-\frac{c_p}{c_m},\qquad R=1-\frac{c_p}{c_b}.
$$

The intrinsic rejection $R_{\rm int}$ belongs to the membrane and solute at a given flux. The apparent rejection $R$ is what an experiment reports, and it also depends on mixing. The model computes the first and converts it to the second.

![Three-dimensional view of the selective layer, support, film and permeate](figures_v3/f1_membrane3d.png)

**Figure 1.** Geometry assumed by the model. (a) Solute (orange) concentrates in the film at the membrane surface, and a small part crosses the selective layer. (b) Concentration along the same direction, schematic. Pore radii are drawn from the log-normal distribution used for NF270 (median 0.42 nm, geometric spread 1.30), and the solute radius is 0.29 nm on the same scale. Layer thicknesses are compressed. The support is shown for context and has no role in the calculation.

Solutes and pores in this problem have nearly the same size. Figure 2 places four solutes at the mouths of three pores, all drawn to one scale. The ratio

$$
\lambda=\frac{r_e}{r_p}
$$

of solute entry radius to pore radius lies between 0.5 and 1.8 for these twelve combinations, so an error of 0.05 nm in either radius can move a solute from partly admitted to excluded. Size alone does not order the data. Carbamazepine is slightly wider than the nominal NF270 pore, yet its median rejection there is 49%. A model with a single pore of the nominal radius would predict complete exclusion. Carbamazepine carries no charge at these conditions, so other explanations are needed. The model offers two: a spread of pore radii and passage through the polymer.

### 2.2 Order of the calculation

The model evaluates nine stages in a fixed order (Figure 3). Stages 0–2 describe the feed, Stages 3–4 the membrane and water flow, Stages 5–6 the passage through the selective layer, and Stages 7–8 the conversion to a reported rejection. The order follows the physical dependencies. For example, pH sets the charge of the solute (Stage 2) and of the membrane (Stage 3) before either is used to compute exclusion (Stage 6).

The stages are programmed so that the software can apply the chain rule through the whole calculation (automatic differentiation). This gives the derivative of predicted rejection with respect to any parameter, which Section 3 uses for training. The equations below use $\operatorname{clip}(x,a,b)$ for limiting $x$ to $[a,b]$ and $S(x)=1/(1+e^{-x})$ for the logistic function.

The *unfitted model* is this calculation before any learning. Its constants are of two kinds. Some come from the literature, and others were set by us because no measured value was available (Sections 2.10 and S2). No constant was obtained by regression on the benchmark. The equations were, however, revised several times while the errors on the primary dataset were known, so the error of the unfitted model may be somewhat optimistic. Section 6.1 reports how strongly it depends on each assumed constant.

![Space-filling molecules at pore entrances of three membranes, drawn to one scale](figures_v3/f2_truescale3d.png)

**Figure 2.** Four solutes at the pore entrances of three commercial membranes, drawn to one scale. Molecules are lowest-energy conformers with van der Waals surfaces, and the pale sphere has the entry radius $r_e$ used by the model. $\Phi_s=(1-\lambda)^2$ is the steric partition for a single pore of the median radius. Observed values are medians over the primary dataset at mixed pH and pressure.

![Order of the nine calculation stages and the points where learned parameters enter](figures_v3/f0_chain.png)

**Figure 3.** The nine stages and the learning loop. Learned coordinates enter at the stages shaded blue. Corrections of solute size act inside the pore calculation of Stage 6, and the mass-transfer correction also reaches Stage 7. The lower right box is used in training only.

### 2.3 Feed state (Stages 0–2)

**Identity and units.** Each organic solute is resolved to a structure, checked against its reported molar mass and grouped by the connectivity block of its InChIKey. Values are converted to SI units. The model returns no prediction when the structure or membrane class is invalid, pH is missing, or the flux and pressure are both unusable (limits in Section S1). Ionic strength $I$ and the concentration of the trace solute $c_f$ are separate inputs.

**Solute size.** The Stokes–Einstein relation converts the diffusivity at 25 °C into a radius, and the same relation scales diffusivity with temperature:

$$
r_s=\frac{k_BT_0}{6\pi\mu_{25}D_{25}},\qquad D_\infty(T)=D_{25}\,\frac{T}{T_0}\,\frac{\mu_{25}}{\mu(T)},
$$

where $T_0=298.15$ K and $\mu$ is the viscosity of water. Unreliable reported diffusivities are replaced by the Hayduk and Laudie (1974) estimate (Section S1). Because reported and estimated values are mixed, $r_s$ does not always follow molar mass: sulfamethoxazole (253 g mol$^{-1}$, reported diffusivity) has 0.32 nm and caffeine (194 g mol$^{-1}$, estimated) has 0.37 nm. An elongated molecule can enter a pore end-on, so the entry radius moves part of the way from $r_s$ to the minimum projection radius $r_{\min}$ of the structure:

$$
r_e=(1-w)\,r_s+w\min(r_s,r_{\min}),\qquad 0\le w\le0.35 .
$$

The weight $w$ rises smoothly with the aspect ratio of the molecule. The upper limit of 0.35 is an assumption. The correction changes $r_e$ by more than 1% for 209 of the 1,501 primary observations and by at most 7%.

**Charge and hydrophobicity.** The fractions $\alpha_j$ of each protonation state follow from the $\mathrm{p}K_a$ values and pH, with a van 't Hoff temperature term and a Davies-type activity correction above 20 mM (Section S2). Two charge averages are carried forward:

$$
\bar z=\sum_j\alpha_jz_j,\qquad z_{\rm rms}^2=\sum_j\alpha_jz_j^2+2\alpha_{\rm zw}.
$$

The mean charge $\bar z$ governs Donnan exclusion. The dielectric penalty depends on the magnitude of charge, so it uses $z_{\rm rms}$, to which the zwitterionic fraction $\alpha_{\rm zw}$ contributes as two opposite charges. An amino acid near its isoelectric point has $\bar z\approx0$ and is still penalized. Whether a molecule with an acidic and a basic group is a zwitterion between its two $\mathrm{p}K_a$ values depends on which group has the lower one. Amino acids and fluoroquinolones are zwitterions there. Sulfonamides are uncharged, since their lower $\mathrm{p}K_a$ belongs to the aniline group. The model assigns the type from the structure. Speciation has been found to matter more in loose NF than in tight membranes, where size dominates (Nghiem et al., 2005). The distribution coefficient $\log D$ is interpolated between measured values at pH 5.5 and 7.4 where they exist. The Debye length

$$
\lambda_D=\sqrt{\frac{\varepsilon_0\varepsilon_bR_gT}{2F^2I}}
$$

sets the reach of electrostatic forces. It is 9.6 nm at 1 mM and 0.96 nm at 100 mM, so at low salinity it is far larger than any pore in Figure 2.

### 2.4 Membrane state (Stage 3)

A registry of 47 commercial membranes supplies nominal pore radius, pore-size spread, water permeance, active-layer thickness and isoelectric point (Table S7). Membranes outside it receive values typical of their class, and a permeance reported with the data takes precedence (Section S1). These values stand in for coupon measurements that the rejection studies do not report. Pore radii of this kind are usually derived from the rejection of neutral solutes, and several entries were taken from the compilations of Jeong et al. (2023) and Wang et al. (2024). The registry is therefore not independent of the kind of data the model is tested on, which Section 7.5 returns to.

**Pore geometry.** Pressure narrows the pore by a capped linear strain, and the effective length per unit porosity $\ell_p$ comes from inverting the Hagen–Poiseuille law with the temperature-corrected water permeance $A(T)$:

$$
r_p=r_{p,0}\left[1-\min\!\left(\frac{\Delta P}{E_c},0.20\right)\right],\qquad
\ell_p=\frac{r_{p,0}^2}{8\mu A(T)} .
$$

The modulus $E_c$ is 80, 35 and 15 MPa for RO, tight NF and loose NF. These values are assumptions. Direct measurements on RO membranes at high pressure place most compaction in the support and found no irreversible change in the selective layer (Davenport et al., 2020), so the narrowing should be read as an empirical pressure response of the solute path. It is not applied to the water permeance. Leaving it out raises the error of the unfitted model by 0.2 pp (Section 6.1).

**Fixed charge.** The charge of polyamide membranes changes sign with pH, and rejection changes with it (Childress and Elimelech, 2000). The Grahame (1947) relation converts zeta potential $\zeta$ to a surface charge at a fixed reference salinity of 10 mM, and the surface-to-volume ratio $2/r_p$ of a cylinder turns it into a volumetric charge:

$$
X_\zeta=\frac{2}{Fr_p}\sqrt{8\varepsilon_0\varepsilon_bR_gTI_\zeta}\;\sinh\!\left(\frac{F\zeta}{2R_gT}\right),\qquad
X_*=\operatorname{clip}(|X_\zeta|,1,300)\ \mathrm{mol\,m^{-3}} .
$$

An amphoteric site balance then gives the sign and pH dependence, passing through zero at the isoelectric point, and divalent cations neutralize part of any negative charge (Section S2). The upper limit of 300 mol m$^{-3}$ is reached for 67% of the primary observations. For most of the data, then, the model distinguishes membranes by isoelectric point and pore radius more than by zeta potential. The learned charge scale of Section 3 multiplies $X_\zeta$ inside this limit, so for the same 67% it can lower the charge but not raise it.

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

**Figure 4.** Geometry of the four effects. (a) The centre of a solute can only occupy the inner cylinder of radius $r_p-r_e$. (b) Water velocity grows as $r^2$ and flow per pore as $r^4$; arrow lengths follow $r^2$. (c) Negative wall charge (red) admits cations (blue) and repels an anion (purple). (d) Ordered water (dark) and free water (light) at the true ratio for a 0.42 nm pore.

**Steric access and hindrance.** The accessible share of the cross-section gives $\Phi_s=(1-\lambda)^2$ for $\lambda<1$ and zero otherwise. Inside the pore, drag slows diffusion by $K_d(\lambda)$ and changes convection by $K_c(\lambda)$, for which we use the correlations of Dechadilok and Deen (2006).

**Charge.** With $L_D=-\bar z\,\operatorname{asinh}[X_d/(2I)]$, the Donnan factor is

$$
\Phi_D=\begin{cases}\exp(L_D), & L_D\le0\quad\text{(like charge)},\\[2pt] 1+\beta\tanh(L_D/\beta), & L_D>0\quad\text{(opposite charge)}.\end{cases}
$$

Charge repulsion raises the rejection of ionized organics well above the size-based value (Verliefde et al., 2008). The first line is the Donnan result for a trace ion in a 1:1 electrolyte that enters the pore freely. In reality the background salt is itself partly excluded, by size and by the dielectric effect described next, which strengthens the potential. The expression also uses the bulk ionic strength and not the higher value at the wall. Section 6.1 tests the first simplification and varies the assumed salinity. The second line of the expression limits the enrichment of oppositely charged solutes, which must also leave the pore. The parameter $\beta$ is an approximation introduced here in place of solving the full multicomponent problem. Using the mean charge $\bar z$ for a partly ionized solute is a further approximation, since each protonation state partitions differently. It is least accurate near the $\mathrm{p}K_a$.

**Dielectric exclusion.** Moving a charge from bulk water into the pore costs Born energy,

$$
\Phi_B=\exp\!\left[-\frac{z_{\rm rms}^2e^2}{8\pi\varepsilon_0k_BT\,r_s}\left(\frac{1}{\varepsilon_p}-\frac{1}{\varepsilon_b}\right)\right],
$$

where the Stokes radius stands in for the radius of the charge. A further image-charge factor $\Phi_{\rm im}$ applies at low salinity (Yaroshchuk, 2000; Section S2). It is switched off smoothly around 10 mM, which is also the default salinity of the primary data, so its size there is a matter of assumption. The total partition multiplies these terms by a pore-wall affinity $\Phi_{\rm aff}$. Affinity between solute and membrane improves pore-model predictions for uncharged organics (Verliefde et al., 2009), and here it is derived from the partition estimate in Section 2.7:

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

An 11-point Gauss–Hermite rule evaluates the integral within 0.3 percentage points of a fine numerical integration at fluxes of 30 L m$^{-2}$ h$^{-1}$ and above, and within 2 points at 5 L m$^{-2}$ h$^{-1}$. For a solute as wide as the median pore, a uniform pore population rejects everything. With $\sigma^*=1.30$ the intrinsic rejection falls to 72%, because the widest pores carry most of the flow (Figure 5). The same effect was noted by Bowen and Welfoot (2002b) and lets the model reproduce part of the carbamazepine passage in Figure 2.

![Passage by pore radius and the effect of pore-size spread](figures_v3/f6_psd3d.png)

**Figure 5.** Effect of the pore-size distribution for a neutral solute ($r_p=0.42$ nm, $J_w=30$ L m$^{-2}$ h$^{-1}$, $\ell_p=0.6$ µm). (a) Solute carried by each pore radius for five solute sizes, $\sigma^*=1.30$. The grey curve is the flow distribution. (b) Intrinsic rejection for four spreads.

### 2.7 Routes for different solutes (Stages 5 and 6)

The model holds six routes for different kinds of solute (Figure 6). It mixes their passages with weights that depend on charge, $\lambda$, screening and membrane class.

- **R1, dense RO.** Neutral solutes dissolve in the polymer and diffuse through it. With partition coefficient $K_m$, diffusivity $D_m$ and thickness $\delta_m$, the permeability is $B=D_mK_m/\delta_m$ and the passage is $P_1=B/(J_w+B)$. $K_m$ comes from a linear relation in Abraham solute descriptors (Abraham, 1993; Endo and Goss, 2014) whose coefficients were set within this project.
- **R2, neutral pore.** The passage of Section 2.6 with $\Phi_D=\Phi_B=\Phi_{\rm im}=1$, in parallel with a slow path through the polymer that lets a solute wider than the pore still pass (Section S2).
- **R3, charged pore.** All terms of Section 2.6, with separate charge scales for repelled and attracted solutes.
- **R4, zwitterion.** Dielectric terms without a net Donnan term.
- **R5, PFAS.** The charged-pore expression with its own size, charge, permittivity and affinity parameters.
- **R6, sieve limit.** Neutral solutes much larger than the pore pass only through defects.

![Six transport routes shown as cut-away pores and polymer](figures_v3/f4_routes3d.png)

**Figure 6.** The six routes. Example solutes are caffeine (R1, R2), ibuprofen (R3), glycine (R4), PFOS (R5) and a steroid (R6), on one scale. The polymer network in R1 and R2 is schematic.

The weights $w_k$ are positive and sum to one. They are computed from scores with smooth thresholds (Table S2). Each route also has an outer limit beyond which it is excluded, and crossing such a limit changes the weights by a few per cent. A defect passage $p_{\rm def}$, 0.4% for RO and 1.5% for NF, acts in parallel with every route:

$$
R_{\rm int}=1-\left[p_{\rm def}+(1-p_{\rm def})\sum_kw_k\bar P_k\right].
$$

The passage of R6 is itself set to $p_{\rm def}$, so a solute held entirely by this route passes about twice that amount.

Only R1 treats an RO membrane as a dense polymer. Charged solutes, PFAS and large neutral solutes on RO membranes use the pore or sieve routes with the small nominal radius of the membrane (0.23–0.30 nm). These radii describe the free volume between polymer chains and not permanent pores. The treatment was chosen because the dissolution of ions in polyamide is poorly parameterized, whereas charge and size effects can be carried over from NF.

### 2.8 From intrinsic to reported rejection (Stages 7 and 8)

Film theory gives the apparent rejection from the intrinsic value (Brian, 1965):

$$
R=\frac{R_{\rm int}\,e^{-J_w/k_{\rm mt}}}{1-R_{\rm int}\left(1-e^{-J_w/k_{\rm mt}}\right)} .
$$

Hydrophobic neutral solutes also adsorb to the membrane, and a short test then overstates rejection (Kimura et al., 2003). Where a test duration is recorded, the model compares it with an estimated breakthrough time from a Langmuir isotherm and raises the predicted apparent rejection accordingly. The correction decays exponentially with time and is negligible for solutes with $\log D$ well below 2. It changes the prediction by more than 0.5 points for 94 primary observations. The recorded durations are partly default values (Section 4.2), so the correction is uncertain in single cases.

### 2.9 Behaviour of the unfitted model

Figure 7 shows how the unfitted model responds to three pairs of inputs. For bromoacetic acid on NF270 (Figure 7a), rejection rises steeply once pH passes the isoelectric point of the membrane, and salt removes most of the gain by screening the charge. For neutral solutes (Figure 7b) it follows the ratio of the two radii. Operating conditions act through two opposing effects (Figure 7c). Higher flux dilutes the permeate, which raises intrinsic rejection, but it also concentrates solute at the wall. For caffeine on NF270 rejection therefore peaks at a few bar and then declines, and stronger cross-flow delays the decline.

The circles in Figure 7 are observations from the primary dataset. They are too few and too scattered to test the shape of the responses, and they show how far single values can be off. The one observation for bromoacetic acid, at pH 3.5 on the steep part of the surface, is 18% where the model gives 65%. The four studies of caffeine lie within a few bar of each other and report means between 12% and 82%.

![Predicted rejection surfaces over pH and salinity, solute and pore radius, pressure and cross-flow](figures_v3/f5_response3d.png)

**Figure 7.** Response of the unfitted model, as surfaces (top) and contour maps of the same values (bottom). (a) Bromoacetic acid on NF270. (b) A neutral solute at 5 bar with caffeine's other properties. (c) Caffeine on NF270. Remaining inputs are those of one observation in the primary dataset. Circles are observations, coloured on the same scale as the maps. Their salinity and cross-flow were not reported and are placed at the default values. Two caffeine studies at 3.4 bar (12% and 77%) overlap in (c). Units on the 3D axes are those of the maps below.

Table 1 follows four observations on NF270 through the calculation. They were chosen to show different mechanisms and include a clear failure. Caffeine is neutral and nearly as wide as the pore, with $\lambda=0.92$. The membrane holds back 73% of it, and polarization lowers the apparent rejection to 54%. Sulfamethoxazole is uncharged at pH 3 and fully ionized at pH 10. Its size alone gives 30% in the first case. In the second, the Donnan, Born and image factors together reduce its partition by a factor of about 170 and rejection rises to 94%. Both predictions are close to the observed values. Carbamazepine is neutral at every pH in the table and slightly wider than the pore. The model gives 69%. The same study that supplied the sulfamethoxazole values observed 70% at pH 3 and 16% at pH 10, a change that nothing in the equations can produce for an uncharged solute. Swelling of the pores at high pH, which the model omits (Section 7.5), or an error in the record could explain it.

**Table 1.** Four observations on NF270 traced through the unfitted model.

| Quantity | Caffeine | Sulfamethoxazole | Sulfamethoxazole | Carbamazepine |
|---|---:|---:|---:|---:|
| Feed pH | 6.0 | 3.0 | 10.0 | 10.0 |
| Entry radius $r_e$ / operating pore radius $r_p$ (nm) | 0.374 / 0.406 | 0.315 / 0.401 | 0.315 / 0.401 | 0.438 / 0.401 |
| Mean charge $\bar z$ | 0 | +0.04 | −1.00 | 0 |
| Membrane charge $X_d$ (mol m$^{-3}$) | −295 | 0 | −300 | −300 |
| $\Phi_D$ / $\Phi_B$ / $\Phi_{\rm im}$ | 1 / 1 / 1 | 1 / 1 / 0.98 | 0.037 / 0.25 / 0.63 | 1 / 1 / 1 |
| Dominant route (weight) | R2 (0.96) | R2 (0.94) | R3 (1.00) | R2 (0.78) |
| Water flux (L m$^{-2}$ h$^{-1}$) | 72 | 100 | 100 | 99 |
| $J_w/k_{\rm mt}$ | 0.81 | 1.00 | 1.00 | 1.23 |
| Intrinsic rejection (%) | 72.7 | 53.3 | 97.9 | 88.3 |
| Apparent rejection, predicted (%) | 54.2 | 29.5 | 94.4 | 68.6 |
| Apparent rejection, observed (%) | 57.0 | 25.0 | 88.5 | 16.1 |

### 2.10 Established relations and assumptions

Table 2 separates relations taken from the literature from choices made for this model. A fitted parameter that corrects one of these choices is not a measurement of the membrane. Section S2 lists the assumed constants and their values, and Figures S1 and S2 show the feed and hydraulic calculations.

**Table 2.** Origin of the main relations.

| Established relation | Assumption or fitted form of this model |
|---|---|
| Stokes–Einstein, Hayduk–Laudie | Entry-radius blend and its 0.35 limit |
| Protonation equilibria, Davies-type activity term, Debye length | One nominal reaction enthalpy per class; zwitterion counted as two charges; mean charge in the Donnan term |
| Grahame relation | Volumetric charge $2/r_p$; amphoteric curve; limit of 300 mol m$^{-3}$; divalent binding constant |
| Hagen–Poiseuille; Sherwood correlations; film theory | Pressure response of the pore radius; class values of $\sigma_{\rm salt}$; full salt retention at the wall; median radius in $\ell_p$ |
| Steric partition; Dechadilok–Deen hindrance; Born energy with ordered water layer | Stokes radius in the Born term; counter-ion factor $\beta$; salinity gate on the image term; wall affinity; background salt not excluded from the pore |
| Solution–diffusion passage | Coefficients of $K_m$ and $D_m$; parallel polymer path in NF; defect passage |
| Langmuir isotherm | Breakthrough form of the sorption correction |
| None | Route scores and thresholds; PFAS aggregation rule; temperature coefficients of permeance (no primary source found) |

## 3. Learning bounded parameters

### 3.1 What may be learned

The learned part changes the transport model through nineteen dimensionless numbers $\delta_j$, called coordinates here. Each shifts or multiplies one physical parameter away from its literature value (Table 3). A coordinate has a limit $L_j$, and the solver receives the bounded value

$$
d_j=L_j\tanh(\delta_j/L_j),\qquad |\delta_j|\le L_j .
$$

Both steps are needed. The limit on $\delta_j$ keeps the sum of the successive fitting steps of Section 3.3 from drifting, and the $\tanh$ keeps the derivative used below continuous. Together they make $0.762\,L_j$ the largest shift that can reach the solver, and Table 3 lists the resulting ranges. The limits $L_j$ were set by judgement, wider for quantities that are poorly known. Section 6.4 reports the effect of halving them. Most coordinates multiply a parameter by $e^{d_j}$. Pore radius, for example, can change by a factor between 0.73 and 1.38. The corrected parameters pass through every later stage of the calculation, so a change in pore radius also alters $\ell_p$, the volumetric charge, the pore permittivity and the route weights. The output is always a solution of the transport equations.

### 3.2 Training targets from sensitivities

Rejection is observed, but the 19 parameters are not. Training targets for them are derived from the sensitivity of the solver. For observation $i$ let $e_i=R_i-\hat R_i$ be the error in percentage points and

$$
s_{ij}=L_j\,\frac{\partial\hat R_i}{\partial\delta_{ij}}
$$

the sensitivity to coordinate $j$. A damped Gauss–Newton step, in the spirit of Levenberg (1944) and Marquardt (1963), distributes the error over the coordinates in proportion to their influence:

$$
\Delta\delta_{ij}^{*}=L_j\,\operatorname{clip}\!\left(\frac{a_{ij}^2s_{ij}e_i}{\kappa+\sum_ka_{ik}^2s_{ik}^2},\,-0.55,\,0.55\right),\qquad \kappa=22 .
$$

The allowance $a_{ij}$ is zero for mechanisms that do not apply to the observation, such as Donnan parameters for a neutral solute, and otherwise expresses how freely the coordinate may move (Table S4). Pore radius has a low allowance of 0.35 so that errors caused by the solute are not absorbed by the membrane. The damping constant $\kappa$ keeps targets small where the prediction is insensitive to every parameter. Its value was chosen during development, and Section 6.4 gives results for a fourfold change in either direction.

As an illustration, suppose a neutral solute on NF270 is rejected 20 points less than predicted. If only its effective size and wall affinity influence the prediction, both receive a target, and the more influential one receives the larger share. Nothing in the data says that this division is the true one. Several parameter combinations can fit the same rejection, a problem known in hydrology as equifinality (Beven, 2006), so fitted coordinates are treated here as effective corrections and never as measurements.

**Table 3.** The 19 learned coordinates and the range each can reach. Multipliers apply to the literature or registry value unless stated.

| Group | Coordinate | Reachable range | Active for |
|---|---|---|---|
| Membrane | Pore radius | 0.73–1.38 × | all |
| | Pore-size spread, $\sigma^*-1.05$ | 0.77–1.31 × | all |
| | Defect passage | 0.43–2.3 × | all |
| Solute size | Neutral and zwitterionic solutes; PFAS (two coordinates) | 0.61–1.64 × | NF |
| | Ions and charged organics | 0.45–2.2 × | NF |
| Electrostatics | Charge scale: repelled, attracted, PFAS (three; acts inside the limit on $X_*$) | 0.31–3.3 × | NF |
| | Counter-ion factor $\beta$ | 0.21–1.40 | NF |
| | Wall permittivity $\varepsilon^*$: ions, PFAS (two) | 15–63 | NF |
| Transport | RO partition $K_m$ and diffusivity $D_m$ (two) | ±1.5 decades; 0.22–4.6 × | RO |
| | Wall affinity: neutral, ions, PFAS (three) | 0.25–3.9 × | NF |
| | Polymer path (permeability; its share follows, Section S2) | 0.10–61 µm s$^{-1}$ | NF, neutral |
| | Mass-transfer coefficient | 0.50–2.0 × | all |

### 3.3 Tree ensembles

A tree ensemble predicts a quantity by combining many decision trees, each of which splits the training data by thresholds on the descriptors. Two kinds are used here, extremely randomized trees (Extra Trees; Geurts et al., 2006) and XGBoost (Chen and Guestrin, 2016). Each is trained to predict the targets of Section 3.2 from descriptors of the solute, membrane and operation (listed in Section S4), with one regressor per group in Table 3. The descriptors are restricted in three ways.

- **Membrane coordinates see membrane descriptors only.** A pore radius cannot depend on which solute is being filtered.
- **pH and ionic strength are withheld from the trees.** Their effects reach the prediction through speciation, membrane charge and screening. Descriptors derived from them, such as the solute's mean charge, are available, and so are pressure and cross-flow for the transport coordinates.
- **PFAS coordinates have their own regressor** when at least 40 PFAS observations on NF membranes are available for fitting.

Two safeguards were added. Membranes with at least four training observations start from a shrunken offset, the median target multiplied by $n/(n+16)$ in the manner of empirical Bayes estimation (Efron and Morris, 1975). A membrane absent from training starts from zero. A support factor $G_i$ between 0.2 and 1 scales down the tree correction when descriptors fall outside the 1st–99th percentile range of the training data or are missing (Section S4).

Fitting proceeds in rounds. In each round the solver is run with the current coordinates, new targets are computed, the trees are fitted to them, and their prediction, multiplied by a step size between 0.15 and 1.30, is added to the coordinates. About 18% of the training groups are set aside as an inner validation set. They choose the step size, stop the procedure when a round no longer lowers the validation error, and finally scale the sum of all rounds by an overall strength. They are not used for fitting afterwards, so HeatDraft learns from about 82% of the rows given to the direct regressors. Section 6.4 includes a variant that is refitted on all rows. Up to four rounds are allowed. Of the 290 tree models fitted in the three main tests, 149 used all four and 60 stopped after the first.

The two tree models are averaged at the level of parameters, and the solver is run once more with the averaged values. That final run is the prediction called HeatDraft below.

### 3.4 Weighting the rare low-rejection cases

Highly rejected observations outnumber the others and dominate an unweighted fit. This is a regression form of class imbalance (Branco et al., 2016). Training rows are weighted by $n_b^{-\gamma}$, where $n_b$ is the number of rows in their 20-point rejection band. The exponent $\gamma=0.45$ was chosen during development, from values between 0 and 0.70, as a compromise between the average error and the error of the rare cases. It is the main model throughout, although the unweighted variant $\gamma=0$ often has a slightly lower average error, and both are reported. The score used in the inner validation is a weighted mean of the overall error and the band-averaged error. The band-averaged error has a weight of 0.45 for the $\gamma=0.45$ model and 0.35 for the $\gamma=0$ model, so the two variants differ in both respects. PFAS on NF membranes are an exception. When they have their own regressor, their weights use $\gamma\le0.10$, because the few low values among them would otherwise dominate the fit (Section S4).

## 4. Data and evaluation

### 4.1 Sources

The primary dataset holds 1,501 observations of trace organic contaminants from 58 publications, covering 172 molecular structures and 39 membranes. Further sources test or extend the model (Table 4). They are a second compilation of organics (Wang et al., 2024), two worksheets on mixed ions and single salts from one study (Jeong et al., 2023), a compilation for PFAS (Tomsovic et al., 2026) and a single study of contaminants of emerging concern, CECs (Šurlan et al., 2025a, 2025b). The single salts are used for training only. "Tight" and "loose" NF are separated at a nominal molecular-weight cut-off of 300 Da. PFAS values reported as limits because the permeate was below the detection limit (censored values) are left out. The last row of the table holds additional training records described in Section 4.3.

**Table 4.** Data sources and observations by rejection band. Sources overlap, so the rows cannot be summed.

| Source | Total | <20% | 20–40% | 40–60% | 60–80% | 80–100% |
|---|---:|---:|---:|---:|---:|---:|
| Primary organics | 1,501 | 107 | 99 | 115 | 202 | 978 |
| Wang et al. organics | 2,160 | 148 | 139 | 133 | 289 | 1,451 |
| Jeong et al. mixed ions | 941 | 108 | 110 | 104 | 129 | 490 |
| Jeong et al. single salts | 644 | 17 | 56 | 71 | 115 | 385 |
| Tomsovic et al. PFAS (uncensored) | 2,210 | 8 | 27 | 88 | 257 | 1,830 |
| Šurlan et al. CECs | 114 | 0 | 1 | 14 | 18 | 81 |
| Added aqueous records | 2,315 | 477 | 150 | 85 | 109 | 1,494 |

For neutral solutes on NF membranes, rejection generally increases with the size ratio $\lambda$, but solutes of one size span most of the rejection range (Figure 8a). The rank correlation between $\lambda$ and rejection is 0.61 over these 426 observations.

![Observed rejection of neutral solutes against the size ratio, and rejection bands by source](figures_v3/f7_sources.png)

**Figure 8.** (a) Neutral, non-PFAS solutes on NF membranes in the primary dataset. Points are observations. Lines are the predictions of the unfitted model for the same observations, averaged over intervals of $\lambda$. (b) Share of each source in five rejection bands.

### 4.2 What the sources do not report

The primary compilation contains no measured water flux, permeance, temperature, ionic strength or cross-flow velocity. The calculation therefore uses 25 °C, 10 mM and default cell hydraulics for all its rows, together with registry values of permeance and pore radius. Some recorded values also look like defaults: pH is exactly 7.0 in 56% of rows and the test duration is exactly 10 minutes in 51%.

Several errors in the source files had to be corrected before use (Table S8). The most consequential were diffusivities in mixed units, tabulated radii on inconsistent scales, and 102 rows of PFAS written without fluorine. Six results of the CEC study are coded as 0% rejection although neither stream contained a detectable amount. No rejection can be computed from them, and they are left out. The compilations were not re-extracted from the original articles, so further errors of this kind are likely.

### 4.3 Tests

Each test withholds whole groups.

1. **New membranes.** Each of the 19 membranes with at least 20 observations is held out in turn (1,348 test rows). Registry properties of the held-out membrane remain available, as they would be for a new commercial product.
2. **New studies.** Five folds grouped by publication (1,501 rows).
3. **New molecules.** Five folds grouped by molecular structure (1,501 rows). Nearly all test rows (1,498) involve a membrane that is also present in training, so this test asks about new compounds on familiar membranes.
4. **Other solute classes.** Models are trained on a pool of 4,606 rows from the organic, ion and PFAS sources, and tested on studies withheld from that pool: 353 ion rows from 7 studies, 645 PFAS rows from 16 studies, and the 114 CEC rows.
5. **Amount of data.** The new-studies test is repeated with 25% and 50% of the training publications, drawn anew for each of five repetitions. Separately, 2,315 observations in water from four additional compilations (Ritt et al., 2022; Van Buggenhout et al., 2025; Zhang et al., 2025; Hu et al., 2026) are added to the pool of test 4.

Matching of publications uses normalized citation text, so related papers from one laboratory can fall on both sides of a split. In test 4 the compilations cite the same paper in different formats. Two withheld PFAS studies were therefore traced by title and removed from the pool (45 rows), together with 17 rows that repeat a test measurement reported in another paper. In the primary dataset, 28 rows have the same value under nearly the same conditions in another publication. Leaving them out changes the errors of the learned models on new studies by less than 0.15 pp.

### 4.4 Models compared

Every model is given the same training and test rows. The comparators fall into three groups.

- **No learning:** the unfitted model, and a constant equal to a training median.
- **Direct regression:** XGBoost and random forest (Breiman, 2001) with fixed settings, XGBoost with band weights, both methods with settings tuned by inner cross-validation, and in test 4 a neural network.
- **Additive correction:** a learned model predicts the error of the unfitted model, and the prediction is added to its output.

The additive models show whether it matters where the correction enters, and they differ in how closely they follow HeatDraft. The *matched additive* model copies its procedure in full. It has the same Extra Trees and XGBoost learners, descriptors, starting prediction, inner validation, rounds, support factor and band weights. The only difference is that the trees predict one shift of the rejection in percentage points and not 19 parameter shifts. The *additive trees* use the same learners and weights in the simplest way. They are fitted once to all training rows, with the descriptors of the direct regressors. The *additive network* replaces the trees by a small neural network.

The direct regressors, additive trees and additive network receive all recorded descriptors, including pH and ionic strength, which the HeatDraft trees do not. Settings are given in Section S5. The transport model returns no prediction for 409 of the 2,210 PFAS rows, mostly because pH is not reported. The 99 of these in the test set of test 4 are excluded for all models. The 310 in its training pool remain available to the direct regressors.

### 4.5 Scores and uncertainty

The main score is the mean absolute error (MAE) in percentage points (pp). Because most observations are highly rejected, we also report MAE within each 20-point band and its unweighted mean over the bands, the *equal-band MAE*. Errors grouped by the observed value need care. Any imperfect model overpredicts observations selected for being low, and a model that spreads its predictions widely does better in the lowest band and worse elsewhere. Section 6.3 therefore also groups the errors by predicted value.

Every learned model was fitted five times with different random seeds, which also change the inner validation groups. Scores are means over the five fits. When two models are compared, the absolute error of each on an observation is first averaged over its fits, and the difference is taken row by row, because errors on the same rows are correlated.

Intervals of 95% come from the bootstrap. The unit that a test withholds is drawn at random with replacement 4,000 times, that is, membranes in the first test, publications in the second and molecules in the third, and the difference is recomputed each time. Whole units are drawn because rows that share a membrane, study or molecule are not independent. The three groupings cross each other, so Table S9 repeats the main comparisons with all three resampled together, which gives wider intervals. An interval that contains zero is described as unresolved. This means that the data do not show which model is better. It does not mean that the two are equal.

The tests were run repeatedly during development, and choices informed by them can favour the final model (Cawley and Talbot, 2010). The final review of the code also led to corrections: category labels lost by the trees, the charge of sulfonamides, and the feed concentration of one source. All results in Section 6 were computed after these corrections, with the same splits. The comparisons remain retrospective. Confirming them requires data that played no part in the design.

Prediction intervals with a nominal level of 80% were built by split conformal calibration (Lei et al., 2018; Angelopoulos and Bates, 2023). The half-width is the error that 80% of a set of withheld calibration observations do not exceed (Section S6).

## 5. How the design was reached

The final model is the last of a series, and each of its restrictions answers a failure of an earlier one. Section S10 documents the stages with their evidence. Three findings shaped the design.

**An additive correction can hide a failed physical model.** In the first transport engine one steric factor multiplied every path through the membrane, and it predicted nearly 100% rejection for most solutes. A regression model added to its output brought the error on new molecules from 29.3 to 12.8 pp, so the combination seemed to work although the physics contributed almost nothing. On PFAS the same hybrid was worse than a constant (10.6 against 8.9 pp). The present model combines routes as parallel passages. It also restricts learning to parameters, which exposes this kind of failure because a saturated solver has zero sensitivity.

**Learned parameters need limits.** After the transport equations had been rebuilt, they stayed fixed while the learned part changed (Figure 9). A global refit of the parameters was worse than no fit in all three tests. Neural networks that set the parameters gave mixed results. A single network and the version with band weights were worse than no fit on new studies, while separate networks by solute class and an ensemble were better in all three tests. The band-weighted version reduced the effective pore radius of NF270 from 0.42 to 0.22 nm and raised the error on withheld ion studies from 19.1 to 28.3 pp, because errors that belonged to the ions had been assigned to the membrane. This led to the low allowance on pore radius, the separate groups for ions and PFAS, and the exclusion of solute descriptors from membrane coordinates.

**Rescaling the output afterwards did not transfer.** A separate correction of the predicted rejection for each solute class lowered the error on withheld ions from 29.0 to 25.9 pp but raised it on new studies from 14.8 to 15.9 pp and on new membranes from 13.8 to 14.7 pp. The final model has no such step.

![Error on three held-out tests across development stages](figures_v3/f13_development.png)

**Figure 9.** MAE on the primary dataset for successive versions of the learned part, with the same test folds. The first six versions were run before the corrections described in Section 4.5, which change the unfitted model by 0.1 to 0.2 pp. Several choices changed between versions, so the differences do not isolate single causes. Bars on the last version show the range of five fits.

## 6. Results

### 6.1 The transport model without learning

With literature and registry values only, the unfitted model predicts the 1,501 organic observations with an MAE of 14.6 pp and a mean bias of +3.8 pp. A constant equal to the training median gives 18.1 to 19.3 pp, depending on the test. On new studies the model is 4.8 pp better than the constant (95% interval 2.7 to 6.8).

This average hides large differences between solutes. The MAE is 9.6 pp for RO, 16.8 for tight NF and 17.6 for loose NF. Table 5 groups the observations by their dominant route. Solutes larger than the pores (R6) and PFAS (R5) have the smallest errors, but most of them are rejected above 90%, so a constant fitted to each group is nearly as good. Charged organics (R3) are overpredicted by 9.6 pp. Neutral solutes on the pore route (R2) have an MAE of 21.0 pp, against 32.0 pp for their constant, so the size calculation carries real information there although the errors remain large. The weakest case is neutral solutes in RO (R1), with an MAE of 28.8 pp. Their passage depends on the partition coefficient and diffusivity in the polymer. Both are estimated from general correlations, and an error of a factor of three in their product can change the predicted passage by up to 27 points.

**Table 5.** Error of the unfitted model by dominant route on the primary dataset. The constant is the median of the same group, which favours it.

| Route | Observations | Median observed (%) | MAE (pp) | Bias (pp) | MAE of the group constant (pp) |
|---|---:|---:|---:|---:|---:|
| R1 Neutral solute in RO | 55 | 71 | 28.8 | +0.8 | 32.2 |
| R2 Neutral solute in NF pores | 422 | 70 | 21.0 | −3.4 | 32.0 |
| R3 Charged organic or ion | 619 | 91 | 13.2 | +9.6 | 14.8 |
| R4 Zwitterion | 30 | 94 | 14.2 | +12.6 | 17.0 |
| R5 Ionic PFAS | 133 | 96 | 5.3 | −2.1 | 7.2 |
| R6 Solute larger than the pores | 242 | 95 | 9.0 | +4.2 | 9.5 |

Several constants of the model are assumptions, so each was changed in turn (Figure 10). Removing the spread of pore sizes has the largest effect, a rise of 1.4 pp (−0.03 to 2.8). This comparison is unfair to uniform pores, because the registry radii were not chosen for them. When one factor for all pore radii is refitted on the training studies, uniform pores need radii 25–30% larger, and the difference shrinks to 0.5 pp (−0.2 to 1.3). The data therefore do not show that the spread is needed. No other single change moves the MAE by more than 0.7 pp. Among the larger effects are the assumed salinity (+0.6 pp at 1 mM and −0.5 pp at 50 mM) and the sharpness of the route weights (−0.6 pp when they are twice as soft). The settings were kept because choosing them by this error would amount to fitting on the test data.

![Change in error when one assumed constant of the unfitted model is altered](figures_v3/f17_sensitivity.png)

**Figure 10.** Change in MAE of the unfitted model on the primary dataset when one assumption is altered, with 95% intervals over publications. Filled markers have intervals that exclude zero.

### 6.2 New membranes, studies and molecules

**Against the unfitted model.** HeatDraft lowers the MAE by 0.5 pp on new membranes, 0.8 pp on new studies and 2.0 pp on new molecules (Table 6). Only the last improvement is resolved (Figure 11). The unweighted variant ($\gamma=0$) is 0.2 pp better in every test, and its gain on new studies, 1.0 pp (0.1 to 1.9), is resolved.

**Against the matched additive model.** This is the direct test of where the correction should enter. On new membranes the two are close (13.3 against 13.6 pp). On new studies the additive correction has the lower error, 13.2 against 13.8 pp, but the difference of 0.6 pp is not resolved (−0.2 to 1.6). On new molecules it is better by 1.6 pp (0.9 to 2.5). The matched additive model also improves on the unfitted model on new studies by a resolved 1.4 pp (0.4 to 2.4). In none of the three tests did correcting parameters give a resolved gain over this correction of the output. The simpler additive trees do worse than the matched model in all three tests, so the fitting procedure matters as well as the place of the correction. HeatDraft is better than them on new membranes (1.6 pp, 0.1 to 3.4) and worse on new molecules (1.2 pp, 0.3 to 2.1).

**Against direct regression.** XGBoost and random forest have errors 1.3 to 1.4 pp above HeatDraft on new membranes and new studies. Of these four differences only the one for random forest on new membranes is resolved. On new molecules XGBoost is better than HeatDraft by 1.1 pp (0.0 to 2.3). Tuning changed the MAE of either method by about 0.2 pp or less. The matched additive model is resolved as better than both direct methods on new studies, by 1.9 pp in each case.

**Table 6.** MAE and equal-band MAE (pp) on the primary dataset. Learned models are means of five fits, with the range of the MAE in brackets. The lowest unrounded value in each column is in bold.

<!--T6-->
<table class="num small"><thead><tr><th rowspan="2">Model</th><th colspan="2" class="g">New membranes (1,348)</th><th colspan="2" class="g">New studies (1,501)</th><th colspan="2" class="g">New molecules (1,501)</th></tr><tr><th>MAE (range)</th><th>Equal-band</th><th>MAE (range)</th><th>Equal-band</th><th>MAE (range)</th><th>Equal-band</th></tr></thead><tbody><tr><td>Constant (training median)</td><td>18.1</td><td>40.6</td><td>19.3</td><td>41.0</td><td>18.8</td><td>40.4</td></tr><tr><td>Unfitted model</td><td>13.8</td><td>23.5</td><td>14.6</td><td>24.0</td><td>14.6</td><td>24.0</td></tr><tr><td>HeatDraft, γ = 0.45</td><td>13.3 (13.0–13.9)</td><td>18.5</td><td>13.8 (13.5–14.0)</td><td>20.8</td><td>12.6 (12.2–12.8)</td><td>18.1</td></tr><tr><td>HeatDraft, γ = 0</td><td><b>13.0 (12.6–13.5)</b></td><td>19.1</td><td>13.6 (13.4–13.8)</td><td>21.2</td><td>12.4 (12.1–12.6)</td><td>18.7</td></tr><tr><td>Matched additive, γ = 0.45</td><td>13.6 (13.0–13.9)</td><td>18.9</td><td><b>13.2 (12.8–13.6)</b></td><td>20.0</td><td><b>11.0 (10.8–11.1)</b></td><td><b>15.9</b></td></tr><tr><td>Additive trees, γ = 0.45</td><td>14.9 (14.8–14.9)</td><td><b>18.2</b></td><td>14.3 (14.2–14.4)</td><td><b>19.8</b></td><td>11.4 (11.3–11.5)</td><td>15.9</td></tr><tr><td>Additive trees, γ = 0</td><td>14.5 (14.2–14.8)</td><td>18.7</td><td>13.9 (13.8–13.9)</td><td>20.6</td><td>11.2 (11.1–11.2)</td><td>16.9</td></tr><tr><td>Additive network</td><td>13.6 (13.3–13.8)</td><td>20.5</td><td>14.5 (14.3–14.9)</td><td>22.1</td><td>12.7 (12.5–13.0)</td><td>20.8</td></tr><tr><td>XGBoost</td><td>14.6 (14.3–14.9)</td><td>19.6</td><td>15.1 (14.9–15.3)</td><td>22.0</td><td>11.4 (11.3–11.6)</td><td>17.6</td></tr><tr><td>Band-weighted XGBoost</td><td>14.7 (14.2–15.2)</td><td>18.8</td><td>15.8 (15.7–16.2)</td><td>21.4</td><td>11.7 (11.7–11.8)</td><td>16.6</td></tr><tr><td>Tuned XGBoost</td><td>14.6 (14.2–15.2)</td><td>19.8</td><td>15.0 (14.9–15.2)</td><td>22.0</td><td>11.2 (11.1–11.3)</td><td>16.7</td></tr><tr><td>Random forest</td><td>14.7 (14.7–14.8)</td><td>20.1</td><td>15.1 (15.0–15.2)</td><td>21.9</td><td>12.3 (12.2–12.4)</td><td>19.0</td></tr><tr><td>Tuned random forest</td><td>14.6 (14.2–14.8)</td><td>20.7</td><td>15.1 (15.0–15.2)</td><td>21.7</td><td>12.2 (12.1–12.4)</td><td>18.6</td></tr></tbody></table>
<!--/T6-->

![Differences in error between HeatDraft and each comparator with 95% intervals](figures_v3/f8_paired.png)

**Figure 11.** MAE of HeatDraft (γ = 0.45) minus that of each comparator, with 95% intervals from resampling the withheld units. Negative values favour HeatDraft. Filled markers have intervals that exclude zero. (a–c) All rows. (d–f) Rows with observed rejection below 20%. Additive trees use γ = 0.45.

The tests differ in what a learner can use. In the new-molecule test nearly every membrane also appears in training, so a regressor can copy the behaviour of similar compounds on the same membrane. Learning is then worth 2 to 4 pp, whichever model does it. When the study or the membrane is new, no learned model improves on the unfitted equations by more than 1.4 pp, and the direct regressors do not improve on them at all. Figure 12 shows what remains. In all models many solutes with low or moderate rejection are predicted far too high. Table S10 divides the errors by membrane class and solute type.

These intervals resample one kind of unit at a time. When publications, membranes and molecules are resampled together (Table S9), none of the differences between HeatDraft and another learned model or the unfitted model is resolved, including the 1.6 pp on new molecules (−0.3 to 4.1).

![Predicted against observed rejection for four models on new studies](figures_v3/f16_parity.png)

**Figure 12.** Predicted against observed rejection on new studies. Colour shows the number of observations per cell, averaged over five fits for the learned models.

### 6.3 Low rejection and the ranking of membranes

All models overpredict poorly rejected solutes. Errors below 20% rejection are two to five times those above 80% (Figure 13). HeatDraft has the smallest error in this band for new membranes (25.8 pp) and new studies (30.9 pp). Its lead over the matched additive model is 5.1 pp (1.6 to 7.7) in the first case and 3.2 pp (−0.1 to 5.9) in the second. On new molecules the matched additive model is slightly ahead. Between 60% and 80% the order is reversed, and HeatDraft is worse than the matched additive model by 3.6 to 4.9 pp in all three tests. The lowest band holds 107 observations from 20 studies.

![Error by observed rejection band for eight models in three tests](figures_v3/f9_bands.png)

**Figure 13.** MAE by band of observed rejection. The lowest value in each band is in bold. Numbers below the bands are observations. Additive trees use γ = 0.45.

This pattern does not show that HeatDraft recognizes poorly rejected solutes better. A model whose predictions are spread more widely has smaller errors at both ends of the scale and larger errors between them. Grouping by the predicted value separates the two explanations (Figure 14a). On new studies HeatDraft predicts less than 20% for 61 observations per fit. Their mean observed rejection is 37%, and 28 of them truly lie below 20%. The matched additive model makes 33 such predictions with a mean observed value of 20%, and 22 are right. For XGBoost the numbers are 19, 18% and 12. HeatDraft finds a few more of the 107 poorly rejected cases, at the price of three times as many false alarms as the matched additive model (33 against 11). The unfitted model behaves in the same way, with 34 right and 31 wrong, so the tendency comes from the equations.

For choosing a membrane, the order of candidates matters more than the exact value. Figure 14b tests this on pairs of membranes used for one compound in one study, and compares the models with three rules that need only a data sheet: the lower molecular-weight cut-off, the lower water permeance or the tighter class is ranked first. One study supplies over 40% of the pairs.

- **New studies** (1,710 pairs from 31 studies). HeatDraft orders 82% of the pairs correctly, the matched additive model 83%, the unfitted model 81% and XGBoost 81%. The cut-off alone reaches 84% and the class alone 79%.
- **New membranes** (1,598 pairs from 27 studies). The unfitted model still orders 82% correctly. HeatDraft and the matched additive model drop to 77%, and the additive trees, additive network and direct regressors to between 67% and 72%. The cut-off reaches 86%.

The loss of 5 points from learning on new membranes is resolved for HeatDraft (2.8 to 9.2). No model is resolved as better than the cut-off in either test, and on new membranes the cut-off is better than HeatDraft by 8.6 points (0.4 to 16.2).

The gap to the cut-off arises within classes. For pairs from different classes on new studies, the cut-off is right in 87% and HeatDraft and the unfitted model in 90%. For the 470 pairs within one class the cut-off is right in 76%, HeatDraft in 61% and the unfitted model in 57%, where guessing gives 50%. The weakest group is pairs of RO membranes. The cut-off orders 59% of them correctly, and HeatDraft and the unfitted model only about 40%. The registry radii, which are the main thing that distinguishes these membranes in the model, put only 38% of the RO pairs in the observed order, so some of these radii appear to be ranked wrongly.

![Reliability of predictions by predicted band, and share of membrane pairs ranked correctly](figures_v3/f14_reliability.png)

**Figure 14.** (a) Mean observed against mean predicted rejection on new studies, grouped by predicted band. Marker area is proportional to the number of observations. The dashed line shows agreement. (b) Share of membrane pairs ordered correctly for the same compound in the same study, for pairs whose observed rejections differ by at least 10 pp and whose pH differs by at most 0.3.

### 6.4 What each component contributes

Table 7 shows the effect of removing or changing one part at a time. Each variant is compared with full HeatDraft fits that use the same random seeds.

**Table 7.** Change in MAE (pp) when one part of HeatDraft (γ = 0.45) is altered, with 95% intervals over the withheld units. Positive values mean a larger error than the full model. The last three rows use two seeds and the others three. The last three were not run for new membranes.

<!--T7-->

| Variant | New membranes | New studies | New molecules |
|---|---:|---:|---:|
| Full model, MAE | 13.3 | 13.8 | 12.8 |
| No learning (unfitted model) | +0.4 (−1.8 to +2.5) | +0.8 (−0.1 to +1.7) | +1.8 (+0.7 to +3.1) |
| Membrane offsets only, no trees | +0.4 (−1.8 to +2.5) | +0.8 (−0.1 to +1.7) | +1.7 (+0.6 to +3.0) |
| Trees only, no membrane offsets | −0.1 (−0.4 to +0.2) | 0.0 (−0.1 to +0.1) | 0.0 (−0.1 to +0.1) |
| No support factor | −0.1 (−0.3 to +0.2) | 0.0 (0.0 to +0.1) | 0.0 (−0.1 to +0.1) |
| Extra Trees alone | +0.9 (+0.1 to +2.0) | +0.4 (0.0 to +0.8) | +0.3 (−0.1 to +0.7) |
| XGBoost alone | −0.2 (−1.0 to +0.6) | +0.1 (−0.3 to +0.4) | +0.3 (0.0 to +0.6) |
| Refitted on all training rows | 0.0 (−0.1 to +0.2) | 0.0 (−0.2 to +0.1) | −0.2 (−0.4 to +0.1) |
| Damping κ = 5.5 | – | −0.2 (−0.4 to −0.1) | −0.1 (−0.3 to +0.1) |
| Damping κ = 88 | – | 0.0 (−0.2 to +0.3) | +0.2 (−0.1 to +0.5) |
| Coordinate limits halved | – | 0.0 (−0.3 to +0.3) | 0.0 (−0.3 to +0.4) |

<!--/T7-->

Without trees the error returns to that of the unfitted model, so nearly all of the improvement comes from them. The membrane offsets and the support factor, both introduced as safeguards, change the error by 0.1 pp or less in these tests and could be removed. Of the two tree methods, XGBoost alone is close to the average of both on new membranes and new studies and slightly worse on new molecules. Extra Trees alone is worse in all three tests, although the difference on new molecules is not resolved.

Three rows concern choices that might have put HeatDraft at a disadvantage. Refitting on all training rows, including those set aside for inner validation, gave no resolved gain. Halving the limits of all coordinates changed little, so the limits do not hold the model back in these tests. A smaller damping constant lowered the error on new studies by 0.2 pp (0.1 to 0.4). This gain is too small to change the comparison with the matched additive model, and it was found on the test data, so the original value was kept.

### 6.5 What the corrections do

On new studies the learned coordinates change the prediction by 7.0 pp on average and by 2.3 pp at the median, so a minority of observations receive most of the correction. Solutes that the unfitted model predicts above 80% are mainly shifted down, and those it predicts below 40% mainly up (Figure 15c).

Applied one at a time (Figure 15a), the largest effects come from the effective size of neutral solutes on NF membranes (2.1 pp on average), the effective size of charged organics (1.5 pp) and the partition coefficient in RO (0.7 pp). Their value on new studies differs (Figure 15b). Removing the size correction for neutral solutes raises the MAE by 0.16 pp and removing the partition correction by 0.12 pp, in all five fits. Removing the size correction for charged organics lowers it by 0.19 pp on average, so this correction did not transfer between studies, although at least one of the five fits disagrees. The corrections of permittivity and wall affinity for charged solutes were also harmful, in all five fits.

![Size and value of each learned correction, and where corrections act](figures_v3/f11_learned.png)

**Figure 15.** Learned corrections on new studies. (a) Mean absolute change in predicted rejection when a coordinate is applied alone, for the 12 largest coordinates. (b) Rise in MAE when it is removed from the full set; red marks corrections that increased the error. Lines show the range of five fits. (c) Total shift of all 19 coordinates against the uncorrected prediction.

Because each correction belongs to a named quantity, its value can be read (Figure 16a). Charged organics are given an effective size about 11% smaller than their Stokes radius at the median, which lowers their predicted rejection and offsets part of the positive bias of Table 5. The partition coefficient in RO is raised by a median factor of 1.6, with 90% of the values between 0.6 and 6.2. This is the widest correction, on the quantity known least well. Pore radii stay within 7% of the registry for 90% of the rows.

Two fits with different seeds agree on the pattern of most corrections. The mean correlation between them is 0.80 to 0.91, and 0.49 for the pore radius (Figure 16b). The fits share most of their training rows, so this shows that the values are reproducible and not that they are right. Several of the well-reproduced corrections, among them the effective size of charged organics, made predictions on new studies worse. The learned values are traceable corrections, not measurements of the underlying quantities.

![Learned values of the main coordinates and their agreement between fits](figures_v3/f18_values.png)

**Figure 16.** (a) Learned multipliers on the assumed values for the observations of new studies to which each coordinate applies. Circles are medians, thick bars the middle half and thin bars the 5th to 95th percentiles. Grey bands show the reachable range (Table 3). (b) Correlation of the values between two fits with different seeds, averaged over all pairs of fits.

### 6.6 Amount and mix of training data

**Fewer studies.** With a quarter of the training publications (12 per fold), HeatDraft has an MAE of 14.8 pp on new studies, close to the unfitted model at 14.6 pp (Figure 17a). XGBoost and random forest are at 18.6 and 19.3 pp, much worse than the equations without any fitting. The additive trees (17.1 pp) also fall behind, while the matched additive model reaches 15.3 pp. HeatDraft's lead over the matched model is 0.6 pp and not resolved (−0.5 to 1.5), and with half of the publications it is 0.1 pp. The matched model overtakes HeatDraft only with the full set. With half of the studies or fewer, neither improves on the unfitted model by more than 0.2 pp. Part of their advantage over the other learned models comes from the inner validation, which rejects harmful corrections. When both were refitted on a quarter of the publications without it (four rounds with a fixed step of 0.65, on all training rows), the error rose by 0.5 pp for HeatDraft (0.1 to 0.9) and by 1.1 pp for the matched additive model (0.3 to 1.8). HeatDraft was then ahead by 1.2 pp, which is not resolved (−0.2 to 2.5).

![Error against number of training studies, and error on withheld sources with two training pools](figures_v3/f10_data.png)

**Figure 17.** (a) MAE on new studies for three amounts of training data. Vertical lines show the range over five random subsets and seeds. (b) MAE on the withheld sources after training on the base and expanded pools. Small blue dots are five HeatDraft fits that differ only in the random seed, and the dark bar is their mean. Other markers are means of five fits. Additive trees use γ = 0.45.

**Other solute classes.** Table 8 and Figure 17b show the transfer tests, in which the model is trained on several sources and tested on withheld studies.

- **Ions.** The unfitted model overpredicts the withheld ions by 22 pp on average and is no better than a constant (23.7 against 21.1 pp). HeatDraft lowers the error to 17.9 pp, a gain of 5.9 pp (1.1 to 11.3). The matched additive model reaches 18.8 pp and random forest 14.7 pp. With seven withheld studies, none of the differences between HeatDraft and these models is resolved. HeatDraft remains weak where rejection is low. Below 20% its MAE is 58 pp, against 33 pp for the matched additive model and 24 pp for random forest.
- **PFAS.** Learning parameters made the predictions worse. The unfitted model has an error of 9.0 pp, about the same as a constant (9.2 pp). With HeatDraft the error rises to 14.3 pp, by 5.3 pp (0.1 to 9.4), and the five fits range from 9.3 to 20.1 pp. The lowest value belongs to the only fit in which the inner validation rejected every PFAS-specific update. In the other four, updates that reduced the error on the validation studies raised it on the withheld ones. Setting one coordinate at a time to zero shows where the damage arises. The effective size of PFAS accounts for the largest part. In these four fits it is reduced by 3 to 9% at the median on NF membranes, and without this correction the mean error over the five fits falls from 14.3 to 11.2 pp. The corrections of PFAS wall affinity and wall permittivity, which also raise passage, follow with 1.5 and 1.0 pp. The matched additive model stays at 9.8 pp (8.4 to 11.1 in single fits) and is better than HeatDraft by a resolved 4.5 pp (0.9 to 7.0).
- **CECs.** No model is clearly better than a constant (11.7 pp). HeatDraft is worse than the unfitted model by 1.7 pp (0.1 to 3.7). The source covers only 12 compounds.

**Table 8.** MAE (pp) on withheld sources after training on the base pool (4,606 rows) and the expanded pool (6,921 rows). For learned models the mean of five fits with different random seeds is given, with the range in brackets. The constant is the median of the mixed-ion training rows for ions, of the PFAS training rows for PFAS and of the organic training rows for CECs.

<!--T8-->
<table class="num small"><thead><tr><th rowspan="2">Model</th><th colspan="2" class="g">Ions (353)</th><th colspan="2" class="g">PFAS (645)</th><th colspan="2" class="g">CECs (114)</th></tr><tr><th>Base</th><th>Expanded</th><th>Base</th><th>Expanded</th><th>Base</th><th>Expanded</th></tr></thead><tbody><tr><td>Constant (training median of the class)</td><td>21.1</td><td>21.1</td><td>9.2</td><td>9.2</td><td>11.7</td><td>11.7</td></tr><tr><td>Unfitted model</td><td>23.7</td><td>23.7</td><td>9.0</td><td>9.0</td><td>11.8</td><td>11.8</td></tr><tr><td><b>HeatDraft, γ = 0.45</b></td><td>17.9 (16.1–19.1)</td><td>16.0 (15.6–16.4)</td><td>14.3 (9.3–20.1)</td><td>15.3 (13.9–17.3)</td><td>13.5 (13.0–14.0)</td><td>15.4 (13.5–16.6)</td></tr><tr><td>HeatDraft, γ = 0</td><td>17.8 (15.3–19.3)</td><td>16.4 (15.6–16.8)</td><td>14.2 (9.2–19.2)</td><td>15.2 (13.3–17.6)</td><td>12.8 (12.1–13.5)</td><td>14.8 (12.9–16.3)</td></tr><tr><td>Matched additive, γ = 0.45</td><td>18.8 (18.0–20.6)</td><td>20.1 (18.2–21.1)</td><td>9.8 (8.4–11.1)</td><td>9.4 (8.9–9.9)</td><td>12.7 (11.6–14.0)</td><td>13.8 (13.4–14.7)</td></tr><tr><td>Additive trees, γ = 0.45</td><td>18.0 (17.6–18.5)</td><td>19.0 (18.8–19.5)</td><td>10.4 (10.4–10.6)</td><td>10.4 (10.2–10.6)</td><td>13.1 (12.5–13.4)</td><td>14.1 (13.7–14.4)</td></tr><tr><td>Additive trees, γ = 0</td><td>15.7 (15.2–16.4)</td><td>17.3 (17.1–17.7)</td><td>9.4 (9.3–9.5)</td><td>9.5 (9.4–9.5)</td><td>12.1 (11.9–12.3)</td><td>12.8 (12.5–13.0)</td></tr><tr><td>Additive network</td><td>18.5 (17.3–19.9)</td><td>18.5 (16.5–20.3)</td><td>9.4 (9.1–9.7)</td><td>10.2 (9.9–10.8)</td><td>11.6 (11.3–12.1)</td><td>12.3 (12.1–12.4)</td></tr><tr><td>XGBoost</td><td>16.5 (15.6–17.2)</td><td>17.7 (17.2–18.5)</td><td>8.2 (8.1–8.6)</td><td>8.4 (8.0–9.0)</td><td>12.9 (12.5–13.3)</td><td>13.5 (13.2–13.9)</td></tr><tr><td>Band-weighted XGBoost</td><td>20.3 (19.3–21.4)</td><td>21.7 (20.6–22.5)</td><td>8.9 (8.7–9.2)</td><td>9.4 (9.2–9.7)</td><td>15.4 (14.5–15.7)</td><td>17.9 (17.0–18.6)</td></tr><tr><td>Tuned XGBoost</td><td>14.8 (14.4–15.1)</td><td>16.1 (15.5–16.4)</td><td>8.7 (8.5–8.9)</td><td>8.6 (8.4–9.3)</td><td>12.7 (12.4–12.9)</td><td>13.8 (13.5–14.0)</td></tr><tr><td>Random forest</td><td>14.7 (14.4–15.1)</td><td>15.7 (15.5–15.9)</td><td>8.5 (8.4–8.6)</td><td>8.7 (8.5–8.9)</td><td>12.5 (12.1–12.9)</td><td>13.1 (12.8–13.5)</td></tr><tr><td>Tuned random forest</td><td>14.6 (13.5–16.6)</td><td>15.1 (14.8–15.5)</td><td>8.5 (8.1–9.1)</td><td>9.0 (8.8–9.2)</td><td>12.9 (12.6–13.4)</td><td>13.2 (12.7–13.6)</td></tr><tr><td>Neural network</td><td>21.4 (20.1–22.3)</td><td>22.8 (22.1–23.7)</td><td>10.5 (9.7–11.4)</td><td>10.7 (10.0–11.2)</td><td>42.2 (40.5–45.4)</td><td>34.3 (31.6–43.0)</td></tr></tbody></table>
<!--/T8-->

**More data.** The added records, mostly NaCl on RO membranes and salts and dyes on loose NF, tripled the number of training rows below 20% rejection, from 244 to 721. HeatDraft's error on ions fell from 17.9 to 16.0 pp, a change of −1.8 pp that is not resolved (−6.5 to 1.3). The matched additive model did not benefit (18.8 to 20.1 pp). With this pool HeatDraft leads it by 4.1 pp on ions (−2.2 to 11.0). This is the largest advantage in average error over the matched additive model found here, but seven studies are too few to establish it. On PFAS HeatDraft's error rose from 14.3 to 15.3 pp and on CECs from 13.5 to 15.4 pp, the latter resolved (0.7 to 3.2). Most other models changed by less than 2 pp, usually for the worse.

### 6.7 Prediction intervals and response to operating conditions

Nominal 80% intervals covered 75% of the ion, 66% of the PFAS and 79% of the CEC observations after training on the base pool, with mean half-widths of 25, 14 and 25 pp (Table S6). With the expanded pool the coverage was 71%, 59% and 75%. Single fits covered as little as 52% of the PFAS observations. The shortfall is expected when new studies differ from those used for calibration.

The fitted model keeps the expected directions for bromoacetic acid on NF270 (Figure S3). With the base pool, rejection rises from 9% at pH 3 to 53% at pH 7 and above, and it falls from 92% to 4% as ionic strength grows from 1 to 200 mM. With pressure it peaks near 5 bar and falls to 18% at 40 bar. The decline comes from the film correction. At 40 bar the unfitted model computes a flux of about 500 L m$^{-2}$ h$^{-1}$ and $J_w/k_{\rm mt}\approx4$, so the wall concentration is many times the bulk value although the intrinsic rejection keeps rising. Such fluxes are outside normal NF operation, and predictions there are extrapolations.

## 7. Discussion

### 7.1 Correcting parameters or correcting the output

The work started from the expectation that corrections would carry over better to new cases if they were made to physical parameters. The tests do not support it. With the same learners, descriptors and fitting procedure, one correction of the rejection could not be distinguished in accuracy from nineteen corrections of parameters when a membrane was new. It had the lower error when a study was new, and was better when the molecule was new. For PFAS from new studies, correcting parameters was clearly the worse choice. The one large difference in average error in its favour, 4.1 pp for ions with the expanded training pool, rests on seven studies and is not resolved.

There is a plausible reason. HeatDraft can only make changes that its parameters allow within fixed equations. Where the solver predicts complete rejection, its sensitivity to every parameter is small, and the damped targets of Section 3.2 are small as well. An additive model has no such restriction and can lower the prediction directly. If the equations are wrong in form, as they are for coupled ions, or an input is missing, as salinity is here, no parameter represents the error correctly. The learned size of charged organics may be an example. Its median was reduced in all five fits, probably to offset a bias with another origin, and the correction made predictions on new studies worse.

Tsai et al. (2021) found in hydrology that parameters learned through a simulator extrapolated better than those calibrated site by site. The two results are not in conflict. Their comparison was between two ways of estimating parameters, with long records at many sites. Ours is between parameters and output, with a median of 14 observations per study and several inputs unrecorded.

Restricting learning to parameters still has uses. The prediction remains a solution of the transport equations with stated parameter values. Its response to an operating condition follows from those equations, apart from any change that the trees make to the parameters with that condition. Each correction can be read and compared with the literature value, as in Section 6.5. Whether such inspection is enough to recognize a harmful correction was not tested. An additive correction offers one number without a cause. It can also hide a physical model that has failed, as an early version of this work showed (Section 5). Whichever form is chosen, the physical model should therefore be reported alone beside the hybrid.

### 7.2 What the transport equations contribute

On new studies and new membranes the unfitted model had a slightly lower error than XGBoost and random forest, although neither difference is resolved. The best results on new studies came from models that added learning to it. This agrees with the general case for hybrid models when data are limited (von Stosch et al., 2014). Two qualifications apply. The constants of the unfitted model were not fitted to these observations, but its equations were revised while the errors on them were known (Section 2.2). And the advantage holds for organic contaminants only. For the withheld ions the unfitted model was no better than a constant (23.7 against 21.1 pp), and for PFAS the two were about equal (9.0 and 9.2 pp).

For ordering membranes the equations add little to the data sheet. The model distinguishes membranes of one class mainly by small differences between registry radii, and among RO membranes these put more pairs in the wrong order than in the right one. Deriving the radii of all membranes from one consistent measurement, such as neutral-tracer rejection, could reduce this source of error.

### 7.3 Ions and PFAS

The unfitted model overpredicts the withheld ions by 22 pp on average, mostly the poorly rejected ones. Its equations treat each ion as a tracer in a 1:1 electrolyte. In a real salt mixture, ions are coupled by electroneutrality, and a well-retained divalent ion can drive a monovalent one through the membrane until its rejection becomes negative (Yaroshchuk, 2008). Partial loss of the hydration shell in narrow pores also depends on the ion (Richards et al., 2012). The fitted model can imitate these effects only by changing an effective radius, charge or affinity. It recovered part of the average error this way, but it still overpredicted ions rejected below 20% by far more than the models that correct or predict the rejection directly. This fits the view that the form of the equations and not their parameters is at fault, although the present tests do not prove it.

Most PFAS are rejected above 80%, so a constant is hard to beat, and none of the 645 test rows lies below 20%. High rejection of anionic PFAS is well documented for NF (Steinle-Darling and Reinhard, 2008), and a model adds value mainly if it can identify the exceptions. The PFAS coordinates are chosen on a handful of validation studies in which almost every value is high, so a small gain there says little about new studies. The equations then amplify the damage. Near $\lambda=1$ a small reduction of the effective radius raises the passage strongly, whereas a small shift of the output stays small. In the two worst fits a median reduction of the PFAS radius by 8 to 9%, far inside its limits, was the main cause of errors twice as large as without learning (Section 6.6). Bounding the parameters therefore does not bound the error. Leaving the PFAS coordinates at zero is the safer setting until more low-rejection data exist. Our tests also omit censored PFAS values, reported only as above a detection-limited rejection. Models that account for them use more of the available information (Tomsovic et al., 2026).

### 7.4 How much of the error lies in the records

Laboratories that test the same compound on the same membrane sometimes disagree widely. The primary dataset contains 98 compound–membrane combinations reported by more than one publication. For carbamazepine on NF270, study means run from 6% to 87%.

The size of this effect can be estimated from observations with nearly the same recorded conditions. In 48 pairs of publications, covering 45 combinations, pH agrees within 0.1 and pressure within 10%. Half of these pairs differ by less than 1.5 pp. Eleven are practically equal, perhaps because one measurement was reported twice. The rest include large differences, and the average is 9.6 pp. A model that knows only the solute, the membrane name, pH and pressure must give both members of a pair nearly the same value, so its mean absolute error over the two is at least half their difference. That is 4.8 pp on average, against 15.8 pp for HeatDraft on the same observations (Figure 18a), or 30% of its error (18% to 42%). Without the eleven equal pairs it is 6.2 of 16.7 pp. This part cannot be removed by any model restricted to those four inputs. The estimate rests on few pairs and on compounds popular enough to be measured twice.

![Half the difference between studies compared with model error on the same observations, and the largest disagreements](figures_v3/f12_between.png)

**Figure 18.** (a) Cumulative distributions over 48 pairs of publications that report the same compound and membrane at nearly the same pH and pressure: half the difference between the two studies, which is the smallest possible mean error of a model that cannot tell them apart, and the mean error of HeatDraft on the same observations. (b) Study means for the largest disagreements when pH may differ by one unit and pressure by a factor of two. Each point is one publication.

Variation between coupons, unreported salinity and cross-flow, short tests with adsorbing compounds and analytical error can all contribute, and the data do not separate them. Salinity alone matters: assuming 1 mM or 50 mM in place of 10 mM moves the average error of the unfitted model by about half a point in either direction (Figure 10). Reporting water flux, salinity, temperature, cross-flow velocity, test duration and the NaCl rejection of the coupon would allow the causes to be separated. All but the last are already inputs of the transport model.

### 7.5 Limitations

**Physics.** The model contains no coupled ion transport, no swelling of the pore with pH or salinity, no fouling and no recovery along a module. Passage is limited to one, so negative rejection cannot be predicted. The Donnan and dielectric terms use the average charge of a partly ionized solute, which is inaccurate near its $\mathrm{p}K_a$ and concerns about 12% of the primary rows. The Stokes radius stands in for the Born radius. The wall osmotic pressure assumes complete salt retention at the wall. Several constants are assumptions (Table S3). Their influence on the average error is modest when they are changed one at a time (Figure 10), but combinations were not examined, and a single prediction can change much more than the average.

**Inputs.** Registry properties replace coupon properties. For the primary dataset, salinity, temperature and hydrodynamics are defaults, so errors in them are absorbed by the learned coordinates. A coordinate fitted under these conditions should not be read as a membrane property. Some registry radii were themselves derived from rejection data, so a new membrane in these tests is better characterized than one whose pore radius has never been estimated. The compilations probably still contain errors that we have not found.

**Evaluation.** The splits were reused during development of HeatDraft, which favours it over the comparators. The matched additive model, the ranking rules and the reliability test were added after the design was fixed. Many differences were examined without correction for multiple comparisons, so single intervals that narrowly exclude zero carry little weight. When the three groupings are resampled together, no difference between HeatDraft and the unfitted model or any other learned model remains resolved on the primary dataset (Table S9). The matched additive model starts from the same equations and shares the procedure developed for HeatDraft, so its result concerns the place of the correction and says nothing about additive models in general.

### 7.6 Use in practice

- **A new compound on a membrane with many measurements.** A model that learns rejection or its error directly, trained on data for that membrane, is the most accurate choice tested here.
- **A new study or a new membrane.** Start from the transport equations. An additive correction lowered the average error on new studies, and no correction gave a resolved gain on new membranes.
- **Choosing between membranes.** The nominal cut-off is a sufficient first guide between classes and among NF membranes. Among RO membranes neither the cut-off nor the models are reliable. The transport model adds an estimate of the rejection itself and shows whether size, charge or partitioning controls it.
- **Planning measurements.** A high predicted rejection that rests on charge calls for tests across pH and salinity. One that rests on size calls for a neutral tracer of similar radius to check the effective pore size of the coupon. Where film effects dominate, flux and mixing must match between tests.

None of the models is accurate enough to replace a test. The average error on new studies is 13 to 16 pp for organic contaminants and 31 to 42 pp for those that are poorly rejected. About half of HeatDraft's predictions below 20% were wrong, so a predicted low rejection should be confirmed by measurement. The intervals of Section 6.7 are too optimistic to support a treatment guarantee.

## 8. Conclusions

This work asked in which situations correcting the parameters of a transport model predicts solute rejection better than learning rejection directly.

1. **Transport calculation.** With literature and registry values alone, the nine-stage model predicted 1,501 observations of organic contaminants with an MAE of 14.6 pp, against 18 to 19 pp for a constant. Changing one assumption at a time moved this error by at most 0.7 pp, except for removing the spread of pore sizes. That raised it by 1.4 pp, and by 0.5 pp once the mean pore radius was refitted, and neither rise was resolved.
2. **Learning restricted to parameters.** Nineteen bounded coordinates lowered the error by 2.0 pp on new molecules. The reductions on new studies (0.8 pp) and new membranes (0.5 pp) were within their uncertainty. The fitted values can be traced to named quantities and were reproducible between fits, but several reproducible corrections made predictions on new studies worse, so they are not measurements of those quantities.
3. **Comparison on unseen cases.** An additive correction fitted by the same procedure could not be distinguished in accuracy from the parameter correction on new membranes. It had the lower error on new studies (13.2 against 13.8 pp, not resolved) and on new molecules (11.0 against 12.6 pp, resolved when molecules are resampled, but not when studies and membranes are resampled as well). Below 20% rejection on new membranes HeatDraft had a resolved lead. On new studies, where the predictions were also grouped by their own value, its smaller error at low rejection came from more widely spread predictions and not from better identification of poorly rejected solutes. HeatDraft had lower errors than XGBoost and random forest on new studies and membranes, mostly within the uncertainty, and a higher error than XGBoost on new molecules. No model ordered membranes better than the cut-off on the data sheet.
4. **What limits accuracy.** Three limits were identified. The first is the records. Salinity, flux and temperature are missing from the primary data, and where two studies report the same compound and membrane at nearly the same pH and pressure, 4.8 of HeatDraft's 15.8 pp could not be removed by any model restricted to compound, membrane name, pH and pressure. The second is the treatment of each ion as a tracer. Parameter learning lowered the error on withheld ion studies from 23.7 to 17.9 pp, but random forest reached 14.7 pp, and HeatDraft still overpredicted poorly rejected ions strongly. The third is the scarcity of low rejections. On withheld PFAS studies, almost all highly rejected, parameter learning raised the error from 9.0 to 14.3 pp and was unstable between fits, while the matched additive correction stayed at 9.8 pp. Adding 2,315 observations from other sources gave HeatDraft no resolved improvement.

The answer to the question is largely negative. In none of the tests did restricting the correction to parameters give a resolved gain in average error over correcting the output by the same procedure. The restriction is worth its cost where the reason for a prediction matters, because every correction belongs to a named quantity and can be compared with its literature value. The transport equations are most useful when the study or the membrane is new, and direct learning is sufficient when only the compound is new.

Two pieces of further work are most needed. One is a prospective test on measurements made after the models are fixed, with flux, salinity and NaCl rejection recorded for every coupon. The other is to replace the tracer treatment of ions with a coupled multicomponent solution in the same framework and to see how much of the ion error it removes.

## Data and code availability

Public data sources are linked in the references. The primary compilation, the model code and the scripts for all tests, tables and figures are in the project folder (Section S11). Row-level predictions are stored with the runs and are not part of the version-controlled repository. A citable archive has not yet been deposited.

## Nomenclature

| Symbol | Meaning | Symbol | Meaning |
|---|---|---|---|
| $A$ | water permeance, m Pa$^{-1}$ s$^{-1}$ | $V_b$ | molar volume at boiling, cm$^3$ mol$^{-1}$ |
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
| $e_i$ | error of observation $i$, pp | $n_b$ | training rows in rejection band $b$ |
| $s_{ij}$ | scaled sensitivity to coordinate $j$, pp | $\kappa$ | damping constant of the fitting targets, pp$^2$ |
| $G_i$ | support factor | $\bar P_k$ | passage of route $k$ |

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
- Šurlan, J., Galinha, C. F., Maravić, N., Brazinha, C., Antić, I., Živančev, J., Đurišić-Mladenović, N., Šereš, Z., & Crespo, J. G. (2025a). Pharmaceuticals, pesticides, and poly- and perfluoroalkyl substances at surface water occurrence levels—impact of compound specific physicochemical properties on nanofiltration and reverse osmosis processes. *Membranes*, 15(12), 358. [Article](https://doi.org/10.3390/membranes15120358)
- Šurlan, J., Galinha, C. F., Maravić, N., Brazinha, C., Antić, I., Živančev, J., Đurišić-Mladenović, N., Šereš, Z., & Crespo, J. (2025b). Raw and analyzed data for manuscript “Pharmaceuticals, Pesticides, and Poly- and Perfluoroalkyl Substances at Surface Water Occurrence Levels—Impact of Compound Specific Physicochemical Properties on Nanofiltration and Reverse Osmosis Processes” [Data set]. Zenodo. [Data set](https://doi.org/10.5281/zenodo.17732831)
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

**Identity.** Structures are read as canonical SMILES. Salt counter-ions and hydrates are removed and documented errors repaired. A reported molar mass $M$ must agree with the structure within the larger of 5 Da and 10%, or with one of its common salts. The check is skipped for the structures repaired by hand (Table S8).

**Admissible range.** The model returns no prediction for pH outside 0–14, temperature outside 273–353 K, molar mass outside 5–2,000 Da, ionic strength above 6 M, flux above $5\times10^{-3}$ m s$^{-1}$ or pressure above 15 MPa. These are computational limits. The range in which accuracy was tested is that of the datasets.

**Defaults.** Missing temperature is set to 298.15 K, ionic strength to 10 mol m$^{-3}$, divalent cations to zero and the feed concentration of the trace solute to $10^{-3}$ mol m$^{-3}$. A record with a flux but no pressure uses 10 bar for the pore radius. Missing cross-flow velocity takes the value in Table S1, and an unknown cell is treated as a flat channel, which applies to all primary observations. A missing contact angle is set to 55° and a missing zeta potential to −20 mV. The added aqueous records also use nominal pH 7, and nominal pressure and feed concentration where the source gives none.

**Diffusivity.** A reported value is tested in m² s$^{-1}$ and in cm² s$^{-1}$. The reading closer to the Hayduk and Laudie (1974) estimate, $D=1.326\times10^{-8}\mu^{-1.14}V_b^{-0.589}$ m² s$^{-1}$ with $\mu$ in cP and $V_b$ in cm³ mol$^{-1}$, is accepted if it lies within a factor of 1.75 and does not exceed $2.2\times10^{-9}$ m² s$^{-1}$. Otherwise the estimate itself is used. PFAS, inorganic ions and the CEC study always use estimated or tabulated values.

**Membranes outside the registry.** Such membranes receive the class values of Table S7 (last rows). If a molecular-weight cut-off $M_c$ is reported, the pore radius is $0.38(M_c/250)^{1/3}$ nm, limited to 0.24–0.75 nm and to 0.31 nm for RO. The added aqueous records report their own permeance and in part their own pore radius. A cut-off of 700 Da and a radius of 0.58 nm fill the gaps for the loose NF membranes of Zhang et al. (2025).

### S2. Transport relations not given in the main text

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

### S5. Comparator settings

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

### S6. Prediction intervals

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

### S7. Membrane registry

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

### S8. Corrections to the source data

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

### S9. Additional results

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

### S10. Earlier versions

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

### S11. Files and reproduction

The primary workbook is `data/Nature paper.xlsx` (SHA-256 `26366f0a…56da749`). The benchmark of Section 6 is run by `heatdraft/training/run_m10_final.py`, which stores every prediction in `runs/m10_final/`. `paper/analysis.py`, `paper/sensitivity.py`, `paper/pfas_failure.py`, `paper/no_validation.py` and `paper/make_tables.py` compute the statistics and tables from these files. `paper/figures.py` and `paper/fig3d_geometry.py` draw the figures, and `paper/build_paper.py` builds this document. The 3D figures are ray-marched from the stated radii and from molecular conformers by `paper/render3d.py`. The usage of each script is given at its head.
