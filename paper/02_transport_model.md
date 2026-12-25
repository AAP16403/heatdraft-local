# 2. Transport model

## 2.1 Physical picture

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

## 2.2 Order of the calculation

The model evaluates nine stages in a fixed order (Figure 3). Stages 0–2 describe the feed, Stages 3–4 the membrane and water flow, Stages 5–6 the passage through the selective layer, and Stages 7–8 the conversion to a reported rejection. The order follows the physical dependencies. For example, pH sets the charge of the solute (Stage 2) and of the membrane (Stage 3) before either is used to compute exclusion (Stage 6).

The stages are programmed so that the software can apply the chain rule through the whole calculation (automatic differentiation). This gives the derivative of predicted rejection with respect to any parameter, which Section 3 uses for training. The equations below use $\operatorname{clip}(x,a,b)$ for limiting $x$ to $[a,b]$ and $S(x)=1/(1+e^{-x})$ for the logistic function.

The *unfitted model* is this calculation before any learning. Its constants are of two kinds. Some come from the literature, and others were set by us because no measured value was available (Sections 2.10 and S2). No constant was obtained by regression on the benchmark. The equations were, however, revised several times while the errors on the primary dataset were known, so the error of the unfitted model may be somewhat optimistic. Section 6.1 reports how strongly it depends on each assumed constant.

![Space-filling molecules at pore entrances of three membranes, drawn to one scale](figures_v3/f2_truescale3d.png)

**Figure 2.** Four solutes at the pore entrances of three commercial membranes, drawn to one scale. Molecules are lowest-energy conformers with van der Waals surfaces, and the pale sphere has the entry radius $r_e$ used by the model. $\Phi_s=(1-\lambda)^2$ is the steric partition for a single pore of the median radius. Observed values are medians over the primary dataset at mixed pH and pressure.

![Order of the nine calculation stages and the points where learned parameters enter](figures_v3/f0_chain.png)

**Figure 3.** The nine stages and the learning loop. Learned coordinates enter at the stages shaded blue. Corrections of solute size act inside the pore calculation of Stage 6, and the mass-transfer correction also reaches Stage 7. The lower right box is used in training only.

## 2.3 Feed state (Stages 0–2)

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

## 2.4 Membrane state (Stage 3)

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

## 2.5 Water flux and the wall concentration (Stage 4)

Sherwood correlations for flat channels, spacer-filled channels (Schock and Miquel, 1987) and stirred cells give the mass-transfer coefficient $k_{\rm mt}$ (Table S1). Where the water flux $J_w$ was not measured, the model solves for it together with the osmotic load at the wall:

$$
J_w=A(T)\left[\Delta P-\sigma_{\rm salt}\,\pi_b\exp\!\left(\frac{J_w}{k_{\rm mt}}\right)\right].
$$

The exponential links flux and wall concentration in both directions, an effect visible in the flux decline of RO cells fed with salt (Sutzkover et al., 2000). A damped fixed-point iteration of at most 16 steps solves the equation. The expression takes the background salt to be fully retained at the wall and uses the mass-transfer coefficient of the trace solute for it. The coefficient $\sigma_{\rm salt}$ describes the background salt and is set by membrane class. The osmotic pressure $\pi_b$ treats the electrolyte as a mixture of 1:1 and 2:1 salts. This overstates the ion count, and therefore $\pi_b$, by a factor of 2 for Na$_2$SO$_4$ and 2.5 for MgSO$_4$.

## 2.6 How a pore excludes a solute (Stage 6, porous routes)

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

## 2.7 Routes for different solutes (Stages 5 and 6)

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

## 2.8 From intrinsic to reported rejection (Stages 7 and 8)

Film theory gives the apparent rejection from the intrinsic value (Brian, 1965):

$$
R=\frac{R_{\rm int}\,e^{-J_w/k_{\rm mt}}}{1-R_{\rm int}\left(1-e^{-J_w/k_{\rm mt}}\right)} .
$$

Hydrophobic neutral solutes also adsorb to the membrane, and a short test then overstates rejection (Kimura et al., 2003). Where a test duration is recorded, the model compares it with an estimated breakthrough time from a Langmuir isotherm and raises the predicted apparent rejection accordingly. The correction decays exponentially with time and is negligible for solutes with $\log D$ well below 2. It changes the prediction by more than 0.5 points for 94 primary observations. The recorded durations are partly default values (Section 4.2), so the correction is uncertain in single cases.

## 2.9 Behaviour of the unfitted model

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

## 2.10 Established relations and assumptions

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
