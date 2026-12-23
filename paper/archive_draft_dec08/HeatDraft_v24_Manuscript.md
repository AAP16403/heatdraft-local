# Bounded transport-parameter learning for solute rejection in nanofiltration and reverse osmosis

## Abstract

Literature compilations for nanofiltration (NF) and reverse osmosis (RO) contain mostly high-rejection observations, leaving fewer observations to evaluate predictions at low rejection. We evaluated HeatDraft, a hybrid model that uses tree ensembles to adjust bounded parameters of a differentiable transport model. Across six harmonized datasets, 52.1–82.8% of observations were in the 80–100% rejection band. On trace organic contaminants, one fixed HeatDraft configuration achieved mean absolute errors (MAEs) of 13.28 percentage points (pp) for held-out membranes (1,348 observations) and 13.63 pp for held-out studies (1,501 observations). The lowest MAEs among the comparison regressors were 13.67 and 14.75 pp, respectively. On held-out membranes, the MAE below 20% rejection was 25.8 pp, compared with 30.1 pp for band-weighted XGBoost. On the molecule-disjoint split, XGBoost achieved 11.34 pp and HeatDraft achieved 12.92 pp. Expanding the training set from 4,668 to 6,983 observations reduced HeatDraft's MAE from 18.27 to 16.70 pp on held-out ion studies and increased it from 9.19 to 14.50 pp on held-out per- and polyfluoroalkyl substance (PFAS) studies. Empirical coverage of nominal 80% intervals ranged from 62.5% to 76.8% across the three base-training holdouts. These results identify where bounded parameter learning aids transfer and show why evaluation should report errors by rejection band and test how training-data expansion affects each solute class.

**Keywords** — Nanofiltration, reverse osmosis, contaminant rejection, hybrid modeling, grouped validation, PFAS

## 1. Introduction

Nanofiltration (NF) and reverse osmosis (RO) can remove a wide range of dissolved contaminants, but performance depends on the solute, membrane and feedwater conditions. Experiments with the same membranes across different pH values and compound classes illustrate this dependence even at environmentally relevant concentrations (Šurlan et al., 2025a). Screening methods must distinguish between conditions that give high rejection and those under which appreciable solute passage remains. A model can achieve a low aggregate error when high rejection is common while giving less useful estimates for the latter conditions.

Mechanistic models represent several of the processes that govern this variation. The Donnan–steric pore model with dielectric exclusion describes solute partitioning and hindered transport in charged NF membranes (Bowen and Welfoot, 2002). Solution–diffusion provides a phenomenological description of transport through dense membranes (Wijmans and Baker, 1995). Wang and Lin (2021) review the pore model, and Heiranian et al. (2023) discuss solution–diffusion and competing descriptions of RO water transport. These models require quantities such as effective pore radius, membrane charge and solute permeability that are often unavailable for the tested membrane coupon. Reported pH, ionic strength and hydrodynamics also vary across studies. An aqueous benchmark assembled from the literature therefore combines variation in transport conditions with differences in which inputs were measured.

Data-driven studies have quantified how solute, membrane and operating descriptors relate to rejection. Jeong et al. (2021) assessed machine learning for organic micropollutant rejection and examined the consequences of changing the split protocol. Wang et al. (2024) incorporated domain-informed descriptors for trace organic contaminants. Zhao et al. (2026) used molecular fingerprints and transport-derived descriptors to predict hydrophilic micropollutant rejection. Jeong et al. (2023) investigated the relationships learned for ion rejection. For per- and polyfluoroalkyl substances (PFAS), Tomsovic et al. (2026) explicitly modeled right censoring from analytical limits. Their published fitting protocol excluded observations below 50% rejection. Differences in target range, censoring and split design limit comparisons of headline errors between studies. Grouping observations by the deployment unit of interest provides a more informative assessment of transfer when literature rows share compounds, membrane models or study protocols (Roberts et al., 2017).

For membrane screening, the intended decision determines which test matters. A new membrane model calls for a membrane-held-out evaluation. A familiar membrane treating a previously unseen compound calls for a molecule-held-out evaluation. A new study can also change several conditions at once, including feed composition and measurement practice. These tasks help explain why a single aggregate ranking can hide a deployment-specific weakness. Passage is particularly important at high rejection. For the same feed concentration, a prediction of 95% rejection implies five times the permeate concentration implied by 99% rejection.

HeatDraft developed in response to two problems. Early global adjustments transferred unevenly across studies and solute classes. Later regime-specific models improved some predictions while allowing large shifts in fitted pore radii. We therefore retained the transport pathway for each prediction and used transport sensitivities to decide which bounded parameters the trees could adjust. Earlier parameter-learning hybrids establish the general approach (Psichogios and Ungar, 1992). The question here is whether the resulting NF/RO model improves prediction on the membrane, study or compound groups for which it will be used. Section 2 follows the calculation from feed inputs to permeate rejection. Section 4 relates the early failures to the final grouped comparisons, the expansion of the training set and the remaining limitations.

## 2. Transport model and closure learning

### 2.1 Sequential transport model

A HeatDraft prediction begins with a solute identity, a membrane description, and the conditions of the filtration experiment. The target is the percentage of solute rejected relative to the bulk feed. To estimate it, the model first establishes the physical state of the feed (Stages 0–2). It then calculates the membrane state and water flux (Stages 3–4), uses these quantities to route and combine passage pathways (Stages 5–6), and translates intrinsic passage into apparent rejection (Stages 7–8). For example, a change in feed pH can alter solute charge before the membrane charge and the strength of electrostatic exclusion are evaluated. This ordering keeps the dependencies explicit when comparing experiments conducted under different conditions.

HeatDraft combines fixed calculation rules with bounded constitutive closures. A closure supplies a quantity such as an effective pore radius, a solute entry-radius scale or a membrane–water partition coefficient that the available record cannot determine directly. The same flow of calculations is used to evaluate the effect of a closure adjustment. In the fitted model this makes the rejection sensitivity to a parameter available for training, as described in Section 2.2. The learned parameters enter the individual transport calculations described below.

#### Stage 0. Chemical identity, units and prediction eligibility

**Identify the solute and membrane.** The organic loaders resolve structures to canonical SMILES and InChIKeys. The connectivity block is used for grouping in molecule-held-out validation. Source-specific processing can strip salt or hydrate fragments and repair documented structure errors. For a structure without a verified repair and a valid reported mass, the identity check ordinarily accepts agreement within $\max(5~\mathrm{Da},0.10M_{\rm rep})$ with the parent or original structure. The resolver also checks specified named salt adducts. This prevents a counterion or a hydration fragment from being carried forward as if it were the permeating organic solute. Inorganic datasets supply their ion identity and valence separately. The model maps known membrane aliases to registry entries so that literature measurements and nominal properties refer to a consistent membrane label.

**Convert values and retain availability.** Pressure and flux enter the engine in Pa and m s$^{-1}$, respectively. The conversions are $1~\mathrm{bar}=10^5~\mathrm{Pa}$, $1~\mathrm{L\,m^{-2}\,h^{-1}}=2.77778\times10^{-7}~\mathrm{m\,s^{-1}}$, and $1~\mathrm{L\,m^{-2}\,h^{-1}\,bar^{-1}}=2.77778\times10^{-12}~\mathrm{m\,Pa^{-1}\,s^{-1}}$. Ionic strength in mM is numerically equal to ionic strength in mol m$^{-3}$. Background ionic strength $I$ and the trace solute feed concentration $c_f$ are separate inputs. Using $c_f$ as a substitute for $I$ would give an erroneously long electrostatic screening length in a saline feed containing a dilute contaminant. The batch retains field-availability indicators so a missing value can select a fallback or prevent scoring, depending on the variable.

**Establish whether a point prediction is supported.** The point engine requires a valid identity and membrane class, an available pH between 0 and 14, and usable hydraulic input. If flux is available, its admissible range is $0<J_w\le5\times10^{-3}$ m s$^{-1}$. Otherwise pressure must satisfy $0<\Delta P\le15$ MPa. The numerical input ranges also cover temperature from 273.15 to 353.15 K, molar mass from 5 to 2,000 Da and ionic strength from 0 to 6,000 mol m$^{-3}$. Rows outside the engine's domain can trigger abstention. These limits are computational admissibility checks. The range over which prediction accuracy has been tested is determined separately by the evaluation cohorts.

Temperature and ionic strength fall back to $T_0=298.15$ K and 10 mol m$^{-3}$ when missing from the canonical record. Cross-flow velocity uses the geometry-specific fallback in Stage 4 when its availability indicator is false. A prediction made with such values is conditional on those assumptions. In particular, a fill value introduced during batching does not satisfy the pH availability check. A finite value supplied by a source loader can satisfy it, making upstream provenance important. This matters when reading Section 3, where the candidate dataset and the scored subset can differ.

#### Stage 1. Bulk properties and molecular geometry

The same temperature influences mass transfer, hydraulic permeance and electrostatic screening through separate quantities. At fixed membrane and solute, the engine updates water viscosity $\mu$ and relative bulk permittivity $\varepsilon_b$ as

$$
\begin{aligned}
\mu(T)&=\mu_{25}\exp\left[\frac{E_\mu}{R_g}
\left(\frac1T-\frac1{T_0}\right)\right],\\
\varepsilon_b(T)&=78.36\exp[-0.00458(T-T_0)] .
\end{aligned}
$$

Here $R_g$ is the gas constant, $\mu_{25}=8.90\times10^{-4}$ Pa s and $E_\mu=16.5$ kJ mol$^{-1}$. The viscosity decreases as the water warms, increasing aqueous diffusivity at a fixed hydrodynamic size. The permittivity enters Stage 2 screening and the dielectric partition calculations in Stage 6. The model also uses $\rho=\rho_{25}[1-2.57\times10^{-4}(T-T_0)+0.75S]$, with $\rho_{25}=997.05$ kg m$^{-3}$ and $S$ an estimated salt mass fraction. For nonnegative divalent-cation concentration $c_d$, it approximates $S$ by $10^{-6}[58.44(I-I_d)+111I_d/3]$, where $I_d=\min(I,3c_d)$. This treats the remaining ionic strength as a NaCl equivalent and the divalent contribution as a calcium chloride equivalent. The resulting density enters the Reynolds and Schmidt numbers, rather than specifying a complete multicomponent electrolyte composition.

**Reference diffusivity and hydrated radius.** The organic loaders can estimate the reference diffusivity from the dilute-water correlation of Hayduk and Laudie (1974):

$$
D_{\rm HL}=\frac{1.326\times10^{-8}}{\mu_{\rm cP}^{1.14}V_b^{0.589}}\quad \mathrm{m^2\,s^{-1}},
$$

with viscosity expressed numerically in cP and the estimated molar volume at the normal boiling point $V_b$ in cm$^3$ mol$^{-1}$. The loader evaluates both m$^2$ s$^{-1}$ and cm$^2$ s$^{-1}$ interpretations of ambiguous reported values. It selects the closer interpretation on a multiplicative scale if it falls within a factor of 1.75 of $D_{\rm HL}$ and at or below $2.2\times10^{-9}$ m$^2$ s$^{-1}$. Otherwise it uses $D_{\rm HL}$. This is a source harmonization rule for organic diffusivities. It is especially important because a unit error propagates in opposite directions to the estimated diffusivity and the inferred size.

The engine then evaluates the Stokes–Einstein temperature scaling and radius:

$$
D_\infty(T)=D_{25}\frac{T\mu_{25}}{T_0\mu(T)},\qquad
r_s=\frac{k_BT}{6\pi\mu(T)D_\infty(T)} .
$$

At fixed $D_{25}$, substitution cancels the temperature and viscosity factors in the radius, yielding $r_s=k_BT_0/(6\pi\mu_{25}D_{25})$. Thus the default path changes aqueous mobility with temperature while retaining the implied hydrated size (Figure 1a). If $D_{25}$ is unavailable but a Stokes radius is supplied, the engine uses that radius. The Stokes radius represents hydrodynamic drag. It need not equal the minimum dimension presented by an elongated molecule at a pore entrance.

**From hydrated radius to entry radius.** Let $\alpha$ denote the stored shape aspect ratio and $r_{\min}$ the minimum projection radius, when available. With $H(u)=u^2(3-2u)$ and $u=\operatorname{clip}[(\alpha-1.25)/1.25,0,1]$, the entry estimate is $r_e=(1-w)r_s+w\min(r_s,r_{\min})$, where $w=0.35H(u)$. With no usable projection the weight is zero. The smooth transition allows elongated molecules to present a narrower dimension while keeping the hydrodynamic radius in the aqueous transport terms. It approximates orientation through a bounded interpolation.

For PFAS, the code uses a separate concentration-dependent adjustment. It defines a nominal critical micelle concentration $C_{\rm mc}=10^{4.5-0.45n_{\rm CF_2}}$ mol m$^{-3}$ and $x=c_f/C_{\rm mc}$. The monomer fraction $f_m$ is $1-0.15H(\operatorname{clip}[(x-0.1)/0.9,0,1])$ up to $x=1$ and $0.85/x$ above it. The resulting radius is $f_mr_e+(1-f_m)\max(r_e,1.5l_{\rm tail})$, where $l_{\rm tail}=0.154+0.1265(n_{\rm CF_2}+1)$ nm. This heuristic is inactive below one tenth of the nominal threshold. Species-specific aggregation thresholds and the aggregate size distribution would require additional measurements or a separate association model.

**Hydraulic permeance.** The temperature correction to pure-water permeance is $A(T)=A_{25}\exp[k(T)(1/T_0-1/T)]$. For polyamide, $k(T)=[3020(1-w_T)+2640w_T]$ K and $w_T=[1+\exp(-(T-T_0)/2)]^{-1}$, with the temperature difference evaluated in kelvins. Other registered polymer categories use their own coefficient pairs. This is a distinct empirical correction for pressure-driven water transport and enters the water-flux calculation even though the implied solute Stokes radius stays fixed.

#### Stage 2. Solution chemistry and charge

The feed can contain multiple protonation states of the same solute. Their proportions can change substantially across an operating pH range. For example, experiments with pharmaceutical solutes have shown why speciation can matter more in loose NF, where electrostatic and size exclusion both contribute, than in tighter membranes where steric exclusion dominates (Nghiem et al., 2005). HeatDraft therefore computes the solute charge distribution before evaluating membrane charge or selecting a transport pathway.

**Conditional dissociation constants.** Consider a step where state $j-1$ of charge $z_a$ loses a proton to give state $j$ of charge $z_a-1$. With pH interpreted as a hydrogen-ion activity, the concentration ratio is $10^{\mathrm{pH}-\mathrm{p}K_a}$ multiplied by the parent-to-product activity-coefficient ratio. Under the ionic-strength approximation used here, incorporating that ratio into an apparent $\mathrm{p}K_a$ gives the coefficient $z_a^2-(z_a-1)^2=2z_a-1$. The implementation combines this correction with a van 't Hoff temperature term:

$$
\begin{aligned}
\mathrm{p}K_a^\prime
&=\mathrm{p}K_a(T_0)+\frac{\Delta H}{R_g\ln 10}
    \left(\frac1T-\frac1{T_0}\right) \\
&\quad+\mathbf 1_{I>20}(2z_a-1)A_{\rm DH}(T)
    \left(\frac{\sqrt{I_M}}{1+\sqrt{I_M}}-0.3I_M\right),\\
A_{\rm DH}(T)&=0.509\left[\frac{\varepsilon_b(T_0)T_0}{\varepsilon_b(T)T}\right]^{3/2}.
\end{aligned}
$$

$I_M=\operatorname{clip}(10^{-3}I,0,0.5)$ is the numerical molar ionic strength in mol L$^{-1}$. The Davies-type correction (Davies, 1938) is gated at $I>20$ mol m$^{-3}$ and capped in concentration by the code. The switch can introduce a small discontinuity at 20 mM. The cap does not extend the activity model's chemical validity to concentrated brines. The temperature term uses a fixed model enthalpy of 45 kJ mol$^{-1}$ for monoprotic bases, both dibasic steps and the upper amphoteric step, and zero for the other steps. It represents a temperature dependence when compound-specific dissociation enthalpies are unavailable.

**Species fractions and transport descriptors.** The engine sorts a diprotic pair into lower and upper $\mathrm{p}K_a$ values before applying the step-specific corrections. From the sequential dissociation ratios, it forms the relative weights $1$, $10^{\mathrm{pH}-\mathrm{p}K_{a,1}^\prime}$ and $10^{2\mathrm{pH}-\mathrm{p}K_{a,1}^\prime-\mathrm{p}K_{a,2}^\prime}$ and divides each by their sum. Monoprotic species use the first two weights. The implementation clips log weights before a stable normalization. Explicit single-site acid or base labels take precedence over an extra tabulated $\mathrm{p}K_a$. Neutral and inorganic labels bypass the protonation calculation. One specific shortcut treats a classified diacid with a single available dissociation constant and reported charge below −1.5 as a transition from neutral to divalent. When a speciation class or dissociation data are missing, the code can use legacy class rules or the reported-charge fallback. These choices make provenance of the class and $\mathrm{p}K_a$ fields important near a transition.

| Class | Species charges in increasing deprotonation | Parent charges used in the activity correction |
|---|---|---|
| Monoprotic acid | 0, −1 | 0 |
| Monoprotic base | +1, 0 | +1 |
| Diprotic acid | 0, −1, −2 | 0, −1 |
| Diprotic base | +2, +1, 0 | +2, +1 |
| Ampholyte | +1, 0, −1 | +1, 0 |

Only the fraction-weighted mean $\bar z=\sum_j\alpha_j z_j$ sets the sign of the solute charge term used for Donnan partitioning. The dielectric calculation uses $z_{\rm rms}^2=\sum_j\alpha_j z_j^2$ with the additional term $2\alpha_{\rm zw}$ for an identified zwitterionic middle state. The latter activates for an ampholyte with corrected lower $\mathrm{p}K_a<6.5$ and upper $\mathrm{p}K_a>5.5$. It is a proxy for two oppositely charged groups. A nearly zero $\bar z$ can therefore coexist with a substantial dielectric penalty (Figure 1c). The solver uses these summary descriptors. It does not independently solve transport of every protonation state through the membrane.

**Hydrophobicity and electrostatic screening.** If $\alpha_{\rm n}$ is the fraction assigned to the net-neutral state, the fallback distribution coefficient is $\log D_{\rm pH}=\log K_{\rm ow}+H_D(\mathrm{pH})$, with $H_D(p)=\log_{10}\{\max[\alpha_{\rm n}(p)+10^{-3}(1-\alpha_{\rm n}(p)),10^{-4}]\}$. The factor $10^{-3}$ approximates weaker partition of ionized species into octanol. If both measured distribution coefficients at pH 5.5 and 7.4 are present, the engine instead interpolates on the log scale between the anchors. Beyond the anchor range it adds $H_D(p)-H_D(p_{\rm anchor})$ to the nearest anchor. The result informs membrane affinity and transient sorption. The separate Debye length $\lambda_D=\sqrt{\varepsilon_0\varepsilon_b R_gT/(2F^2\max(I,10^{-3}))}$ gives the screening length in metres with $I$ in mol m$^{-3}$. At 25 °C the model gives approximately 9.6 nm at 1 mM and 0.96 nm at 100 mM (Figure 1d). This screening calculation uses the actual input ionic strength subject to its floor, independently of the cap in the activity correction.

![Implemented temperature, speciation and screening response under specified inputs](figures/fig_feed_state.png)

**Figure 1.** Feed-state calculations from the implemented model. (a) Relative aqueous diffusivity and Stokes radius for fixed reference diffusivity. (b) Anionic fraction of a representative monoprotic acid with reference $\mathrm{p}K_a=4.5$ at two ionic strengths. (c) Net and dielectric charge descriptors of a representative ampholyte with reference $\mathrm{p}K_a$ values of 3 and 9 at 10 mM. (d) Debye length as a function of background ionic strength. Panels b–d use 25 °C. These curves show calculated state variables under specified inputs. Membrane charge, pore size, and hydraulic conditions enter the subsequent rejection calculation.

In Figure 1b the modeled acid crosses 50% anionic fraction near its apparent dissociation constant. Measurements near that transition are particularly sensitive to pH reporting. At higher ionic strength, the two effects should be kept distinct. Ionization can increase at a given pH even as the spatial reach of electrostatic interactions decreases. Stage 3 combines the calculated solute state with membrane charge and pore geometry. A change in pH can therefore affect partitioning even when molecular mass is unchanged, and similar solute charge distributions can give different passage under different salinity or membrane conditions.

#### Stage 3. Membrane geometry, fixed charge and pore dielectric

Stage 2 describes the solute in the bulk feed. To estimate whether it can enter the selective layer, the model also needs the space available to it, the sign of the membrane charge, and the energetic cost of transferring it from bulk water into a pore. Stage 3 calculates these three quantities separately. This matters because, for example, raising pressure can constrict a pore even when the feed pH and solute speciation are held fixed.

**Geometry under pressure.** Let $r_{p,0}$ be the uncompacted pore radius after any bounded membrane correction and let $r_p$ be the radius used at the operating pressure. The point model applies a capped linear strain $\epsilon_c$ and infers an effective length per porosity $\ell_p$ from pure-water permeance:

$$
\begin{aligned}
\epsilon_c&=\operatorname{clip}(\Delta P/E_c,0,0.20),\\
r_p&=\max[10^{-10}\ \mathrm{m},\,r_{p,0}(1-\epsilon_c)],\\
\ell_p&=\frac{r_{p,0}^2}{8\mu\max[A(T),10^{-14}\ \mathrm{m\,Pa^{-1}\,s^{-1}}]}.
\end{aligned}
$$

$E_c$ is an effective compaction modulus. The class defaults are 80 MPa for RO, 35 MPa for tight NF and 15 MPa for loose NF. The fitted benchmark uses these values directly through a unit closure multiplier. They describe a class-level pressure response (Figure 2a). A coupon-specific modulus would require independent compaction measurements. The length relation inverts the cylindrical-pore Hagen–Poiseuille scaling $A=r_{p,0}^2/(8\mu\ell_p)$. The use of $r_{p,0}$ keeps it on the same reference basis as $A(T)$ from Stage 1. Otherwise, compaction would simultaneously shrink the pore and reduce the inferred transport length while holding the reference permeance fixed. In the model, $r_p$ controls steric access at the operating pressure, and $\ell_p$ scales diffusion and convection within the porous branches. Stage 4 uses $A(T)$ directly for the hydraulic calculation. The fitted solute-radius changes apply within the transport branches in Stage 6, while the Stage 5 size ratio uses the Stage 1 radius with the fitted model's unit common radius scale and numerical bounds.

**Charge magnitude and sign.** The model first estimates a charge magnitude from the available zeta potential, with a default of $-20$ mV. The Grahame relation estimates a surface charge density, and the cylindrical-pore surface-to-volume ratio $2/r_p$ converts that surface density to an effective volumetric charge:

$$
\begin{aligned}
\sigma_\zeta&=\sqrt{8\varepsilon_0\varepsilon_b R_g T I_\zeta}\,
\sinh\!\left[\operatorname{clip}\left(\frac{F\zeta}{2R_gT},-8,8\right)\right],\\
X_\zeta&=\frac{2\sigma_\zeta}{F r_p},\qquad
X_*=\operatorname{clip}(|m_X X_\zeta|,1,300).
\end{aligned}
$$

Here $\zeta$ is in volts, $\sigma_\zeta$ is in C m$^{-2}$, $X_\zeta$ and $X_*$ are in mol m$^{-3}$, and $m_X$ is the dimensionless closure multiplier. The fixed reference $I_\zeta=10$ mol m$^{-3}$ prevents changes in feed ionic strength from being interpreted as changes in site density through the square-root term. The actual feed ionic strength still affects screening in Stages 2 and 6. Zeta potential is an electrokinetic proxy for charge at the shear plane, so the conversion provides a model anchor rather than an independent measurement of pore-wall charge.

The amphoteric model then determines the charge sign from pH. Define $a(p)=[1+10^{\mathrm{p}K_{\rm COOH}-p}]^{-1}$ as the deprotonated carboxyl fraction and $b(p)=[1+10^{p-\mathrm{p}K_{\rm NH_2}}]^{-1}$ as the protonated amine fraction at pH $p$. The benchmark uses site constants 4.2 and 8.5. Balancing the contributions around the registry isoelectric point $p_I$ gives

$$
\begin{aligned}
g(p)&=a(p_I)b(p)-b(p_I)a(p),\\
X_{\rm site}&=X_*\,\operatorname{clip}\left[
\frac{g(\mathrm{pH})}{\max\left\{|g(7)|,\,0.60[\max(a(p_I),b(p_I))+10^{-6}]\right\}},
-1,1\right].
\end{aligned}
$$

The first term contributes positive charge and the second subtracts negative-site occupancy. By construction $g(p_I)=0$. Above the isoelectric point the negative contribution dominates. The pH-7 normalization sets the nominal scale, and the denominator floor prevents amplification when pH 7 lies near $p_I$. A positive available zeta potential selects the clipped positive Grahame estimate directly instead of the amphoteric curve. This preserves the sign of a positive input, with the consequence that the code does not infer a pH-dependent sign reversal for that branch.

Finally, the model applies the fractional reduction $\theta_d=K_{\rm site}c_d/(1+K_{\rm site}c_d)$ to negative charge only, giving $X_d=X_{\rm site}(1-\mathbf{1}_{X_{\rm site}<0}\theta_d)$, with the selected positive or amphoteric value used for $X_{\rm site}$. The default $K_{\rm site}=0.25$ m$^3$ mol$^{-1}$ sets the strength of this saturating divalent-cation correction. For instance, 2 mM of divalent cations gives $\theta_d=1/3$, so the negative part of the charge response retains two thirds of its magnitude (Figure 2b). This is an effective surface-site correction. The feed can also influence passage through bulk electrostatic screening and influence flux through its osmotic pressure. Those effects enter separately.

**Dielectric contrast.** The pore dielectric closure follows the oriented-water-layer approximation discussed by Bowen and Welfoot (2002). For a shell of thickness $d=0.28$ nm, the radius fraction $t_d=\min(1,d/r_p)$ gives a shell cross-sectional fraction of $2t_d-t_d^2$. The effective permittivity is

$$
\varepsilon_p=
\operatorname{clip}\!\left[
\varepsilon_b-(\varepsilon_b-\varepsilon^*)(2t_d-t_d^2),\,4,\,\varepsilon_b
\right].
$$

Here $\varepsilon^*$ is the selected relative permittivity of the wall layer, and $\varepsilon_b$ is the bulk-water value from Stage 1. The equation approaches the bulk value as the pore widens and gives the clipped wall-layer value when the shell occupies the entire pore. A net charge of zero at the isoelectric point removes the fixed-charge contribution to Donnan exclusion. Steric exclusion and the dielectric penalty can still act because they depend on geometry and the solute's charge descriptor rather than on the sign of $X_d$. This distinction is one reason to compare pH-dependent data with a neutral tracer when interpreting changes in selectivity.

#### Stage 4. Mass transfer and the pressure–flux feedback

The membrane properties describe access and transport in the selective layer. A rejected solute can also accumulate in the water next to that layer. Water flow carries solute toward the interface, and diffusion through the boundary layer carries excess solute back to the bulk. The resulting concentration polarization can raise the local osmotic pressure and reduce the effective pressure available to drive permeation. Measurements of flux decline in salt solutions illustrate this link between mixing, surface concentration and water flux (Sutzkover et al., 2000).

**From cell geometry to a film coefficient.** The Reynolds number $Re=\rho u d_h/\mu$ characterizes the flowing channel, and the Schmidt number $Sc=\mu/(\rho D_\infty)$ compares momentum and solute diffusion. The Sherwood correlations estimate how efficiently the geometry transfers solute relative to diffusion across its characteristic length $l_h$. The solver converts the result to $k_{\rm mt}=\operatorname{clip}(\gamma_k ShD_\infty/l_h,10^{-6},5\times10^{-3})$ in m s$^{-1}$. $\gamma_k$ is the bounded mass-transfer multiplier from Section 2.2. The current implementation uses the row's solute diffusivity in $Sc$ and $k_{\rm mt}$, including for the film coefficient carried into the background osmotic calculation. That is a single-coefficient approximation when the contaminant and the background ions have different diffusivities.

| Geometry | Sherwood correlation | Geometry and fallback |
|---|---|---|
| Flat sheet, including unknown cell type | $(1-w_t)Sh_{\rm lam}+w_t Sh_{\rm turb}$, where $Sh_{\rm lam}=1.85(Re\,Sc\,d_h/L)^{1/3}$, $Sh_{\rm turb}=0.023Re^{0.8}Sc^{0.33}$, and $w_t=[1+\exp(-(Re-2100)/200)]^{-1}$ | $l_h=d_h=1.5$ mm, $L=0.06$ m, $u=0.50$ m s$^{-1}$ if unavailable |
| Spacer channel (Schock and Miquel, 1987) | $0.065Re^{0.875}Sc^{0.25}$ | $l_h=d_h=1.0$ mm, $u=0.30$ m s$^{-1}$ if unavailable |
| Stirred cell | $0.23Re_{\rm rot}^{0.567}Sc^{0.33}$, with $Re_{\rm rot}=\rho\omega_{\rm stir}r_c^2/\mu$ | $l_h=r_c=25$ mm. The benchmark point engine uses 300 rpm |

The sigmoid weight smooths the change between the flat-sheet correlations around $Re=2100$. The geometry numbers and the transition are engineering assumptions. When a cross-flow velocity is supplied, the solver uses it after clipping to 0.001–5 m s$^{-1}$. It also floors diffusivity and relevant correlation arguments for numerical stability. Comparison between a laboratory cell and a spacer-filled module is therefore most informative when the actual geometry and mixing conditions are known.

**From the bulk feed to the osmotic load at the wall.** Osmotic pressure depends on dissolved particle concentration. Ionic strength weights those particles by charge squared. To estimate total ion concentration from the available feed data, the engine assigns $I_d=\min(I,3c_d)$ to a 2:1 electrolyte and the remaining $I-I_d$ to a 1:1 electrolyte. The resulting total ion concentration is $2(I-I_d)+I_d=2I-I_d$. The bulk estimate is

$$
\pi_b=\mathbf 1_{I>5}\,\phi_{\rm osm}R_gT(2I-I_d),\qquad \phi_{\rm osm}=0.93 ,
$$

with $I$ and $c_d$ in mol m$^{-3}$. The low-salinity switch omits the background osmotic term at and below 5 mM. This is distinct from the ionic-strength rules used for speciation and electrostatic screening. The salt mixture and osmotic coefficient are effective approximations, especially for feeds with complex or highly concentrated electrolyte compositions.

In a stagnant-film description, the surface-to-bulk ratio of the excess concentration above permeate concentration is $\exp(J_w/k_{\rm mt})$. In the hydraulic step the engine uses that form to scale $\pi_b$ by an osmotic polarization multiplier, $M_{\rm CP}=\exp[\min(J_w/k_{\rm mt},5)]$. The effective salt reflection coefficient $\sigma_{\rm salt}$ then weights the opposing pressure. This coefficient is assigned by membrane class as 0.92, 0.55 or 0.25 for RO, tight NF and loose NF. It is a background-salt parameter rather than the predicted rejection of the target solute.

**Estimate flux or use the measured value.** Flux sets the magnitude of concentration polarization, and polarization sets the osmotic contribution that lowers flux. The pressure-driven path resolves that feedback by a damped iteration:

$$
\begin{aligned}
M_{\rm CP}^{(n)} &= \exp[\min(J_w^{(n)}/k_{\rm mt},5)],\\
\Delta P_{\rm net}^{(n)}&=\max[\Delta P-\sigma_{\rm salt}\pi_bM_{\rm CP}^{(n)},0],\\
J_{\rm trial}^{(n)}&=\max[10^{-11}\ \mathrm{m\,s^{-1}},\,A(T)\Delta P_{\rm net}^{(n)}],\\
J_w^{(n+1)}&=(1-\omega_n)J_w^{(n)}+\omega_nJ_{\rm trial}^{(n)} .
\end{aligned}
$$

The initial estimate uses bulk osmotic pressure alone. The solver allows up to 16 updates, with $\omega_n=0.50$ for the first eight and 0.35 thereafter. The stopping check uses the maximum relative trial-to-current difference across the batch, with a tolerance of $10^{-4}$. At the iteration limit the solver returns its last update. The exponent cap and flux floor keep calculations finite. The floor represents effectively stalled flow when osmotic opposition cancels the hydraulic driving force. A supplied measured flux overrides the estimate subject to that numerical floor, while the polarization multiplier is still evaluated at the resulting flux.

Figure 2c compares the coupled solution with a calculation that subtracts bulk osmotic pressure alone. At 14 bar, the bulk-only calculation gives 60.5 L m$^{-2}$ h$^{-1}$. Including wall polarization gives 48.5 L m$^{-2}$ h$^{-1}$ at 0.15 m s$^{-1}$ cross-flow and 52.7 L m$^{-2}$ h$^{-1}$ at 0.50 m s$^{-1}$. Figure 2d shows why the faster cross-flow can sustain more flux at the same pressure. It improves mass transfer enough to reduce the wall-to-bulk osmotic pressure ratio from 2.27 to 1.81. These paired curves illustrate why matching pressure alone is insufficient when comparing rejection experiments with different feed salinities or mixing rates.

![Computed membrane compaction, charge, water flux and osmotic polarization](figures/fig_membrane_hydraulics.png)

**Figure 2.** Model calculations for Stages 3–4. (a) Relative compaction with the class-level moduli. (b) Effective charge at fixed radius 0.42 nm, zeta potential −20 mV and isoelectric point 4 at 25 °C, with and without 2 mM of divalent cations. (c, d) Water flux and wall-to-bulk osmotic pressure ratio for a representative tight-NF flat-sheet cell at 25 °C and 75 mM of 1:1 electrolyte, with $A_{25}=5$ L m$^{-2}$ h$^{-1}$ bar$^{-1}$, $D_\infty=6.5\times10^{-10}$ m$^2$ s$^{-1}$ and $\gamma_k=1$. The panels isolate different model terms and do not represent one measured membrane or a validated operating envelope.

Stages 3–4 leave two sets of quantities for the remaining calculation. The compacted pore radius, charge and dielectric properties characterize passage through the selective layer. The water flux and film coefficient set the strength of convection and the correction from intrinsic to observed rejection. Stage 5 uses the radius and the feed-state descriptors to determine which transport pathways receive weight, and Stages 6–7 use the flux and film coefficient to evaluate their consequences.

#### Stage 5. Eligibility and passage weights

The calculated state determines which mechanisms can contribute appreciably. Size, charge and screening enter as continuous scores so small changes around a transition can alter the relative contributions. Eligibility gives each pathway a defined domain, and the weights combine passage because passage is the fraction that contributes to permeate solute concentration.

The router uses $q=|\bar z|$, $\lambda=r_{e,\rm steric}/r_p$, $\xi=\lambda_D/r_p$, zwitterion fraction $f_{\rm zw}$, the RO indicator $m$, and the PFAS indicator $p$. Define $n=S[(0.10-q)/0.04]$, $c=S[(q-0.10)/0.04]$, $d_s=S[(\xi-0.10)/0.05]$, $s=S[(0.80-\lambda)/0.12]$, $z=S[(f_{\rm zw}-0.50)/0.08]$ and $h=S[(\lambda-1.20)/0.15]$. The numerical thresholds in these score functions set transition centers. The separate eligibility rules determine which score is passed to the softmax.

| Route | Score | Eligibility |
|---|---|---|
| R1, dense RO | $2.6mns(1-p)$ | RO, non-PFAS, $q<0.30$ |
| R2, neutral pore | $2.4[(1-m)n+0.7mn(1-s)](1-z)(1-h)(1-p)$ | Non-PFAS and either $q<0.30$ or $f_{\rm zw}<0.50$ |
| R3, charged pore | $2.8c(0.4+0.6d_s)(1-p)$ | Non-PFAS, $q\ge0.02$ |
| R5, zwitterion | $3.2z(1-p)$ | Non-PFAS, $f_{\rm zw}\ge0.05$ |
| R6, PFAS | $4p$ | PFAS |
| R7, sieve | $2.8hn(1-p)$ | Non-PFAS, $q<0.30$, $\lambda>0.90$ |

Ineligible logits are set to $-20$. The benchmark router uses $w_k=\operatorname{softmax}(\mathrm{logit}_k/0.5)$ with fixed sharpness. For accepted rows these weights mix the intrinsic passage channels. The router abstains on invalid identity, Tier 3, or out-of-domain physical inputs, including non-finite or implausible size ratios. R4 is applied later as a sorption correction.

#### Stage 6. Route-specific intrinsic transport

Each route answers the same question about how much solute passes the membrane surface and selective layer. Dense RO uses partition and diffusion through a polymer phase. The porous branches separate access to a pore, transport within it, and any additional pathway. This makes it possible to interpret why similar observed rejections can arise from distinct membrane–solute interactions.

**Dense RO, R1.** In the solution–diffusion branch (Wijmans and Baker, 1995), the solute permeability is the product of the membrane–water partition coefficient and the intramembrane diffusivity divided by the active-layer thickness. For fitted shifts $d_K$ and $d_D$, the code uses

$$
\begin{aligned}
K_m&=10^{\operatorname{clip}(L_{\rm SER}+d_K,-4,4.5)},\\
D_m&=D_\infty\operatorname{clip}[10^{-3}\exp(-0.045V_b^{2/3}+d_D),10^{-7},0.25],\\
B&=\frac{D_mK_m}{\max(\delta_m,10^{-8})},\qquad P_1=\frac{B}{J_w+B}.
\end{aligned}
$$

$L_{\rm SER}$ is the descriptor-based logarithmic partition prior mapped in Section 2.2. The volume $V_b$ is clipped to 18–1,200 cm$^3$ mol$^{-1}$ for the diffusivity expression. The numerical floors on $B$ and $J_w$ in the passage calculation are $10^{-14}$ and $10^{-12}$ m s$^{-1}$.

**Shared porous transport calculation.** For a pore node $i$, the steric partition is $\Phi_{s,i}=\max(0,1-\lambda_i)^2$, with $\lambda_i=r_{e,k}/\max(r_i,10^{-10})$ and pathway-specific steric solute radius $r_{e,k}$. The diffusive and convective hindrance correlations use $v=\operatorname{clip}(\lambda_i,0,0.949)$ (Dechadilok and Deen, 2006):

$$
\begin{aligned}
H(v)&=1+\tfrac98v\ln v-1.56034v+0.528155v^2+1.91521v^3-2.81903v^4\\
&\quad+0.270788v^5+1.10115v^6-0.435933v^7,\\
K_{d,i}&=\operatorname{clip}\!\left(\frac{\max(H(v),10^{-6})}{(1-v)^2},10^{-4},1\right),\\
K_{c,i}&=\operatorname{clip}\!\left(
\frac{1+3.867v-1.907v^2-0.834v^3}{1+1.867v-0.741v^2},0.5,2\right).
\end{aligned}
$$

The logarithmic term is zero at $v=0$. For the pore-size distribution, let $(x_i,h_i)$ be the 11 Gauss–Hermite nodes and weights for the $\exp(-x^2)$ convention, $g_i=h_i/\sqrt{\pi}$, and $u_i=\exp[\sqrt{2}x_i\ln(\operatorname{clip}(\sigma^*,1.02,2.5))]$. With median compacted radius $r_p$, the node radii, local flux and integrated passage are

$$
r_i=r_pu_i,\qquad
J_i=J_wu_i^2\frac{\sum_j g_ju_j^2}{\sum_jg_ju_j^4},
\qquad
P_{\rm pores}=\frac{\sum_i g_i u_i^4 P_i}{\sum_i g_i u_i^4}.
$$

The velocity scaling preserves the area-averaged flux. Passage is weighted by the volumetric flow, so wide pores can contribute appreciably even when they represent a small fraction of the pore distribution. A single mean radius can therefore overstate exclusion near the size cutoff. The quadrature retains that pathway while preserving the specified mean flux.

**Neutral pore and matrix transport, R2.** Define $\Phi_i=\Phi_{s,i}\Phi_{\rm aff,NF}$, $P_{s,i}=\Phi_iK_{d,i}D_\infty/\max(\ell_p,10^{-12})$, and $\sigma_i=\operatorname{clip}(1-\Phi_iK_{c,i},0,1)$. The Spiegler–Kedem node passage uses (Spiegler and Kedem, 1966)

$$
E_i=\exp\left[\operatorname{clip}\!\left(-\frac{(1-\sigma_i)J_i}{\max(P_{s,i},10^{-15})},-50,0\right)\right],
\qquad
P_i=\operatorname{clip}\!\left(\frac{1-\sigma_i}{\max(1-\sigma_i E_i,10^{-12})},0,1\right).
$$

For the fitted model, the matrix pathway contributes $P_{\rm mat}=B_{\rm NF}/(J_w+B_{\rm NF})$ with $B_{\rm NF}=\operatorname{clip}(2.5\times10^{-6}\exp d_{\rm NF},10^{-10},10^{-2})$ m s$^{-1}$ and $f_{\rm mat}=0.96S(-2+0.90d_{\rm NF})$. The pore term balances diffusive and convective transport. The matrix term allows passage into the polymer phase even when the pore pathway is weak. The branch passage is $P_2=1-(1-P_{\rm pores})(1-f_{\rm mat}P_{\rm mat})$. The single-closure reference calculation uses the pore term alone.

**Charged solutes, zwitterions and PFAS, R3/R5/R6.** For a selected charge scale and dielectric closure, let $L_D=-\bar z\,\operatorname{asinh}[X_d/(2\max(I,0.05))]$. The co-ion expression is used for $L_D\le0$ and the saturating counter-ion expression for $L_D>0$:

$$
\Phi_D=\begin{cases}
\exp[\max(L_D,-12)] & L_D\le0,\\
1+\beta\tanh[\min(L_D,12)/\beta] & L_D>0 .
\end{cases}
$$

Donnan partitioning accounts for the sign of the solute–membrane interaction. The Born penalty depends on charge magnitude and dielectric contrast, and the image-force penalty weakens as ionic strength screens the interface. The counter-ion term approximates the two-interface effect. The benchmark does not solve a coupled zero-current electrolyte system. With Bjerrum length $l_B=e^2/(4\pi\varepsilon_0\varepsilon_b k_BT)$ and $q_D=\operatorname{clip}[r_p/\max(\lambda_D,10^{-10}),10^{-4},20]$, the Born and image-force factors are

$$
\begin{aligned}
\Phi_B&=\exp\!\left[-\operatorname{clip}\!\left(
\frac{z_{\rm rms}^2e^2}{8\pi\varepsilon_0 k_BT\max(r_s,10^{-10})}
\max\left(\frac1{\varepsilon_p}-\frac1{\varepsilon_b},0\right),0,30\right)\right],\\
\Phi_{\rm im}&=\exp\!\left[-\operatorname{clip}\!\left(
S[(10-I)/2]\,\alpha_{\rm im}\frac{z_{\rm rms}^2l_B}{2r_p}
[-\ln(\max(1-\exp(-q_D),10^{-7}))],0,20\right)\right].
\end{aligned}
$$

R3 blends the products $\Phi_D\Phi_B\Phi_{\rm aff}$ evaluated at separate co-ion and counter-ion settings, using $s_{\rm co}=S(\bar z X_d/2)$ for the co-ion weight. It multiplies the blended product by $\Phi_{\rm im}$. R5 uses $\Phi_B\Phi_{\rm im}\Phi_{\rm aff}$ with the zwitterion charge statistic. R6 evaluates all four factors with PFAS-specific charge, dielectric and affinity settings, and uses $\beta=0.5$. The fitted channels evaluate the Born factor at the effective pore radius. The single-closure reference applies the Born factor at each quadrature radius for charged and zwitterionic pores. The total node partition $\Phi_i$ multiplies the relevant nonsteric factor by $\Phi_{s,i}$. The reduced extended Nernst–Planck passage is

$$
Pe_i=\frac{K_{c,i}J_i\ell_p}{\max(K_{d,i}D_\infty,10^{-22})},\qquad
P_i=\operatorname{clip}\left[
\frac{K_{c,i}\Phi_i}{\max(1-(1-K_{c,i}\Phi_i)\exp[-\min(Pe_i,50)],10^{-12})},0,1\right].
$$

**Sieve and composite intrinsic passage.** R7 assigns $P_7=p_{\rm def}$. The solver mixes the six weighted routes, applies its common defect term and computes intrinsic rejection:

$$
P_{\rm int}=\operatorname{clip}\left[p_{\rm def}+(1-p_{\rm def})\sum_k w_kP_k,0,1\right],
\qquad R_{\rm int}=1-P_{\rm int}.
$$

For the fitted model, $p_{\rm def}$ is a multiplicative correction to the class default of 0.004 for RO or 0.015 for NF, clipped to 0.0005–0.045. The common defect correction also applies to the R7 contribution.

#### Stage 7. Film correction

An experiment usually reports rejection against the bulk feed. The pore or polymer sees the concentration at the membrane surface. The film correction connects these definitions, so a change in flux or mixing need not be interpreted as a change in the selective layer.

The membrane-wall concentration exceeds the bulk concentration when rejected solute accumulates in the boundary layer. The implemented film correction takes $E_{\rm film}=\exp[-\min(J_w/k_{\rm mt},20)]$ and returns

$$
R_{\rm ss}=\operatorname{clip}\!\left[
\frac{R_{\rm int} E_{\rm film}}{\max[1-R_{\rm int}(1-E_{\rm film}),10^{-12}]},0,1
\right].
$$

#### Stage 8. Transient sorption and reported rejection

Short tests with hydrophobic solutes can be influenced by uptake into the membrane. The Langmuir term estimates the available uptake at the supplied concentration, and the flux term sets how rapidly feed solute can fill that capacity. The ratio of measurement time to estimated breakthrough time then determines how much transient uptake can inflate apparent rejection. The correction decays with time, recovering the steady film-corrected prediction.

For the fitted closure, $K_L=10^{\operatorname{clip}(0.65\log D_{\rm pH}-1.5,-3.5,4.5)}$ m$^3$ mol$^{-1}$ and $q_{\max}=0.02$ mol kg$^{-1}$. With $c=\max(c_f,10^{-9})$ and areal membrane mass $m_A=0.05$ kg m$^{-2}$, the model uses

$$
q_{\rm eq}=\frac{q_{\max}K_Lc}{1+K_Lc},\qquad
t_b=\operatorname{clip}\!\left[\frac{q_{\rm eq}m_A}{\max(J_wc,10^{-15})},1,10^8\right]\ {\rm s}.
$$

With reported time $t$, $\tau=\max(t,1)/t_b$. The smooth activation is $g_s=\mathbf 1_{\text{time reported}}S[(\log D_{\rm pH}-2)/0.4]S[(0.30-|\bar z|)/0.08]$. The final result is

$$
R_{\rm final}=\operatorname{clip}\!\left[1-(1-R_{\rm ss})\{1-g_s\exp[-\min(\tau,50)]\},0,1\right],
\qquad \widehat R_{\%}=100 R_{\rm final}.
$$

When time is unreported the activation is zero. The reported benchmarks cap point outputs to 0–100%. Interval calibration is subsequently applied to errors from a separately fitted ensemble, as described in Section 3.4.

### 2.2 Bounded constitutive closures

The tree models predict adjustments to specific transport parameters. Their outputs enter the solver before passage is calculated. The 19 coordinates are partitioned into membrane geometry and defects, solute size, electrostatics, and transport properties. For coordinate $\delta_j$ with limit $L_j$, the quantity entering the physical closure is

$$
d_j=L_j\tanh(\delta_j/L_j),\qquad \delta_j\in[-L_j,L_j].
$$

Table S3 maps each coordinate to its physical use and gives the training allowances. The pore radius is $r_{p,0}=\operatorname{clip}(r_{\rm registry}\exp d_r,0.12,2.5)$ when radii are expressed in nm. The spread is $\sigma^*=\operatorname{clip}[1.05+(\sigma^*_{\rm registry}-1.05)\exp d_\sigma,1.05,1.85]$. The fitted model leaves the Stage 5 steric solute scale at unity. Within porous branches it instead multiplies the Stage 1 entry radius by $\exp d_{\rm size}$ specific to NF and zwitterions, ions, or PFAS. Charge scaling in R3 and R6 uses independent factors $\exp d_X$. The counter-ion factor is $\beta_{\rm ci}=\operatorname{clip}(0.60\exp d_\beta,0.05,1.40)$, and the ion and PFAS dielectric settings each use $\varepsilon^*=\operatorname{clip}(31\exp d_\varepsilon,6,78)$. The mass-transfer multiplier is $\gamma_k=\exp d_k$.

Let $h_\theta=[\operatorname{clip}(\theta,15,100)-55]/30$ for contact angle $\theta$ in degrees. With Abraham solute descriptors $E,S,A,B,V$, the partition prior is

$$
L_{\rm SER}=\operatorname{clip}(-0.40+0.35E-0.65S-0.20A-1.35B+1.60V+0.20h_\theta,-3.5,3.5).
$$

Without the descriptor set, the code substitutes $0.55\log D_{\rm pH}-0.60+0.15h_\theta$ inside the clip. The porous-pathway affinity is $\Phi_{\rm aff}=\operatorname{clip}[\exp(\operatorname{clip}(0.25L_{\rm SER},-0.8,0.8)+d_{\rm aff}),0.05,\Phi_{\max}]$, where $\Phi_{\max}=14$ for ions and 12 for NF and PFAS.

At each iteration, automatic differentiation supplies the derivative of predicted rejection in percentage points with respect to each coordinate $\delta_{ij}$ for observation $i$. The learner fits damped Gauss–Newton targets in normalized coordinates. With coordinate limit $L_j$, sensitivity $s_{ij}=L_j\,\partial\widehat R_i/\partial\delta_{ij}$, residual $e_i=\operatorname{clip}(R_i-\widehat R_i,-95,95)$ and row-specific allowance $a_{ij}$ set to zero for inapplicable mechanisms, the fitted target is

$$
\Delta\delta_{ij}^{*}
=L_j\operatorname{clip}\left(
\frac{a_{ij}^{2}s_{ij}e_i}{22+\sum_k a_{ik}^{2}s_{ik}^{2}},
-0.55,0.55\right).
$$

Several parameters can change rejection in the same direction. The sensitivity target apportions the observed error among active parameters according to their local response, with damping to limit large steps when the response is weak. The resulting coefficients remain effective model parameters. Rejection data alone cannot establish their uniqueness.

Each candidate training partition is divided into a fit subset and an inner grouped validation subset where feasible. The held-out grouping variable for the outer experiment also defines the inner groups. Starting from zero coordinates, the algorithm calculates the initial sensitivity targets. For the pore radius, defect, NF affinity and NF matrix passage coordinates, membrane offsets are estimated from the median target over applicable fit rows. A membrane requires at least four eligible observations. For support $n_m$, the median is multiplied by $n_m/(n_m+16)$ and clipped to $[-0.45L_j,0.45L_j]$. These offsets initialize the next fit. A membrane absent from the fit subset receives zero offsets.

The feature-support gate uses fit-set 1st and 99th percentiles $l_f,h_f$ of selected physical descriptors. For row $i$ and descriptor $f$, define $D_{if}=[\max(l_f-x_{if},0)+\max(x_{if}-h_f,0)]/\max(h_f-l_f,10^{-3})$. With missing fraction $m_i$, the gate is

$$
G_i=\operatorname{clip}\left[(1-0.18m_i)\exp\left(-0.55\frac{\sum_fD_{if}}{N_f}\right),0.20,1\right].
$$

In each of up to four rounds the groupwise regressors fit the next constitutive update targets. Geometry trees use membrane descriptors, while the other groups also use selected solute or derived transport descriptors. Raw pH and ionic strength are excluded from the tree features. Derived speciation and distribution coefficients retain their effects. The gate depends on row-level features and therefore can alter the effective size of a geometry correction. The dedicated PFAS channel can learn radius, charge, dielectric and affinity shifts separately, with a band-weighting exponent capped at 0.10 when dedicated weighting is active.

For each round, candidate update sizes include $0.15,0.35,0.65,1.00,1.30$. The procedure evaluates candidates by running the full solver and scoring validation rejection using overall MAE and the mean of sufficiently populated rejection-band MAEs. It can select a separate PFAS step using the PFAS validation subset. Aggregate tree strengths are also selected on inner validation, with available main candidates $0.60,0.80,1.00,1.15$ and PFAS candidates $0.50,0.75,1.00,1.20$. For raw tree contribution $v_{ij}$ after summing the selected round updates and applying their strengths, the score-time coordinate is $\delta_{ij}=\operatorname{clip}(\delta_{m(i),j}^{(0)}+G_iv_{ij},-L_j,L_j)$. If there is no inner validation subset, the code uses default step sizes.

Extra Trees (Geurts et al., 2006) uses 200 trees, a minimum leaf size of four, and 75% of features per split. The XGBoost (Chen and Guestrin, 2016) member uses 160 trees, maximum depth five, learning rate 0.06, 80% row and column sampling, minimum child weight five, and regularization coefficients $(\alpha,\lambda)=(0.5,3)$. Both learners are fitted separately. Their bounded coordinate vectors are averaged before the solver is rerun. This defines the reported ensemble forecast.

### 2.3 Missing-input sensitivity

A separate executor uses literature closures to inspect the effect of unmeasured inputs. It evaluates the transport model at the corners and midpoint of specified input ranges and at one-at-a-time endpoints, then reports the rejection span over those evaluations. The span describes sensitivity at the evaluated points. Benchmark accuracy and residual-based prediction intervals in this study use the point predictor.

## 3. Data and evaluation methods

### 3.1 Data sources and harmonization

The primary benchmark comprised 1,501 trace organic contaminant (TrOC) observations from the project compilation (`data/Nature paper.xlsx`), with 172 molecular connectivity groups, 39 canonical membrane labels, and 58 publication labels. The external sources included a TrOC compilation for polyamide membranes (Wang et al., 2024), the combined cation and anion sheets and the single-salt sheet from Jeong et al. (2023), uncensored per- and polyfluoroalkyl substance (PFAS) records from Tomsovic et al. (2026), and a study of contaminants of emerging concern (CECs) archived as Zenodo record 17732831 (Šurlan et al., 2025b). Table 1 lists the source counts.

**Table 1.** Source sizes and numbers of observations by archived rejection before constructing the training and test pools. Counts overlap across compilations.

| Data source | Observations | <20% | 20–<40% | 40–<60% | 60–<80% | 80–100% |
|---|---:|---:|---:|---:|---:|---:|
| Primary project TrOC compilation | 1,501 | 107 | 99 | 115 | 202 | 978 |
| Wang et al. TrOCs | 2,160 | 148 | 139 | 133 | 289 | 1,451 |
| Jeong et al. cation and anion sheets | 941 | 108 | 110 | 104 | 129 | 490 |
| Jeong et al. single-salt sheet | 644 | 17 | 56 | 71 | 115 | 385 |
| Tomsovic et al. PFAS, uncensored | 2,210 | 8 | 27 | 88 | 257 | 1,830 |
| Zenodo CEC study | 120 | 6 | 1 | 14 | 18 | 81 |
| Aqueous expansion, retained records | 2,315 | 477 | 150 | 85 | 109 | 1,494 |

Solute, membrane, and operating fields were mapped to a shared schema and converted to SI units. Source-specific loaders checked molecular identity, harmonized rejection units and molecular radius conventions, and represented known commercial membrane aliases by a canonical label. Operating conditions absent from the sources were tracked when available through provenance fields. For example, the primary compilation lacked measured temperature, ionic strength and cross-flow velocity. The model can use defaults for unreported operating conditions in its point-prediction mode. Thus the predictions can depend on literature priors or fallback settings as well as measurements.

The CEC source reported apparent rejection as the retentate fraction of the combined permeate and retentate solute at equal collected volumes, $100C_r/(C_r+C_p)$ (Šurlan et al., 2025a). The archived spreadsheet codes six entries for malathion and carbofuran at pH 10 as 0% rejection, with zeros in both concentration fields. The source article records nondetection in both streams, so the rejection ratio cannot be determined. The archived feed concentration column contains 0.3 under an ng/L heading. The paper gives a nominal 300 ng/L per solute. The benchmark retained the six coded targets and used 0.3 mg/L as feed input, which is 1,000 times the concentration in the paper. We treat those CEC scores as exploratory.

The base transfer pool included 2,231 TrOC rows (the 2,160 Wang et al. records and 71 primary records with publication labels absent from that source), 1,466 PFAS rows, 588 ion rows, and 383 single-salt rows with publication labels absent from the cation and anion sheets. Where available, solute descriptors from the primary compilation were carried into the Wang et al. records. The aqueous expansion added 2,315 observations, comprising 1,078 Open Membrane Database NaCl records (Ritt et al., 2022), 928 records from a loose-NF compilation (Zhang et al., 2025), 187 aqueous records from the archived OMD4SRNF snapshot (Van Buggenhout et al., 2025), and 122 thin-film nanocomposite NF MgCl₂ records (Hu et al., 2026). The expansion loaders use nominal settings for some missing operating inputs, including pH, feed concentration, ionic strength and pressure where applicable. These defaults introduce uncertainty into comparisons based on the expanded pool. Matches to normalized test publication labels were removed from the add-on. Expansion increased the candidate pool from 4,668 to 6,983 observations and increased coverage below 20% rejection from 244 to 721 observations. Pool sizes are before model eligibility and validation filters.

### 3.2 Evaluation splits

We compared models using the following test designs. Each design held out one specified grouping variable and could retain overlap along other dimensions.

1. **Membrane-group cross-validation.** Leave-one-membrane-out cross-validation held out all rows for each of the 19 canonical membrane labels represented by at least 20 records. These folds scored 1,348 observations. The other 20 labels contributed to the training folds. Membrane properties in the literature registry remained available for held-out membranes.
2. **Publication-group and molecule-group cross-validation.** Separate fivefold GroupKFold evaluations grouped the 1,501 primary observations by publication label or by the 14-character connectivity block of the InChIKey. The molecule-group evaluation retained a membrane label present in training for 1,498 of 1,501 test observations. Publications were grouped by normalized citation text and may share laboratories, apparatus, or related experiments.
3. **Cross-corpus transfer.** We set aside approximately 30% of normalized publication labels from the PFAS and ion sources for testing, with a fixed random split (seed 42). The ion test set contained 353 observations from seven groups. The PFAS test set contained 744 uncensored observations from 18 groups, of which 645 received point scores on the common evaluation subset. All 120 observations from the CEC study were set aside as one external study. All three membrane labels and seven of its 12 molecular connectivity groups recur in the base training pool. The same test sets were used for the base and expanded training pools. Normalized labels showed no exact fit-pool/test intersections. This check depends on the identifiers supplied by the sources and does not reconcile each reference to a DOI.
4. **Training-data availability.** In each publication fold we sampled 25% or 50% of training publication groups without replacement and used the full training partition for the 100% condition. These settings retained 12, 23–24, and 46–47 publication groups per fold, respectively. Each reduced-size condition used one seeded draw per fold. Draws at different fractions were independent. All conditions used the same outer test folds.

The grouped cross-validation and transfer tests were repeated during model development. They support retrospective model comparisons. Reusing test protocols during development can introduce model-selection optimism (Cawley and Talbot, 2010). The CEC study was withheld from fitting and measures transfer to one study.

### 3.3 Comparators and performance measures

The comparators were the transport model evaluated at its literature settings, direct XGBoost and random forest regressors, a band-weighted XGBoost variant, a direct multilayer perceptron (MLP) in the transfer experiments, and an additive-residual MLP using the literature transport prediction as an additional input. These models used the same candidate outer partitions. Data-driven models derived predictors from shared solute, membrane, and operating descriptors, using training medians, one-hot physical categories, and availability indicators. HeatDraft used its own physics-derived closure features and a grouped inner validation split. The direct and residual MLPs used a row-wise validation split for early stopping within the outer training partition. In cross-corpus point comparisons, all models were scored on the common subset where the uncalibrated transport engine supplied a prediction and the target and evaluated predictions were finite.

Given observed rejection fraction $r_i$, the training-band index is $b_i=\operatorname{clip}(\lfloor5r_i\rfloor,0,4)$. Within the applicable fit subset let $n_b$ be the number in band $b$. For positive exponent $\gamma$, a row receives weight $\operatorname{clip}(n_{b_i}^{-\gamma}/\overline{n_{b}^{-\gamma}},0.25,5.5)$, where the average is taken across fit rows. For $\gamma=0$ all weights are one. Band-weighted XGBoost used a frequency exponent of 0.50. For the main HeatDraft branch, settings with $\gamma=0$, 0.45, and 0.70 used validation-objective weights of 0.35, 0.45, and 0.50 on band-averaged MAE, respectively, with the remaining weight on overall MAE. Validation bands contributed to the objective when at least three observations were available. The two lower exponents were evaluated in internal cross-validation. These settings jointly vary the training weights and the inner model-selection objective.

We report mean absolute error (MAE) in percentage points (pp), $R^2$, and MAE by intervals of width 20 pp defined from the observed rejection (Tables 2 and S1). The lowest interval includes all targets below 20%. Band-averaged MAE is the unweighted mean over occupied intervals, and sample counts are reported for interpreting sparse bands. Each reported overall MAE interval was obtained from 200 percentile bootstrap resamples of molecular-connectivity clusters or ion-identifier clusters. These intervals condition on the stored evaluation predictions and quantify variability at the resampled solute level. The benchmarks provide descriptive point-estimate comparisons across models.

### 3.4 Prediction intervals

For the interval experiment, a separate HeatDraft ensemble with $\gamma=0.45$ was fitted after withholding approximately 18% of publication groups independently within each training source. The nominal fit/calibration pools contained 3,955/713 rows before abstentions in the base experiment and 5,876/1,107 in the expanded experiment. Group splitting by source left three normalized publication labels represented in both pooled fit and calibration data in each experiment. Calibration radii used the ordered absolute residuals $e_i=|r_i-\hat r_i|$ in percentage points. For $n$ eligible residuals, $q_n$ is the residual at rank $\lceil0.8(n+1)\rceil$ or the default 200-point radius if the rank exceeds $n$. The calculation is applied to the pooled observations and to each assigned transport zone. Zones with fewer than 15 eligible residuals use the larger of the zone and pooled radii. The test interval is $[\hat r-q,\hat r+q]$ for the assigned zone radius $q$. We report the observed coverage and mean half-width of symmetric intervals on the eligible holdout observations. Publication overlap between pooled fit and calibration data, within-study dependence, and distribution shifts limit interpretation of the nominal 80% level.

## 4. Results and discussion

### 4.1 What the earlier models exposed

The reference transport model established a useful baseline with no learned closures. In M2, global calibration increased membrane-held-out MAE from 13.96 to 14.98 pp and study-held-out MAE from 14.69 to 15.05 pp. The shared neural closures in M3 brought the membrane-held-out error to 13.81 pp, while study-held-out error was 14.96 pp. Improvements on one split therefore gave limited evidence about transfer on another. The M4 PFAS test made that limitation more apparent. On the 1,801 scored rows, the organic-trained closure had 11.05 pp MAE compared with 10.12 pp for the transport reference. Below 20% rejection, its 58.77 pp MAE compared with 16.53 pp for the reference on five cases. This sparse comparison exposed a failure mode without establishing its frequency in PFAS experiments.

M5 broadened the evaluation to mixed and single salts and other public sources. The M6–M7 work introduced more targeted closures, evaluated pH and salinity sweeps, and tested post-physics calibration. In M7 the neural physics ensemble reached 13.11 pp on the molecule split, while its study-held-out error was 14.50 pp. Adding the ZPS calibrator increased these errors to 13.63 and 14.76 pp. The benefit of calibrating output therefore varied by protocol. M8 added rejection-band comparisons under common outer partitions. Its neural configuration at $\gamma=0.50$ produced an effective NF270 radius of 0.216 nm from a 0.420 nm registry anchor. On the same mixed-ion holdout, this configuration gave 28.31 pp overall MAE compared with 19.12 pp for the unweighted neural configuration. The combination of sensitivity to weighting and large parameter drift motivated a tighter geometry update and separate ion and PFAS closure channels.

M9 implements those changes through the sensitivity-target tree procedure in Section 2.2. The corresponding NF270 audit gave a model radius of 0.420 nm, close to its registry anchor. This is evidence of stronger anchoring in the final implementation. It does not independently establish the true pore radius. The development runs changed several choices together. They explain the origin of the final design and do not serve as one-factor ablations. The remaining sections compare models on common held-out rows and show where these changes helped in prediction.

### 4.2 Transfer across membranes, studies and compounds

The 80–100% rejection band contained 52.1–82.8% of observations across the six datasets (Figure 3a). In the primary trace organic contaminant dataset, 978 of 1,501 observations were in this band and 107 were below 20%. On held-out membranes, the reference transport calculation achieved 8.6 pp MAE in the highest band and 33.9 pp in the lowest band. This difference explains why the aggregate score can obscure large errors at low rejection.

![Rejection-band composition and errors for held-out membranes](figures/fig1_corpus_asymmetry_and_lomo_bands.png)

**Figure 3.** (a) Distribution of archived rejection values across the six harmonized datasets before benchmark partitioning. (b) Mean absolute error by observed rejection band for selected models on the same 1,348 held-out membrane observations. Band counts are shown beneath the axis.

**Table 2.** Grouped cross-validation on the primary trace organic contaminant dataset. Values are overall MAE and equal-band MAE in percentage points. The five bands are occupied in each protocol.

| Model | Held-out membranes (1,348), overall / equal-band | Held-out studies (1,501), overall / equal-band | Held-out molecules (1,501), overall / equal-band |
|---|---:|---:|---:|
| Reference transport | 13.96 / 23.11 | 14.69 / 23.62 | 14.69 / 23.62 |
| HeatDraft, $\gamma=0.45$ | 13.28 / 18.62 | 13.63 / 20.34 | 12.92 / 18.64 |
| HeatDraft, $\gamma=0$ | 13.29 / 19.29 | 13.39 / 20.45 | 12.63 / 19.29 |
| XGBoost | 15.07 / 19.55 | 15.41 / 22.48 | 11.34 / 17.47 |
| Band-weighted XGBoost | 14.30 / 18.75 | 16.01 / 21.83 | 11.90 / 16.57 |
| Random forest | 14.66 / 20.05 | 15.12 / 21.86 | 12.17 / 18.80 |
| Additive residual model | 13.67 / 20.06 | 14.75 / 21.85 | 12.39 / 20.33 |

With $\gamma=0.45$, HeatDraft had the lowest overall MAE on held-out membranes and the lowest equal-band MAE on held-out membranes and studies. For observations below 20% rejection, its MAE was 25.8 pp on held-out membranes, against 33.9 pp for reference transport, 30.1 pp for band-weighted XGBoost and 32.0 pp for the additive residual model. On held-out studies, the corresponding errors were 30.3, 34.6, 38.0 and 38.0 pp. Gains depended on the band. In the 60–80% band, random forest achieved 10.5 pp on held-out membranes and 12.8 pp on held-out studies, compared with 16.9 and 18.3 pp for HeatDraft.

The membrane-held-out comparison with band-weighted XGBoost illustrates the size of the benefit. Below 20% rejection, the gap was 4.3 pp. Across all five bands with equal weights, it was 0.13 pp. The restricted parameter fit helped most where very low rejection was otherwise substantially overpredicted, and its advantage was smaller when performance across the complete rejection range was summarized.

On the molecule-disjoint split, XGBoost achieved the lowest overall MAE (11.34 pp), and band-weighted XGBoost achieved the lowest equal-band MAE (16.57 pp). Below 20% rejection, HeatDraft had lower MAE than band-weighted XGBoost (26.3 versus 27.2 pp). Membrane models recurred across training and test for 1,498 of 1,501 scored rows in this protocol. These rankings describe the saved folds. The bootstrap intervals summarize uncertainty around individual MAEs conditional on the out-of-fold predictions, and the experiments provide no paired estimate of the uncertainty in the ranking differences (Figure 4).

![Overall MAE and compound-cluster bootstrap intervals by split protocol](figures/fig2_internal_cv_comparison.png)

**Figure 4.** Overall MAE and 95% compound-cluster bootstrap intervals for the grouped cross-validation predictions. The intervals resample the saved prediction errors and the comparisons share test rows within each protocol.

### 4.3 Training-set size and composition

At 25% of the available training studies in each fold (12 labels), HeatDraft gave 14.48 pp MAE on the held-out study folds, compared with 14.69 pp for reference transport and 18.24–19.36 pp for the three fitted baselines evaluated at that fraction (Figure 5a). At full training size, the gap between HeatDraft and the best fitted comparator narrowed from 3.76 to 1.12 pp. The small difference between HeatDraft and reference transport at the lowest fraction shows how much accuracy the reference model supplied before fitting. Each fraction used a single subset per fold, so the curve is sensitive to which studies were sampled.

**Table 3.** Overall MAE (pp) on the same holdout rows with base and expanded training, respectively. The two training pools contained 4,668 and 6,983 observations.

| Model | Mixed ions (353), base → expanded | PFAS (645), base → expanded | External workbook (120), base → expanded |
|---|---:|---:|---:|
| Reference transport | 22.18 → 22.18 | 12.07 → 12.07 | 15.38 → 15.38 |
| HeatDraft, $\gamma=0.45$ | 18.27 → 16.70 | 9.19 → 14.50 | 16.46 → 18.21 |
| HeatDraft, $\gamma=0$ | 18.29 → 16.62 | 9.08 → 13.99 | 16.15 → 17.31 |
| XGBoost | 16.39 → 16.66 | 7.89 → 7.98 | 16.29 → 16.24 |
| Band-weighted XGBoost | 19.39 → 20.83 | 9.11 → 9.80 | 16.94 → 18.46 |
| Random forest | 14.21 → 15.52 | 8.44 → 8.93 | 15.42 → 15.48 |
| Multilayer perceptron | 20.00 → 21.16 | 9.81 → 10.95 | 44.77 → 35.20 |
| Additive residual model | 17.78 → 19.04 | 9.82 → 11.34 | 15.37 → 16.25 |

![Training-study fractions and changes in MAE on the three fixed holdouts](figures/fig3_scaling_and_scarcity.png)

**Figure 5.** (a) Overall MAE on fixed held-out study folds as a function of training-study availability. (b) Change in overall MAE on the fixed holdouts when 2,315 aqueous records were added to training. Positive values indicate increased error.

The expansion increased the number of training observations below 20% rejection from 244 to 721. On the mixed-ion holdout, HeatDraft's MAE below 20% rejection fell from 60.77 to 41.95 pp ($n=27$) and its equal-band MAE fell from 31.72 to 24.44 pp. The five comparison regressors had higher overall ion error after expansion. Random forest still had the lowest expanded-pool ion error, at 15.52 pp overall and 16.95 pp across the five bands. The fitted closure model treats individual tracer ions through a reduced transport formulation. Mixed-electrolyte coupling and incomplete knowledge of feed composition are plausible contributors to the remaining error (Wang and Lin, 2021). The expansion also changed membrane and solute composition, so the results cannot isolate the contribution of additional low-rejection examples.

On the PFAS holdout, expansion increased HeatDraft's overall error by 5.31 pp. XGBoost gave 7.89 pp with base training and 7.98 pp with expanded training. Of the 645 scored PFAS rows, 541 were in the highest rejection band. The holdout included zero observations below 20% and only three in the 20–40% band, so it gives little evidence about low-rejection PFAS. Research that explicitly accounts for analytical censoring provides a complementary approach (Tomsovic et al., 2026).

The external workbook scores were weak across models, with negative $R^2$ for every fitted model under both training sizes. The six values recorded as 0% rejection correspond to carbofuran or malathion at pH 10 across three membranes. The source study describes nondetection and possible hydrolysis under these conditions (Šurlan et al., 2025a). The saved benchmark scores these cells as numeric zeros. Their status limits the interpretation of these errors as evidence about membrane transport. An arithmetic sensitivity analysis excluding the six coded zeros reduces the base HeatDraft MAE from 16.46 to approximately 12.75 pp and the reference transport MAE from 15.38 to approximately 11.59 pp on 114 rows. This calculation uses the saved band counts and errors at the original benchmark feed input.

### 4.4 Model behavior and empirical interval coverage

In an illustrative NF270–bromoacetic acid sweep, predicted rejection increased on the pH grid from 3.6 to 10 and decreased from 93.28% to 5.26% over the 1–200 mM ionic-strength grid. The pressure response peaked at 5 bar, then fell to 23.96% at 40 bar, failing the low-to-mid-pressure monotonicity check. Effective pore radii for 12 membranes remained close to the registry values used in the model (Spearman $\rho=0.9965$ for base training). The sweeps and radius comparison describe the model under the selected inputs (Figure S1). They cannot establish response directions in other systems or independently estimate pore geometry.

Nominal 80% residual intervals covered 76.8%, 76.1% and 62.5% of mixed-ion, PFAS and external workbook observations, respectively, with base training. Coverage after expansion was 73.7%, 61.6% and 61.7% (Figure S2). Mean half-widths decreased in all three cases. The calibrations contained study-label overlap between fitting and calibration, and exchangeability across datasets is unverified (Section 3). These are empirical results for the scored rows. A publication-level calibration split and a separate evaluation of coverage under study shift are needed before relying on the intervals for screening (Angelopoulos and Bates, 2023).

### 4.5 Limits of the comparison

The benchmarks use retrospective literature data with uneven coverage of membrane types and feed conditions. Study folds depend on the quality of bibliographic identifiers, and repeated benchmarking during development makes the scores descriptive of this model comparison. Inputs such as membrane charge and permeability can come from registry values even on held-out membranes, so those tests describe transfer to membrane IDs with descriptor information available. The present point model also cannot represent the full range of negative rejections reported for coupled electrolyte systems. These limitations matter when extrapolating to new water matrices or using the model for operating decisions.


### 4.6 Use in membrane and feed screening

The most direct application is deciding which combinations to test. For a candidate membrane and compound at a specified pressure, the solver provides a predicted rejection and exposes the inputs that control the major pathway. If a high predicted rejection depends on charged exclusion, a screening study can prioritize measurements at relevant pH and ionic strength. If the prediction depends on the distribution of large pores or matrix affinity, membrane characterization and neutral tracer tests are more informative. When mass transfer or short exposure matters, matching flux, mixing and measurement time makes tests more comparable. These are uses of the physical decomposition under specified inputs. They do not require interpreting each fitted coordinate as a measured property.

The observed transfer scores bound that use. The ion result suggests that more aqueous training data can help on some weakly rejected ions, although the random forest retained the lowest overall error. The PFAS result shows why this gain should be checked separately by contaminant class. Absolute errors in the lowest rejection band and empirical interval undercoverage remain too large for treating a predicted treatment threshold as established solely by this model. The available evidence supports prioritizing measurements and comparing operating scenarios. A performance claim for a specific water matrix requires direct validation under its feed and hydraulic conditions.

## 5. Conclusions

Early global and zonal fits showed that a gain on one evaluation split could coexist with poorer cross-study transfer or large shifts in fitted pore radius. The final design uses the transport calculation to constrain where and how learned corrections enter. Bounded parameter learning improved performance over the reference transport calculation on all three grouped trace-organic splits. Against the comparison regressors, its advantage was clearest on held-out membrane and study groups and in the lowest rejection band. XGBoost led on overall error when molecular connectivity was held out. The comparison depends on the intended use of the model and on the weight placed on low-rejection observations.

Expanding the aqueous training pool improved transfer to held-out ion studies and worsened transfer to the PFAS and external-study holdouts. Random forest retained lower overall ion error after expansion. Empirical prediction-interval coverage was below nominal on all three holdouts for both training pools. The results support evaluating training additions by target class and reporting coverage and rejection-band performance alongside aggregate error. The physical decomposition can guide which membrane–solute combinations to test and which operating variables to measure. Independent study validation with measured feed chemistry, hydrodynamics and coupon properties is needed to establish which closure adjustments transfer across laboratories.

## Data and code availability

Public data sources are linked in the reference list. The primary compilation, loaders, fit and evaluation scripts, and summary metrics are identified in the Supporting Information. A citable archive for the study-specific dataset and code has yet to be established.

## References

- Angelopoulos, A. N., & Bates, S. (2023). Conformal prediction: A gentle introduction. *Foundations and Trends in Machine Learning*, 16(4), 494–591. [Article](https://doi.org/10.1561/2200000101)
- Bowen, W. R., & Welfoot, J. S. (2002). Modelling the performance of membrane nanofiltration—critical assessment and model development. *Chemical Engineering Science*, 57(7), 1121–1137. [Article](https://doi.org/10.1016/S0009-2509%2801%2900413-4)
- Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11, 2079–2107. [Article](https://jmlr.org/papers/v11/cawley10a.html)
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794. [Article](https://doi.org/10.1145/2939672.2939785)
- Davies, C. W. (1938). The extent of dissociation of salts in water. Part VIII. An equation for the mean ionic activity coefficient of an electrolyte in water, and a revision of the dissociation constants of some sulphates. *Journal of the Chemical Society*, 2093–2098. [Article](https://doi.org/10.1039/JR9380002093)
- Dechadilok, P., & Deen, W. M. (2006). Hindrance factors for diffusion and convection in pores. *Industrial & Engineering Chemistry Research*, 45(21), 6953–6959. [Article](https://doi.org/10.1021/ie051387n)
- Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning*, 63(1), 3–42. [Article](https://doi.org/10.1007/s10994-006-6226-1)
- Hayduk, W., & Laudie, H. (1974). Prediction of diffusion coefficients for nonelectrolytes in dilute aqueous solutions. *AIChE Journal*, 20(3), 611–615. [Article](https://doi.org/10.1002/aic.690200329)
- Heiranian, M., Fan, H., Wang, L., Lu, X., & Elimelech, M. (2023). Mechanisms and models for water transport in reverse osmosis membranes: History, critical assessment, and recent developments. *Chemical Society Reviews*, 52(24), 8455–8480. [Article](https://doi.org/10.1039/D3CS00395G)
- Hu, A., Wei, X., Liu, Y., Zhang, K., Wang, X., Zhai, C., Duan, L., Lu, D., Van der Bruggen, B., Xia, S., & Tang, C. Y. (2026). Optimizing ternary preparation parameters of thin-film nanocomposite membranes for tailored selectivity via interpretable machine learning. *Environmental Science & Technology*, 60(17), 12978–12991. [Article](https://doi.org/10.1021/acs.est.5c17147) · [Supplementary data](https://doi.org/10.1021/acs.est.5c17147.s002)
- Jeong, N., Chung, T.-h., & Tong, T. (2021). Predicting micropollutant removal by reverse osmosis and nanofiltration membranes: Is machine learning viable? *Environmental Science & Technology*, 55(16), 11348–11359. [Article](https://doi.org/10.1021/acs.est.1c04041)
- Jeong, N., Epsztein, R., Wang, R., Park, S., Lin, S., & Tong, T. (2023). Exploring the knowledge attained by machine learning on ion transport across polyamide membranes using explainable artificial intelligence. *Environmental Science & Technology*, 57(46), 17851–17862. [Article](https://doi.org/10.1021/acs.est.2c08384) · [Supplementary data](https://doi.org/10.1021/acs.est.2c08384.s002)
- Nghiem, L. D., Schäfer, A. I., & Elimelech, M. (2005). Pharmaceutical retention mechanisms by nanofiltration membranes. *Environmental Science & Technology*, 39(19), 7698–7705. [Article](https://doi.org/10.1021/es0507665)
- Psichogios, D. C., & Ungar, L. H. (1992). A hybrid neural network-first principles approach to process modeling. *AIChE Journal*, 38(10), 1499–1511. [Article](https://doi.org/10.1002/aic.690381003)
- Ritt, C. L., Stassin, T., Davenport, D. M., DuChanois, R. M., Nulens, I., Yang, Z., Ben-Zvi, A., Segev-Mark, N., Elimelech, M., Tang, C. Y., Ramon, G. Z., Vankelecom, I. F. J., & Verbeke, R. (2022). The Open Membrane Database: Synthesis–structure–performance relationships of reverse osmosis membranes. *Journal of Membrane Science*, 641, 119927. [Article](https://doi.org/10.1016/j.memsci.2021.119927) · [Database repository](https://github.com/Open-Membrane-Database/membranes)
- Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort, J. J., Schröder, B., Thuiller, W., Warton, D. I., Wintle, B. A., Hartig, F., & Dormann, C. F. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929. [Article](https://doi.org/10.1111/ecog.02881)
- Schock, G., & Miquel, A. (1987). Mass transfer and pressure loss in spiral wound modules. *Desalination*, 64, 339–352. [Article](https://doi.org/10.1016/0011-9164%2887%2990107-X)
- Spiegler, K. S., & Kedem, O. (1966). Thermodynamics of hyperfiltration (reverse osmosis): Criteria for efficient membranes. *Desalination*, 1(4), 311–326. [Article](https://doi.org/10.1016/S0011-9164%2800%2980018-1)
- Šurlan, J., Galinha, C. F., Maravić, N., Brazinha, C., Antić, I., Živančev, J., Đurišić-Mladenović, N., Šereš, Z., & Crespo, J. G. (2025a). Pharmaceuticals, pesticides, and poly- and perfluoroalkyl substances at surface water occurrence levels—impact of compound specific physicochemical properties on nanofiltration and reverse osmosis processes. *Membranes*, 15(12), 358. [Article](https://doi.org/10.3390/membranes15120358)
- Šurlan, J., Galinha, C. F., Maravić, N., Brazinha, C., Antić, I., Živančev, J., Đurišić-Mladenović, N., Šereš, Z., & Crespo, J. (2025b). Raw and analyzed data for manuscript “Pharmaceuticals, Pesticides, and Poly- and Perfluoroalkyl Substances at Surface Water Occurrence Levels—Impact of Compound Specific Physicochemical Properties on Nanofiltration and Reverse Osmosis Processes” [Data set]. Zenodo. [Data set](https://doi.org/10.5281/zenodo.17732831)
- Sutzkover, I., Hasson, D., & Semiat, R. (2000). Simple technique for measuring the concentration polarization level in a reverse osmosis system. *Desalination*, 131(1–3), 117–127. [Article](https://doi.org/10.1016/S0011-9164%2800%2990012-2)
- Tomsovic, Y., Gu, S., Doudrick, K., & Straub, A. P. (2026). Mechanistic insights into PFAS rejection in nanofiltration and reverse osmosis from data-driven analysis. *Environmental Science & Technology*, 60(18), 13711–13723. [Article](https://doi.org/10.1021/acs.est.6c02287) · [Supplementary data](https://doi.org/10.1021/acs.est.6c02287.s002)
- Van Buggenhout, S., Ignacz, G., Caspers, S., Dhondt, R., Lenaerts, M., Lenaerts, N., et al. (2025). Open and FAIR data for nanofiltration in organic media: A unified approach. *Journal of Membrane Science*, 713, 123356. [Article](https://doi.org/10.1016/j.memsci.2024.123356) · [Archived snapshot](https://github.com/Liubo-520/OSN-HiFT/blob/main/data/raw/external/OMD_SRNF_2026-10-23.csv)
- Wang, H., Zeng, J., Dai, R., & Wang, Z. (2024). Understanding rejection mechanisms of trace organic contaminants by polyamide membranes via data-knowledge codriven machine learning. *Environmental Science & Technology*, 58(13), 5878–5888. [Article](https://doi.org/10.1021/acs.est.3c08523) · [Supplementary data](https://doi.org/10.1021/acs.est.3c08523.s001)
- Wang, R., & Lin, S. (2021). Pore model for nanofiltration: History, theoretical framework, key predictions, limitations, and prospects. *Journal of Membrane Science*, 620, 118809. [Article](https://doi.org/10.1016/j.memsci.2020.118809)
- Wijmans, J. G., & Baker, R. W. (1995). The solution-diffusion model: A review. *Journal of Membrane Science*, 107(1–2), 1–21. [Article](https://doi.org/10.1016/0376-7388%2895%2900102-I)
- Zhang, Y., Han, B., Song, Q., Jin, S., Lu, Z., Lu, S., Zhang, X., Zhang, Y., & Li, D. (2025). Revealing key structural and operating parameters on salt/dye separation of loose nanofiltration membrane by ensemble machine learning. *Journal of Membrane Science*, 732, 124274. [Article](https://doi.org/10.1016/j.memsci.2025.124274) · [Data repository](https://github.com/yuanjiZhang717/loose-nanofiltration)
- Zhao, Z., Wu, M., Lu, D., Kong, Z., Ye, Z., Liang, L., & Zhang, L. (2026). A physics-informed machine learning framework for understanding the rejection mechanism of hydrophilic micropollutants in polyamide membranes. *Journal of Membrane Science*, 740, 124925. [Article](https://doi.org/10.1016/j.memsci.2025.124925)

## Supporting information

### S1. Model parameters and archived evaluation

The 19 closure coordinates and their order, bounds, step allowances and masks are defined in &code&heatdraft/closures/coupled_tree_closures.py&code&. The 0.45 configuration is followed across the main comparisons. The unweighted configuration is reported separately where available. The protocol in Section 3 describes the associated changes to internal model selection.

**Table S1.** Rejection-band MAE (pp) and pooled out-of-fold $R^2$ on the trace organic contaminant benchmark. The band counts apply to all models in each protocol.

| Held-out group | Model | <20% | 20–<40% | 40–<60% | 60–<80% | 80–100% | $R^2$ |
|---|---|---:|---:|---:|---:|---:|---:|
| Membrane | Observations | 90 | 84 | 93 | 172 | 909 | — |
| Membrane | Reference transport | 33.91 | 33.32 | 21.06 | 18.69 | 8.57 | 0.321 |
| Membrane | HeatDraft (γ = 0.45) | 25.81 | 22.72 | 17.63 | 16.93 | 10.03 | 0.419 |
| Membrane | HeatDraft (γ = 0) | 27.40 | 24.07 | 18.09 | 17.24 | 9.66 | 0.415 |
| Membrane | XGBoost | 30.93 | 24.86 | 17.46 | 11.46 | 13.04 | 0.432 |
| Membrane | Band-weighted XGBoost | 30.05 | 24.40 | 16.06 | 10.96 | 12.26 | 0.467 |
| Membrane | Random forest | 34.15 | 27.00 | 16.35 | 10.51 | 12.21 | 0.467 |
| Membrane | Additive residual | 32.03 | 26.53 | 17.24 | 14.33 | 10.18 | 0.439 |
| Study | Observations | 107 | 99 | 115 | 202 | 978 | — |
| Study | Reference transport | 34.65 | 33.79 | 21.64 | 19.22 | 8.83 | 0.285 |
| Study | HeatDraft (γ = 0.45) | 30.29 | 26.42 | 17.65 | 18.27 | 9.08 | 0.381 |
| Study | HeatDraft (γ = 0) | 31.46 | 26.71 | 17.52 | 17.93 | 8.64 | 0.389 |
| Study | XGBoost | 39.93 | 28.56 | 18.71 | 13.89 | 11.33 | 0.366 |
| Study | Band-weighted XGBoost | 38.03 | 27.61 | 16.78 | 13.97 | 12.75 | 0.350 |
| Study | Random forest | 41.54 | 27.40 | 16.25 | 12.75 | 11.35 | 0.402 |
| Study | Additive residual | 37.95 | 28.21 | 17.26 | 15.44 | 10.41 | 0.366 |
| Molecule | Observations | 107 | 99 | 115 | 202 | 978 | — |
| Molecule | Reference transport | 34.65 | 33.79 | 21.64 | 19.22 | 8.83 | 0.285 |
| Molecule | HeatDraft (γ = 0.45) | 26.31 | 23.32 | 17.41 | 17.18 | 8.99 | 0.473 |
| Molecule | HeatDraft (γ = 0) | 28.20 | 25.81 | 17.81 | 16.40 | 8.21 | 0.485 |
| Molecule | XGBoost | 28.91 | 23.29 | 16.52 | 10.93 | 7.69 | 0.605 |
| Molecule | Band-weighted XGBoost | 27.16 | 20.68 | 14.00 | 11.91 | 9.10 | 0.605 |
| Molecule | Random forest | 33.54 | 24.75 | 16.13 | 11.28 | 8.28 | 0.560 |
| Molecule | Additive residual | 35.78 | 27.67 | 17.54 | 13.14 | 7.52 | 0.489 |

### S2. Transport sweeps and interval coverage

![Simulated pH, ionic strength and pressure sweeps, with registry and fitted pore radii](figures/fig4_physical_verification.png)

**Figure S1.** HeatDraft ($\gamma=0.45$) predictions on a bromoacetic acid–NF270 template after base and expanded training. The pH sweep uses 10 mM ionic strength and the membrane charge model in place of measured zeta potential. The ionic-strength and pressure sweeps use pH 7. The pressure sweep uses 10 mM ionic strength and recomputes water flux. Panel d compares the model radii at 10 bar with the registry values supplied to the model for the 12 membranes. The dashed line shows equality.

![Empirical coverage and mean half-width of nominal 80% prediction intervals](figures/fig5_multicorpus_and_conformal.png)

**Figure S2.** Empirical coverage and mean half-width of nominal 80% residual intervals for the separately fitted calibration models. The external workbook estimates retain the coded nondetections and feed input described in Section 3.1.

**Table S2.** Band counts and empirical interval performance on the scored transfer sets. The received PFAS holdout included 744 records, of which 645 were eligible for scoring.

| Holdout | <20% | 20–<40% | 40–<60% | 60–<80% | 80–100% | Base coverage / half-width (% / pp) | Expanded coverage / half-width (% / pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixed ions | 27 | 27 | 40 | 63 | 196 | 76.8 / 23.83 | 73.7 / 21.70 |
| PFAS | 0 | 3 | 37 | 64 | 541 | 76.1 / 18.94 | 61.6 / 13.98 |
| External workbook | 6 | 1 | 14 | 18 | 81 | 62.5 / 18.31 | 61.7 / 16.75 |

The external workbook sensitivity estimate in Section 4.3 is an arithmetic calculation from archived results. It recomputes the count-weighted MAE over the four bands that remain after excluding the six pH-10 records coded as zero. Because the underlying band MAEs were rounded in the archive, the recomputed values are approximate.

### S3. Data and execution record

The primary compilation is `data/Nature paper.xlsx`. Its SHA-256 is `26366f0adf578018c3794b77f14f06c3cf2b36bb2b1f41a740444133856da749`. Dataset links are provided in the references and local source details are listed in `datasets/external/README.md` and `datasets/open_corpus/CATALOG.md`.

The tables and figures use these archived metric files. Hashes are SHA-256.

- `runs/m9_coupled_tree_v24/metrics.json` — `bd8e5019231184de2c4892488ee7d5bc831e4fb81ee880021d0669febacb9cb7`
- `runs/m9b_expanded_corpus_v24/metrics.json` — `ff9223c54e5b623f7078973d67d32b1c84a5b7fb08acc22ab6af3d0ea22b5abe`

From the repository root, regenerate figures with the project dependencies and Matplotlib installed. This step reads the input workbooks and saved metrics.

```shell
python -X utf8 -m paper.generate_figures
```

The commands below launch the archived experiment configurations and write metrics to their respective run directories. Preserve the archived files before running them into the same directories.

```shell
python -X utf8 -m heatdraft.training.run_m9_coupled_tree_v24
python -X utf8 -m heatdraft.training.run_m9b_expanded_corpus_v24
```

### S4. Fitted coordinates

**Table S3.** The 19 raw fitting coordinates in implementation order. The allowance is the baseline value of $a_{ij}$ before applying observation-specific mechanism masks.

| Coordinate | Physical use | $L_j$ | Allowance |
|---|---|---:|---:|
| `d_log_rp` | Uncompacted radius | 0.42 | 0.35 |
| `d_log_sigma` | Pore-size spread | 0.35 | 0.30 |
| `d_log_p_defect` | Common defect passage | 1.10 | 0.40 |
| `d_log_rsol_nf` | NF and zwitterion size | 0.65 | 0.78 |
| `d_log_rsol_ion` | Ion size | 1.05 | 0.98 |
| `d_log_rsol_pfas` | PFAS size | 0.65 | 0.75 |
| `d_log_chg_co` | Co-ion charge | 1.55 | 0.85 |
| `d_log_chg_ci` | Counter-ion charge | 1.55 | 0.85 |
| `d_log_beta_ci` | Counter-ion exit factor | 1.40 | 0.85 |
| `d_log_eps_ion` | Ion and zwitterion dielectric | 0.92 | 0.88 |
| `d_log_chg_pfas` | PFAS charge | 1.55 | 0.80 |
| `d_log_eps_pfas` | PFAS dielectric | 0.92 | 0.80 |
| `d_log10_km` | RO partition shift | 2.00 | 0.88 |
| `d_log_dm` | RO diffusivity | 2.00 | 0.82 |
| `d_log_phi_nf` | NF and zwitterion affinity | 1.80 | 0.85 |
| `d_log_phi_ion` | Ion affinity | 1.80 | 0.88 |
| `d_log_phi_pfas` | PFAS affinity | 1.80 | 0.80 |
| `d_log_b_nf` | NF matrix permeability and coupling | 4.20 | 1.00 |
| `d_log_gamma_k` | Sherwood multiplier | 0.90 | 0.45 |

### S5. Experiment development and archived evidence

The model developed through a sequence of physics, closure and evaluation experiments. Earlier stages used different model and evaluation settings. The final cross-model comparisons use the M9 and M9b protocols in Section 3.

**Table S4.** Development experiments and metric archives. Paths are relative to the repository root.

| Stage | Experiment | Archive |
|---|---|---|
| M2 | Established the sequential reference calculation and its grouped organic-solute benchmarks. | `runs/m2_pure_physics/metrics.json` |
| M3 | Tested shared bounded neural closures inside the same transport chain. | `runs/m3_ml_closures/metrics.json` |
| M4 | Tested transfer from organics to an uncensored PFAS cohort, recording abstention and empirical interval coverage. | `runs/m4_final/metrics.json` |
| M5 | Extended ingestion and evaluation to additional trace-organic, mixed-ion, single-salt, PFAS and external workbook data. | `runs/m5_new_datasets_eval/metrics.json` |
| M6 | Evaluated regime-specific neural closures, grouped organic and pooled transfer benchmarks, and physical response sweeps. | `runs/m6_zone_experiments/metrics.json` |
| M6b and M6c | Tested post-physics calibration and separated errors by observed rejection band. | `runs/m6_zone_experiments/metrics_m6b_zone_cal.json` |
| M6c | Recorded raw and calibrated rejection-band diagnostics. | `runs/m6_zone_experiments/metrics_m6c_20pct_bands.json` |
| M7 | Tested zone-dependent ion-radius adjustments and single-salt augmentation with neural closures. | `runs/m7_zonal_mix_v23/metrics.json` |
| M8 | Compared neural closures with feature-based predictors under common outer partitions and emphasized errors in low-rejection bands. | `runs/m8_5band_recovery/metrics.json` |
| M9 | Replaced neural closure fitting with the sensitivity-target tree algorithm and ran the final grouped and pooled comparisons. | `runs/m9_coupled_tree_v24/metrics.json` |
| M9b | Tested training-study scarcity and aqueous expansion while holding evaluation partitions fixed. | `runs/m9b_expanded_corpus_v24/metrics.json` |
