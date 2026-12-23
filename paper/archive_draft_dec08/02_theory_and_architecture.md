# 2. Transport model and closure learning

## 2.1 Sequential transport model

A HeatDraft prediction begins with a solute identity, a membrane description, and the conditions of the filtration experiment. The target is the percentage of solute rejected relative to the bulk feed. To estimate it, the model first establishes the physical state of the feed (Stages 0–2). It then calculates the membrane state and water flux (Stages 3–4), uses these quantities to route and combine passage pathways (Stages 5–6), and translates intrinsic passage into apparent rejection (Stages 7–8). For example, a change in feed pH can alter solute charge before the membrane charge and the strength of electrostatic exclusion are evaluated. This ordering keeps the dependencies explicit when comparing experiments conducted under different conditions.

HeatDraft combines fixed calculation rules with bounded constitutive closures. A closure supplies a quantity such as an effective pore radius, a solute entry-radius scale or a membrane–water partition coefficient that the available record cannot determine directly. The same flow of calculations is used to evaluate the effect of a closure adjustment. In the fitted model this makes the rejection sensitivity to a parameter available for training, as described in Section 2.2. The learned parameters enter the individual transport calculations described below.

### Stage 0. Chemical identity, units and prediction eligibility

**Identify the solute and membrane.** The organic loaders resolve structures to canonical SMILES and InChIKeys. The connectivity block is used for grouping in molecule-held-out validation. Source-specific processing can strip salt or hydrate fragments and repair documented structure errors. For a structure without a verified repair and a valid reported mass, the identity check ordinarily accepts agreement within $\max(5~\mathrm{Da},0.10M_{\rm rep})$ with the parent or original structure. The resolver also checks specified named salt adducts. This prevents a counterion or a hydration fragment from being carried forward as if it were the permeating organic solute. Inorganic datasets supply their ion identity and valence separately. The model maps known membrane aliases to registry entries so that literature measurements and nominal properties refer to a consistent membrane label.

**Convert values and retain availability.** Pressure and flux enter the engine in Pa and m s$^{-1}$, respectively. The conversions are $1~\mathrm{bar}=10^5~\mathrm{Pa}$, $1~\mathrm{L\,m^{-2}\,h^{-1}}=2.77778\times10^{-7}~\mathrm{m\,s^{-1}}$, and $1~\mathrm{L\,m^{-2}\,h^{-1}\,bar^{-1}}=2.77778\times10^{-12}~\mathrm{m\,Pa^{-1}\,s^{-1}}$. Ionic strength in mM is numerically equal to ionic strength in mol m$^{-3}$. Background ionic strength $I$ and the trace solute feed concentration $c_f$ are separate inputs. Using $c_f$ as a substitute for $I$ would give an erroneously long electrostatic screening length in a saline feed containing a dilute contaminant. The batch retains field-availability indicators so a missing value can select a fallback or prevent scoring, depending on the variable.

**Establish whether a point prediction is supported.** The point engine requires a valid identity and membrane class, an available pH between 0 and 14, and usable hydraulic input. If flux is available, its admissible range is $0<J_w\le5\times10^{-3}$ m s$^{-1}$. Otherwise pressure must satisfy $0<\Delta P\le15$ MPa. The numerical input ranges also cover temperature from 273.15 to 353.15 K, molar mass from 5 to 2,000 Da and ionic strength from 0 to 6,000 mol m$^{-3}$. Rows outside the engine's domain can trigger abstention. These limits are computational admissibility checks. The range over which prediction accuracy has been tested is determined separately by the evaluation cohorts.

Temperature and ionic strength fall back to $T_0=298.15$ K and 10 mol m$^{-3}$ when missing from the canonical record. Cross-flow velocity uses the geometry-specific fallback in Stage 4 when its availability indicator is false. A prediction made with such values is conditional on those assumptions. In particular, a fill value introduced during batching does not satisfy the pH availability check. A finite value supplied by a source loader can satisfy it, making upstream provenance important. This matters when reading Section 3, where the candidate dataset and the scored subset can differ.

### Stage 1. Bulk properties and molecular geometry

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

### Stage 2. Solution chemistry and charge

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

### Stage 3. Membrane geometry, fixed charge and pore dielectric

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

### Stage 4. Mass transfer and the pressure–flux feedback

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

### Stage 5. Eligibility and passage weights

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

### Stage 6. Route-specific intrinsic transport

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

### Stage 7. Film correction

An experiment usually reports rejection against the bulk feed. The pore or polymer sees the concentration at the membrane surface. The film correction connects these definitions, so a change in flux or mixing need not be interpreted as a change in the selective layer.

The membrane-wall concentration exceeds the bulk concentration when rejected solute accumulates in the boundary layer. The implemented film correction takes $E_{\rm film}=\exp[-\min(J_w/k_{\rm mt},20)]$ and returns

$$
R_{\rm ss}=\operatorname{clip}\!\left[
\frac{R_{\rm int} E_{\rm film}}{\max[1-R_{\rm int}(1-E_{\rm film}),10^{-12}]},0,1
\right].
$$

### Stage 8. Transient sorption and reported rejection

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

## 2.2 Bounded constitutive closures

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

## 2.3 Missing-input sensitivity

A separate executor uses literature closures to inspect the effect of unmeasured inputs. It evaluates the transport model at the corners and midpoint of specified input ranges and at one-at-a-time endpoints, then reports the rejection span over those evaluations. The span describes sensitivity at the evaluated points. Benchmark accuracy and residual-based prediction intervals in this study use the point predictor.
