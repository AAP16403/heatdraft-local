# 3. Learning bounded parameters

## 3.1 What may be learned

Nineteen coordinates $\delta_j$ describe departures from the literature values (Table 3). Each has a limit $L_j$, and the solver receives the bounded value

$$
d_j=L_j\tanh(\delta_j/L_j),\qquad |\delta_j|\le L_j .
$$

Because $\delta_j$ is itself limited, the largest shift that can reach the solver is $0.762\,L_j$. Table 3 lists the resulting reachable ranges. Most coordinates multiply a parameter by $e^{d_j}$. Pore radius, for example, can change by a factor between 0.73 and 1.38. The corrected parameters pass through every later stage of the calculation, so a change in pore radius also alters $\ell_p$, the volumetric charge, the pore permittivity and the route weights. The output is always a solution of the transport equations.

## 3.2 Training targets from sensitivities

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

## 3.3 Tree ensembles

A tree ensemble predicts a quantity by combining many decision trees, each of which splits the training data by thresholds on the descriptors. Two kinds are used here, extremely randomized trees (Extra Trees; Geurts et al., 2006) and XGBoost (Chen and Guestrin, 2016). Each is trained to predict the targets of Section 3.2 from descriptors of the solute, membrane and operation (listed in Section S4), with one regressor per group in Table 3. The descriptors are restricted in three ways.

- **Membrane coordinates see membrane descriptors only.** A pore radius cannot depend on which solute is being filtered.
- **pH and ionic strength are withheld from the trees.** Their effects reach the prediction through speciation, membrane charge and screening. Descriptors derived from them, such as the solute's mean charge, are available.
- **PFAS coordinates have their own regressor** when at least 40 PFAS observations on NF membranes are available for fitting.

Two safeguards were added. Membranes with at least four training observations start from a shrunken offset, the median target multiplied by $n/(n+16)$ in the manner of empirical Bayes estimation (Efron and Morris, 1975). A membrane absent from training starts from zero. A support factor $G_i$ between 0.2 and 1 scales down the tree correction when descriptors fall outside the 1st–99th percentile range of the training data or are missing (Section S4).

Fitting proceeds in rounds. In each round the solver is run with the current coordinates, new targets are computed, the trees are fitted to them, and a fraction of their prediction (the step size) is added to the coordinates. About 18% of the training groups are set aside as an inner validation set. They choose the step size, stop the procedure when a round no longer lowers the validation error, and finally scale the sum of all rounds by an overall strength. Up to four rounds are allowed. Across the ten folds of the study and molecule tests, the number accepted varied from one to four.

The two tree models are averaged at the level of parameters, and the solver is run once more with the averaged values. That final run is the prediction called HeatDraft below.

## 3.4 Weighting the rare low-rejection cases

Highly rejected observations outnumber the others and dominate an unweighted fit. This is a regression form of class imbalance (Branco et al., 2016). Training rows are weighted by $n_b^{-\gamma}$, where $n_b$ is the number of rows in their 20-point rejection band. We report $\gamma=0.45$ as the main model and $\gamma=0$ as the unweighted variant. The inner validation score combines overall and band-averaged error and gives the bands slightly more weight in the $\gamma=0.45$ model (0.45 against 0.35), so the two variants differ in both respects.
