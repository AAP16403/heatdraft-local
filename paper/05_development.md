# 5. How the design was reached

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
