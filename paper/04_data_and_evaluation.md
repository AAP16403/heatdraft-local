# 4. Data and evaluation

## 4.1 Sources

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

## 4.2 What the sources do not report

The primary compilation contains no measured water flux, permeance, temperature, ionic strength or cross-flow velocity. The calculation therefore uses 25 °C, 10 mM and default cell hydraulics for all its rows, together with registry values of permeance and pore radius. Some recorded values also look like defaults: pH is exactly 7.0 in 56% of rows and the test duration is exactly 10 minutes in 51%.

Several errors in the source files had to be corrected before use (Table S8). The most consequential were diffusivities in mixed units, tabulated radii on inconsistent scales, and 102 rows of PFAS written without fluorine. Six results of the CEC study are coded as 0% rejection although neither stream contained a detectable amount. No rejection can be computed from them, and they are left out. The compilations were not re-extracted from the original articles, so further errors of this kind are likely.

## 4.3 Tests

Each test withholds whole groups.

1. **New membranes.** Each of the 19 membranes with at least 20 observations is held out in turn (1,348 test rows). Registry properties of the held-out membrane remain available, as they would be for a new commercial product.
2. **New studies.** Five folds grouped by publication (1,501 rows).
3. **New molecules.** Five folds grouped by molecular structure (1,501 rows). Nearly all test rows (1,498) involve a membrane that is also present in training, so this test asks about new compounds on familiar membranes.
4. **Other solute classes.** Models are trained on a pool of 4,606 rows from the organic, ion and PFAS sources, and tested on studies withheld from that pool: 353 ion rows from 7 studies, 645 PFAS rows from 16 studies, and the 114 CEC rows.
5. **Amount of data.** The new-studies test is repeated with 25% and 50% of the training publications, drawn anew for each of five repetitions. Separately, 2,315 observations in water from four additional compilations (Ritt et al., 2022; Van Buggenhout et al., 2025; Zhang et al., 2025; Hu et al., 2026) are added to the pool of test 4.

Matching of publications uses normalized citation text, so related papers from one laboratory can fall on both sides of a split. In test 4 the compilations cite the same paper in different formats. Two withheld PFAS studies were therefore traced by title and removed from the pool (45 rows), together with 17 rows that repeat a test measurement reported in another paper. In the primary dataset, 28 rows have the same value under nearly the same conditions in another publication. Leaving them out changes the errors of the learned models on new studies by less than 0.15 pp.

## 4.4 Models compared

Every model is given the same training and test rows. The comparators fall into three groups.

- **No learning:** the unfitted model, and a constant equal to a training median.
- **Direct regression:** XGBoost and random forest (Breiman, 2001) with fixed settings, XGBoost with band weights, both methods with settings tuned by inner cross-validation, and in test 4 a neural network.
- **Additive correction:** a learned model predicts the error of the unfitted model, and the prediction is added to its output.

The additive models show whether it matters where the correction enters, and they differ in how closely they follow HeatDraft. The *matched additive* model copies its procedure in full. It has the same Extra Trees and XGBoost learners, descriptors, starting prediction, inner validation, rounds, support factor and band weights. The only difference is that the trees predict one shift of the rejection in percentage points and not 19 parameter shifts. The *additive trees* use the same learners and weights in the simplest way. They are fitted once to all training rows, with the descriptors of the direct regressors. The *additive network* replaces the trees by a small neural network.

The direct regressors, additive trees and additive network receive all recorded descriptors, including pH and ionic strength, which the HeatDraft trees do not. Settings are given in Section S5. The transport model returns no prediction for 409 of the 2,210 PFAS rows, mostly because pH is not reported. The 99 of these in the test set of test 4 are excluded for all models. The 310 in its training pool remain available to the direct regressors.

## 4.5 Scores and uncertainty

The main score is the mean absolute error (MAE) in percentage points (pp). Because most observations are highly rejected, we also report MAE within each 20-point band and its unweighted mean over the bands, the *equal-band MAE*. Errors grouped by the observed value need care. Any imperfect model overpredicts observations selected for being low, and a model that spreads its predictions widely does better in the lowest band and worse elsewhere. Section 6.3 therefore also groups the errors by predicted value.

Every learned model was fitted five times with different random seeds, which also change the inner validation groups. Scores are means over the five fits. When two models are compared, the absolute error of each on an observation is first averaged over its fits, and the difference is taken row by row, because errors on the same rows are correlated.

Intervals of 95% come from the bootstrap. The unit that a test withholds is drawn at random with replacement 4,000 times, that is, membranes in the first test, publications in the second and molecules in the third, and the difference is recomputed each time. Whole units are drawn because rows that share a membrane, study or molecule are not independent. The three groupings cross each other, so Table S9 repeats the main comparisons with all three resampled together, which gives wider intervals. An interval that contains zero is described as unresolved. This means that the data do not show which model is better. It does not mean that the two are equal.

The tests were run repeatedly during development, and choices informed by them can favour the final model (Cawley and Talbot, 2010). The final review of the code also led to corrections: category labels lost by the trees, the charge of sulfonamides, and the feed concentration of one source. All results in Section 6 were computed after these corrections, with the same splits. The comparisons remain retrospective. Confirming them requires data that played no part in the design.

Prediction intervals with a nominal level of 80% were built by split conformal calibration (Lei et al., 2018; Angelopoulos and Bates, 2023). The half-width is the error that 80% of a set of withheld calibration observations do not exceed (Section S6).
