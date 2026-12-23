# 4. Data and evaluation

## 4.1 Sources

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

## 4.2 What the sources do not report

The primary compilation contains no measured water flux, permeance, temperature, ionic strength or cross-flow velocity. The calculation therefore uses 25 °C, 10 mM and default cell hydraulics for all its rows, together with registry values of permeance and pore radius. Some recorded values also look like defaults: pH is exactly 7.0 in 56% of rows and the test duration is exactly 10 minutes in 51%.

Several errors in the source files had to be corrected before use. Diffusivities under one heading came in two groups that differ by about four orders of magnitude (817 and 538 rows), which indicates mixed units. The tabulated pore and Stokes radii turned out to be power laws of molecular-weight cut-off and molar mass on inconsistent scales, so the solute appeared larger than the pore in 77.5% of rows. We replaced the first with registry radii and recomputed the second from diffusivity. Structures that disagreed with the reported molar mass were repaired or excluded. That check missed 102 rows of the second organics compilation in which perfluorinated acids are written without fluorine, because the reported molar masses contain the same error. These and 17 rows of three other compounds were repaired. In the CEC source, six results for malathion and carbofuran at pH 10 are coded as 0% although neither stream contained a detectable amount, and the feed concentration was entered 1,000 times too high in our input. Both problems were found after the calculations. Results for this source are therefore exploratory, and Section 6.6 gives the effect of removing the six rows. The wrong feed concentration does not change the predictions of the reference model for these solutes.

## 4.3 Tests

Each test withholds whole groups.

1. **New membranes.** Each of the 19 membranes with at least 20 observations is held out in turn (1,348 test rows). Registry properties of the held-out membrane remain available, as they would be for a new commercial product.
2. **New studies.** Five folds grouped by publication (1,501 rows).
3. **New molecules.** Five folds grouped by molecular structure (1,501 rows). Nearly all test rows (1,498) involve a membrane that is also present in training, so this test asks about new compounds on familiar membranes.
4. **Other solute classes.** Models are trained on a pool of 4,606 rows from the organic, ion and PFAS sources, and tested on studies withheld from that pool: 353 ion rows from 7 studies, 645 PFAS rows from 16 studies, and the 120 CEC rows.
5. **Amount of data.** The new-studies test is repeated with 25% and 50% of the training publications. Separately, 2,315 observations in water from four additional compilations (Ritt et al., 2022; Van Buggenhout et al., 2025; Zhang et al., 2025; Hu et al., 2026) are added to the pool of test 4.

Matching of publications uses normalized citation text, so related papers from one laboratory can fall on both sides of a split. In test 4 the compilations cite the same paper in different formats. Two withheld PFAS studies were therefore traced by title and removed from the pool (45 rows), together with 17 rows that repeat a test measurement reported in another paper. In the primary dataset, 26 rows have the same value under nearly the same conditions in another publication. Leaving them out changes the errors on new studies by at most 0.2 pp.

## 4.4 Models compared

Every model is given the same training and test rows. (The transport model returns no prediction for 409 of the 2,210 PFAS rows, mostly because pH is not reported. HeatDraft ignores the 310 of these that fall in the training pool of test 4, and the 99 in the test set are excluded for all models.) The comparators fall into three groups.

- **Transport only:** the reference model.
- **Direct regression:** XGBoost, XGBoost with band weights, random forest (Breiman, 2001) and, in test 4, a neural network.
- **Additive correction:** a learned model predicts the error of the reference model, and the prediction is added to its output. *Additive trees* use the same Extra Trees and XGBoost learners, settings and band weights as HeatDraft. They are the closest test of the design choice. Two differences remain: they use the descriptors of the comparators, and they are fitted once without inner validation. The *additive network* uses a small neural network.

The comparators receive all recorded descriptors, including pH and ionic strength, which the HeatDraft trees do not. Constant predictions show what can be achieved without any model. Settings are given in Section S5.

## 4.5 Scores and uncertainty

The main score is the mean absolute error (MAE) in percentage points (pp). Because most observations are highly rejected, we also report MAE within each 20-point band and its unweighted mean over the bands, the *equal-band MAE*.

Two models tested on the same rows make correlated errors, so separate confidence intervals say little about their difference. We therefore repeated the comparisons with every prediction stored and computed the difference in absolute error row by row. The repeated runs reproduced the MAEs of the original benchmark to the second decimal. Intervals of 95% come from the bootstrap. The publications in the test set are drawn at random with replacement 4,000 times, and the difference is recomputed each time. Whole publications are drawn because rows from one publication are not independent (for the single CEC study, solutes are drawn). The intervals reflect the choice of studies and exclude variation from refitting. An interval that contains zero is described as unresolved.

The tests were run repeatedly during development, and choices informed by them can favour the final model (Cawley and Talbot, 2010). The comparisons are therefore retrospective. Confirming them requires data that played no part in the design.

Prediction intervals with a nominal level of 80% were built by split conformal calibration (Lei et al., 2018; Angelopoulos and Bates, 2023). The half-width is the error that 80% of a set of withheld calibration observations do not exceed (Section S6).
