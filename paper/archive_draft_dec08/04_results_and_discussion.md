# 4. Results and discussion

## 4.1 What the earlier models exposed

The reference transport model established a useful baseline with no learned closures. In M2, global calibration increased membrane-held-out MAE from 13.96 to 14.98 pp and study-held-out MAE from 14.69 to 15.05 pp. The shared neural closures in M3 brought the membrane-held-out error to 13.81 pp, while study-held-out error was 14.96 pp. Improvements on one split therefore gave limited evidence about transfer on another. The M4 PFAS test made that limitation more apparent. On the 1,801 scored rows, the organic-trained closure had 11.05 pp MAE compared with 10.12 pp for the transport reference. Below 20% rejection, its 58.77 pp MAE compared with 16.53 pp for the reference on five cases. This sparse comparison exposed a failure mode without establishing its frequency in PFAS experiments.

M5 broadened the evaluation to mixed and single salts and other public sources. The M6–M7 work introduced more targeted closures, evaluated pH and salinity sweeps, and tested post-physics calibration. In M7 the neural physics ensemble reached 13.11 pp on the molecule split, while its study-held-out error was 14.50 pp. Adding the ZPS calibrator increased these errors to 13.63 and 14.76 pp. The benefit of calibrating output therefore varied by protocol. M8 added rejection-band comparisons under common outer partitions. Its neural configuration at $\gamma=0.50$ produced an effective NF270 radius of 0.216 nm from a 0.420 nm registry anchor. On the same mixed-ion holdout, this configuration gave 28.31 pp overall MAE compared with 19.12 pp for the unweighted neural configuration. The combination of sensitivity to weighting and large parameter drift motivated a tighter geometry update and separate ion and PFAS closure channels.

M9 implements those changes through the sensitivity-target tree procedure in Section 2.2. The corresponding NF270 audit gave a model radius of 0.420 nm, close to its registry anchor. This is evidence of stronger anchoring in the final implementation. It does not independently establish the true pore radius. The development runs changed several choices together. They explain the origin of the final design and do not serve as one-factor ablations. The remaining sections compare models on common held-out rows and show where these changes helped in prediction.

## 4.2 Transfer across membranes, studies and compounds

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

## 4.3 Training-set size and composition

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

## 4.4 Model behavior and empirical interval coverage

In an illustrative NF270–bromoacetic acid sweep, predicted rejection increased on the pH grid from 3.6 to 10 and decreased from 93.28% to 5.26% over the 1–200 mM ionic-strength grid. The pressure response peaked at 5 bar, then fell to 23.96% at 40 bar, failing the low-to-mid-pressure monotonicity check. Effective pore radii for 12 membranes remained close to the registry values used in the model (Spearman $\rho=0.9965$ for base training). The sweeps and radius comparison describe the model under the selected inputs (Figure S1). They cannot establish response directions in other systems or independently estimate pore geometry.

Nominal 80% residual intervals covered 76.8%, 76.1% and 62.5% of mixed-ion, PFAS and external workbook observations, respectively, with base training. Coverage after expansion was 73.7%, 61.6% and 61.7% (Figure S2). Mean half-widths decreased in all three cases. The calibrations contained study-label overlap between fitting and calibration, and exchangeability across datasets is unverified (Section 3). These are empirical results for the scored rows. A publication-level calibration split and a separate evaluation of coverage under study shift are needed before relying on the intervals for screening (Angelopoulos and Bates, 2023).

## 4.5 Limits of the comparison

The benchmarks use retrospective literature data with uneven coverage of membrane types and feed conditions. Study folds depend on the quality of bibliographic identifiers, and repeated benchmarking during development makes the scores descriptive of this model comparison. Inputs such as membrane charge and permeability can come from registry values even on held-out membranes, so those tests describe transfer to membrane IDs with descriptor information available. The present point model also cannot represent the full range of negative rejections reported for coupled electrolyte systems. These limitations matter when extrapolating to new water matrices or using the model for operating decisions.


## 4.6 Use in membrane and feed screening

The most direct application is deciding which combinations to test. For a candidate membrane and compound at a specified pressure, the solver provides a predicted rejection and exposes the inputs that control the major pathway. If a high predicted rejection depends on charged exclusion, a screening study can prioritize measurements at relevant pH and ionic strength. If the prediction depends on the distribution of large pores or matrix affinity, membrane characterization and neutral tracer tests are more informative. When mass transfer or short exposure matters, matching flux, mixing and measurement time makes tests more comparable. These are uses of the physical decomposition under specified inputs. They do not require interpreting each fitted coordinate as a measured property.

The observed transfer scores bound that use. The ion result suggests that more aqueous training data can help on some weakly rejected ions, although the random forest retained the lowest overall error. The PFAS result shows why this gain should be checked separately by contaminant class. Absolute errors in the lowest rejection band and empirical interval undercoverage remain too large for treating a predicted treatment threshold as established solely by this model. The available evidence supports prioritizing measurements and comparing operating scenarios. A performance claim for a specific water matrix requires direct validation under its feed and hydraulic conditions.
