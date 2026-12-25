# 6. Results

## 6.1 The transport model without learning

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

## 6.2 New membranes, studies and molecules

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

## 6.3 Low rejection and the ranking of membranes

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

## 6.4 What each component contributes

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

## 6.5 What the corrections do

On new studies the learned coordinates change the prediction by 7.0 pp on average and by 2.3 pp at the median, so a minority of observations receive most of the correction. Solutes that the unfitted model predicts above 80% are mainly shifted down, and those it predicts below 40% mainly up (Figure 15c).

Applied one at a time (Figure 15a), the largest effects come from the effective size of neutral solutes on NF membranes (2.1 pp on average), the effective size of charged organics (1.5 pp) and the partition coefficient in RO (0.7 pp). Their value on new studies differs (Figure 15b). Removing the size correction for neutral solutes raises the MAE by 0.16 pp and removing the partition correction by 0.12 pp, in all five fits. Removing the size correction for charged organics lowers it by 0.19 pp on average, so this correction did not transfer between studies, although at least one of the five fits disagrees. The corrections of permittivity and wall affinity for charged solutes were also harmful, in all five fits.

![Size and value of each learned correction, and where corrections act](figures_v3/f11_learned.png)

**Figure 15.** Learned corrections on new studies. (a) Mean absolute change in predicted rejection when a coordinate is applied alone, for the 12 largest coordinates. (b) Rise in MAE when it is removed from the full set; red marks corrections that increased the error. Lines show the range of five fits. (c) Total shift of all 19 coordinates against the uncorrected prediction.

Because each correction belongs to a named quantity, its value can be read (Figure 16a). Charged organics are given an effective size about 11% smaller than their Stokes radius at the median, which lowers their predicted rejection and offsets part of the positive bias of Table 5. The partition coefficient in RO is raised by a median factor of 1.6, with 90% of the values between 0.6 and 6.2. This is the widest correction, on the quantity known least well. Pore radii stay within 7% of the registry for 90% of the rows.

Two fits with different seeds agree on the pattern of most corrections. The mean correlation between them is 0.80 to 0.91, and 0.49 for the pore radius (Figure 16b). The fits share most of their training rows, so this shows that the values are reproducible and not that they are right. Several of the well-reproduced corrections, among them the effective size of charged organics, made predictions on new studies worse. The learned values are traceable corrections, not measurements of the underlying quantities.

![Learned values of the main coordinates and their agreement between fits](figures_v3/f18_values.png)

**Figure 16.** (a) Learned multipliers on the assumed values for the observations of new studies to which each coordinate applies. Circles are medians, thick bars the middle half and thin bars the 5th to 95th percentiles. Grey bands show the reachable range (Table 3). (b) Correlation of the values between two fits with different seeds, averaged over all pairs of fits.

## 6.6 Amount and mix of training data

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

## 6.7 Prediction intervals and response to operating conditions

Nominal 80% intervals covered 75% of the ion, 66% of the PFAS and 79% of the CEC observations after training on the base pool, with mean half-widths of 25, 14 and 25 pp (Table S6). With the expanded pool the coverage was 71%, 59% and 75%. Single fits covered as little as 52% of the PFAS observations. The shortfall is expected when new studies differ from those used for calibration.

The fitted model keeps the expected directions for bromoacetic acid on NF270 (Figure S3). With the base pool, rejection rises from 9% at pH 3 to 53% at pH 7 and above, and it falls from 92% to 4% as ionic strength grows from 1 to 200 mM. With pressure it peaks near 5 bar and falls to 18% at 40 bar. The decline comes from the film correction. At 40 bar the unfitted model computes a flux of about 500 L m$^{-2}$ h$^{-1}$ and $J_w/k_{\rm mt}\approx4$, so the wall concentration is many times the bulk value although the intrinsic rejection keeps rising. Such fluxes are outside normal NF operation, and predictions there are extrapolations.
