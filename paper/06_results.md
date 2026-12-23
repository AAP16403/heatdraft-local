# 6. Results

## 6.1 The transport model without learning

With literature and registry values only, the reference model predicts the 1,501 organic observations with an MAE of 14.7 pp and a mean bias of +2.5 pp. A constant equal to the training median gives 18.1 to 19.3 pp, depending on the test. No observation falls outside the model's admissible range.

Accuracy differs by membrane class and mechanism. The MAE is 9.5 pp for RO, 16.7 for tight NF and 18.2 for loose NF. Grouped by their dominant route, charged organics (R3) have an MAE of 12.2 pp and are overpredicted by 7.4 pp, while neutral solutes on the pore route (R2) have 21.2 pp and are underpredicted by 2.7 pp. Neutral solutes in RO are few (55 on the dense route) and poorly predicted, at 28.7 pp.

Removing the spread of pore sizes makes the model worse. Setting $\sigma^*$ to 1.05 for every membrane, which makes the pores nearly uniform, raises the MAE to 16.2 pp and the bias to +11.1 pp. A single pore radius excludes solutes that the data show passing.

## 6.2 New membranes, studies and molecules

HeatDraft improves on the reference model in all three tests, by 0.7 pp on new membranes, 1.1 pp on new studies and 1.8 pp on new molecules (Table 6). The 95% intervals exclude zero for studies and molecules but not for membranes (Figure 10).

- **New membranes.** HeatDraft has the lowest MAE, but no difference from another fitted model or the reference model is resolved. Its lead over the additive trees with the same weighting is 1.4 pp (−0.5 to 3.1), and over the additive network 0.4 pp (−1.2 to 1.8).
- **New studies.** HeatDraft again has the lowest MAE. Among the learned comparators, the difference is resolved only against band-weighted XGBoost (2.4 pp, 0.2 to 4.2). The additive trees are 0.9 pp behind (−0.9 to 2.5). Of the learned models, the five built on the transport model have the five lowest errors.
- **New molecules.** The order reverses. XGBoost and the additive trees are more accurate than HeatDraft by 1.5 to 1.7 pp, and these differences are resolved. Their training data contain related compounds measured on the same membranes, and they can use them without passing through the transport equations.

**Table 6.** MAE and equal-band MAE (pp) on the primary dataset. The lowest unrounded value in each column is in bold.

<!--T6-->
<table class="num"><thead><tr><th rowspan="2">Model</th><th colspan="2" class="g">New membranes (1,348)</th><th colspan="2" class="g">New studies (1,501)</th><th colspan="2" class="g">New molecules (1,501)</th></tr><tr><th>MAE</th><th>Equal-band</th><th>MAE</th><th>Equal-band</th><th>MAE</th><th>Equal-band</th></tr></thead><tbody><tr><td>Constant (training median)</td><td>18.1</td><td>40.6</td><td>19.3</td><td>41.0</td><td>18.8</td><td>40.4</td></tr><tr><td>Reference transport</td><td>14.0</td><td>23.1</td><td>14.7</td><td>23.6</td><td>14.7</td><td>23.6</td></tr><tr><td>HeatDraft, γ = 0.45</td><td><b>13.3</b></td><td>18.6</td><td>13.6</td><td>20.3</td><td>12.9</td><td>18.6</td></tr><tr><td>HeatDraft, γ = 0</td><td>13.3</td><td>19.3</td><td><b>13.4</b></td><td>20.4</td><td>12.6</td><td>19.3</td></tr><tr><td>Additive trees, γ = 0.45</td><td>14.6</td><td><b>18.1</b></td><td>14.5</td><td><b>19.8</b></td><td>11.4</td><td><b>16.0</b></td></tr><tr><td>Additive trees, γ = 0</td><td>14.5</td><td>18.7</td><td>13.9</td><td>20.4</td><td><b>11.2</b></td><td>17.0</td></tr><tr><td>Additive network</td><td>13.7</td><td>20.1</td><td>14.7</td><td>21.9</td><td>12.4</td><td>20.3</td></tr><tr><td>XGBoost</td><td>15.1</td><td>19.5</td><td>15.4</td><td>22.5</td><td>11.3</td><td>17.5</td></tr><tr><td>Band-weighted XGBoost</td><td>14.3</td><td>18.7</td><td>16.0</td><td>21.8</td><td>11.9</td><td>16.6</td></tr><tr><td>Random forest</td><td>14.7</td><td>20.0</td><td>15.1</td><td>21.9</td><td>12.2</td><td>18.8</td></tr></tbody></table>
<!--/T6-->

![Differences in error between HeatDraft and each comparator with 95% intervals](figures_v3/f8_paired.png)

**Figure 10.** MAE of HeatDraft (γ = 0.45) minus that of each comparator, with 95% intervals from resampling whole publications. Negative values favour HeatDraft. Filled markers have intervals that exclude zero. (a–c) All rows. (d–f) Rows with observed rejection below 20%. Additive trees use γ = 0.45.

The additive trees share the learners, their settings and the row weights with HeatDraft, so they are the closest available test of where the correction enters, although their descriptors and fitting procedure still differ (Section 4.4). Correcting parameters instead of the output gave no resolved change on new membranes and studies and cost accuracy on new molecules. The additive trees also have the lowest equal-band MAE in all three tests. Accuracy alone is therefore no argument for restricting the correction to parameters.

## 6.3 Low rejection and the ranking of membranes

All models overpredict poorly rejected solutes. Errors below 20% rejection are two to five times those above 80% (Figure 11). HeatDraft has the smallest error in this band for new membranes and new studies. On new studies it is 30.3 pp, against 33.8 for the additive trees, 38.0 for the additive network, 39.9 for XGBoost and 41.5 for random forest. The gains over the last three are resolved (Figure 10e), and the gain over the additive trees is not (3.5 pp, −1.4 to 7.9). The band holds 107 observations from 20 studies. Between 60% and 80%, random forest is more accurate than HeatDraft by 6.4 pp on new membranes and 5.5 pp on new studies.

![Error by observed rejection band for seven models in three tests](figures_v3/f9_bands.png)

**Figure 11.** MAE by band of observed rejection. The lowest value in each band is in bold. Numbers below the bands are observations. Additive trees use γ = 0.45.

A smaller error among truly low cases does not mean that a low prediction can be trusted. Figure 12a groups the same predictions by their own value. HeatDraft predicted less than 20% for 62 observations of new studies, and their mean observed rejection was 37%. XGBoost made such a prediction only 14 times, and the mean observed value was 16%. Of the 107 observations that truly lie below 20%, HeatDraft identifies 29, the additive trees 22 and XGBoost 8. HeatDraft also raises 33 false alarms, against 8 and 6. The reference model behaves like HeatDraft, with 31 correct and 28 false.

For choosing a membrane, the order of candidates matters more than the exact value. Figure 12b tests this with pairs of membranes used for one compound in one study. On new studies (1,710 pairs from 31 studies) HeatDraft orders 82% correctly, the reference model 81%, XGBoost 80% and the additive trees 79%. Of these differences only the lead of HeatDraft over the additive trees is resolved (3.5 percentage points, 1.1 to 7.7). When the membrane itself is new (1,598 pairs from 27 studies), the reference model is still correct in 82% of pairs. HeatDraft drops to 77% and the models that learn rejection or its error to between 67% and 72%. The leads of the reference model over HeatDraft (5.2 points, 1.5 to 12.7), the additive trees and XGBoost are resolved. Learning improved the values of the predictions but not the ranking of unfamiliar membranes, for which the unfitted transport model is the best guide.

![Reliability of predictions by predicted band, and share of membrane pairs ranked correctly](figures_v3/f14_reliability.png)

**Figure 12.** (a) Mean observed against mean predicted rejection on new studies, grouped by predicted band. Marker area is proportional to the number of observations. The dashed line shows agreement. (b) Share of membrane pairs ordered correctly for the same compound in the same study, for pairs whose observed rejections differ by at least 10 pp and whose pH differs by at most 0.3.

## 6.4 What each component contributes

Table 7 shows the effect of removing or changing one component at a time. "No learning" sets every coordinate to zero and leaves only the structural differences between the fitted and the reference model (Section S2).

**Table 7.** Change in MAE (pp) when one component of HeatDraft (γ = 0.45) is altered, with 95% intervals over publications. Positive values mean a larger error than the full model.

| Variant | New membranes | New studies | New molecules |
|---|---:|---:|---:|
| Full model, MAE | 13.3 | 13.6 | 12.9 |
| No learning (all coordinates zero) | +0.6 (−1.1 to +2.3) | +1.1 (+0.2 to +2.0) | +1.8 (0.0 to +3.6) |
| Membrane offsets only, no trees | +0.6 (−1.1 to +2.3) | +1.0 (+0.2 to +1.9) | +1.7 (0.0 to +3.5) |
| Trees only, no membrane offsets | +0.1 (0.0 to +0.1) | −0.1 (−0.1 to 0.0) | 0.0 (−0.1 to +0.2) |
| No support factor | +0.1 (−0.1 to +0.3) | 0.0 (−0.1 to +0.1) | −0.1 (−0.2 to 0.0) |
| Extra Trees alone | +0.9 (+0.5 to +1.4) | +0.5 (+0.1 to +0.9) | −0.2 (−0.7 to +0.2) |
| XGBoost alone | −0.2 (−0.7 to +0.2) | 0.0 (−0.4 to +0.3) | +0.8 (+0.4 to +1.2) |
| Corrected category labels | +0.2 (0.0 to +0.3) | −0.1 (−0.2 to 0.0) | −0.1 (−0.3 to 0.0) |

Without trees the error returns to that of the unfitted model. The membrane offsets and the support factor, both introduced as safeguards, have no measurable effect on these tests and could be removed. XGBoost alone is as good as the average of the two tree methods on new membranes and studies but worse on new molecules, and Extra Trees alone shows the opposite pattern.

The run with corrected labels concerns an error in the encoding of membrane material that was found after the benchmark was finished (Section S4). Correcting it changes the MAE by 0.2 pp or less in either direction.

## 6.5 What the corrections do

On new studies the learned coordinates change the prediction by 6.9 pp on average and by 2.1 pp at the median, so a minority of observations receive most of the correction. Solutes that the uncorrected model predicts above 80% are mainly shifted down, and those it predicts below 50% mainly up (Figure 13c).

Applied one at a time (Figure 13a), the largest effects come from the effective size of neutral solutes on NF membranes (1.8 pp on average), the effective size of charged organics (1.4 pp) and the partition coefficient in RO (0.6 pp). Their value on new studies differs (Figure 13b). Removing the neutral size correction raises the error by 0.3 pp and removing the partition correction by 0.2 pp. Removing the size correction for charged organics lowers it by 0.1 pp, so that correction did not transfer between studies.

![Size and value of each learned correction, and where corrections act](figures_v3/f11_learned.png)

**Figure 13.** Learned corrections on new studies. (a) Mean absolute change in predicted rejection when a coordinate is applied alone. (b) Rise in MAE when it is removed from the full set; red marks corrections that increased the error. (c) Total shift against the uncorrected prediction. The 12 largest coordinates are shown.

Pore radius alone shifts these predictions by 0.6 pp on average. In the separate model trained on the base pool of test 4, the fitted radii of 12 commercial membranes stayed within 1% of the registry. This follows from the design and is no evidence that the registry values are right. The validation step rejected every tree update to membrane coordinates in that model, so only the small membrane offsets remained.

## 6.6 Amount and mix of training data

**Fewer studies.** With a quarter of the training publications (about 12 per fold), HeatDraft has an MAE of 14.5 pp on new studies, close to the reference model at 14.7 (Figure 14a). XGBoost, random forest and the additive network are at 18.2 to 19.4 pp, worse than the unfitted transport equations. With all publications they come within 1.1 to 1.8 pp of HeatDraft. When data are scarce the benefit comes from the transport equations, and HeatDraft keeps it, probably because its corrections are limited. The additive trees were not included in this experiment, and each fraction was sampled once per fold.

**Other solute classes.** Table 8 and Figure 14b show the transfer tests. A result on one source can hinge on a few fitting decisions, so every learned model was fitted five times with different random seeds. For HeatDraft the seed changes the inner validation groups as well as the trees.

- **Ions.** Learning helped. The error fell from 23.7 pp with all coordinates at zero to 17.8 pp on average over the five fits. Random forest (14.7 pp) and the additive trees with $\gamma=0$ (15.6 pp) had lower errors, but with seven withheld studies these differences are not resolved.
- **PFAS.** Learning did not help, and it was unstable. With all coordinates at zero the error is 9.0 pp, about the same as for a constant equal to the median of the PFAS training rows (9.2 pp). The five fits ranged from 9.3 to 17.4 pp. The lowest value came from the only fit in which the inner validation rejected every PFAS-specific update. In the other four, updates that reduced the error on the validation studies raised it on the withheld ones. The other learned models had mean errors from 8.0 pp (XGBoost) to 10.6 pp and varied by about 1 pp or less between fits.
- **CECs.** No model was clearly better than a constant. Six of the 120 values are the doubtful zeros described in Section 4.2. Without them the errors of HeatDraft and the reference model fall to 13.4 and 11.6 pp.

![Error against number of training studies, and error on withheld sources with two training pools](figures_v3/f10_data.png)

**Figure 14.** (a) MAE on new studies for three amounts of training data. (b) MAE on the withheld sources after training on the base and expanded pools. Small blue dots are five HeatDraft fits that differ only in the random seed, and the dark bar is their mean. Other markers are means of five fits. Additive trees use γ = 0.45.

**Table 8.** MAE (pp) on withheld sources after training on the base pool (4,606 rows) and the expanded pool (6,921 rows). For learned models the mean of five fits with different random seeds is given, with the range in brackets. The constant is the median of the mixed-ion training rows for ions, of the PFAS training rows for PFAS and of the organic training rows for CECs.

<!--T8-->
<table class="num small"><thead><tr><th rowspan="2">Model</th><th colspan="2" class="g">Ions (353)</th><th colspan="2" class="g">PFAS (645)</th><th colspan="2" class="g">CECs (120)</th></tr><tr><th>Base</th><th>Expanded</th><th>Base</th><th>Expanded</th><th>Base</th><th>Expanded</th></tr></thead><tbody><tr><td>Constant (training median of the class)</td><td>21.1</td><td>21.1</td><td>9.2</td><td>9.2</td><td>15.6</td><td>15.6</td></tr><tr><td>Reference transport</td><td>22.2</td><td>22.2</td><td>12.1</td><td>12.1</td><td>15.4</td><td>15.4</td></tr><tr><td>HeatDraft, all coordinates zero</td><td>23.7</td><td>23.7</td><td>9.0</td><td>9.0</td><td>15.7</td><td>15.7</td></tr><tr><td><b>HeatDraft, γ = 0.45</b></td><td>17.8 (16.5–19.0)</td><td>16.2 (15.8–16.6)</td><td>12.7 (9.3–17.4)</td><td>15.1 (13.6–16.3)</td><td>16.8 (16.3–17.8)</td><td>18.1 (16.6–19.3)</td></tr><tr><td>Additive trees, γ = 0.45</td><td>17.7 (17.2–18.1)</td><td>19.0 (18.4–19.3)</td><td>10.6 (10.4–10.9)</td><td>10.9 (10.7–11.0)</td><td>16.9 (16.8–17.0)</td><td>17.6 (17.2–18.2)</td></tr><tr><td>Additive trees, γ = 0</td><td>15.6 (15.5–15.7)</td><td>17.8 (17.2–18.2)</td><td>9.5 (9.4–9.8)</td><td>10.1 (9.9–10.4)</td><td>16.2 (16.1–16.3)</td><td>16.2 (16.1–16.3)</td></tr><tr><td>Additive network</td><td>18.1 (17.0–19.6)</td><td>18.9 (18.4–19.4)</td><td>9.9 (9.3–10.4)</td><td>10.8 (10.5–11.3)</td><td>15.7 (15.3–16.1)</td><td>16.5 (16.0–17.0)</td></tr><tr><td>XGBoost</td><td>16.6 (15.5–17.4)</td><td>17.5 (17.1–18.1)</td><td>8.0 (7.8–8.2)</td><td>8.3 (7.9–8.9)</td><td>16.4 (16.3–16.6)</td><td>16.2 (15.9–16.4)</td></tr><tr><td>Band-weighted XGBoost</td><td>20.4 (19.4–21.5)</td><td>21.7 (20.7–22.5)</td><td>9.1 (8.8–9.4)</td><td>9.7 (9.5–9.8)</td><td>17.2 (16.9–17.6)</td><td>18.9 (18.4–19.2)</td></tr><tr><td>Random forest</td><td>14.7 (14.4–15.0)</td><td>15.6 (15.5–15.9)</td><td>8.5 (8.4–8.6)</td><td>9.3 (9.1–9.5)</td><td>15.5 (15.4–15.6)</td><td>15.2 (15.1–15.4)</td></tr><tr><td>Neural network</td><td>21.0 (20.4–22.4)</td><td>22.9 (21.4–24.6)</td><td>10.4 (9.9–10.9)</td><td>11.2 (10.3–11.6)</td><td>44.7 (41.8–46.6)</td><td>33.6 (29.3–36.2)</td></tr></tbody></table>
<!--/T8-->

**More data.** The added records, mostly NaCl on RO membranes and salts and dyes on loose NF, tripled the number of training rows below 20% rejection. For HeatDraft the average ion error fell from 17.8 to 16.2 pp. A bootstrap over the seven ion studies does not resolve this change (−11.0 to +5.0 pp for the first pair of fits). The average PFAS error rose from 12.7 to 15.1 pp, less than the spread between fits, and the CEC error from 16.8 to 18.1 pp. Most other models changed by less than 2 pp, more often for the worse. More data from other sources did not improve transfer in general.

## 6.7 Prediction intervals and response to operating conditions

Nominal 80% intervals covered 77% of the ion, 75% of the PFAS and 76% of the CEC observations after training on the base pool, with mean half-widths of 16 to 26 pp (Table S6). With the expanded pool the coverage was 77%, 61% and 73%. The shortfall is expected when new studies differ from those used for calibration.

The fitted model keeps the expected directions for bromoacetic acid on NF270 (Figure S3). Rejection rises with pH above the isoelectric point and falls from 94% to 7% as ionic strength grows from 1 to 200 mM. With pressure it peaks near 5 bar and falls to 25% at 40 bar. The decline comes from the film correction. At 40 bar the reference model computes a flux of about 500 L m$^{-2}$ h$^{-1}$ and $J_w/k_{\rm mt}\approx4$, so the wall concentration is many times the bulk value although the intrinsic rejection keeps rising. Such fluxes are outside normal NF operation, and predictions there are extrapolations.
