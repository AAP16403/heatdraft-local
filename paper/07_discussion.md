# 7. Discussion

## 7.1 Correcting parameters or correcting the output

The transport equations themselves brought most of the benefit on new studies. Without any fitting, the reference model had a lower error there than XGBoost and random forest, although neither difference is resolved. Four of the five models that added learning to it improved on it. This agrees with the general case for hybrid models when data are limited (von Stosch et al., 2014).

Where the learned correction enters made less difference than expected. With the same tree learners and weights, correcting 19 parameters and correcting the output gave similar errors on new studies. Correcting the output was better for new molecules. HeatDraft can only express changes that its parameters allow in fixed equations, and a regressor that sees close analogues on the same membrane has no such restriction.

The restriction also affects traceability, ranking and stability. The predictions remain solutions of the transport equations, so a correction can be traced to a parameter and its value inspected, as in Section 6.5. On new studies the order of membranes was preserved better than by the additive trees, by about 4 percentage points. The 5-point difference on new membranes is not resolved. On PFAS, HeatDraft was the least stable of all learned models. Bounds on parameters do not bound the error, because a small change in an effective radius can move a solute from excluded to admitted.

Which approach to use depends on the question. For a compound with analogues already measured on the membrane of interest, a tree model trained on those data is the better tool. For ranking unfamiliar membranes, the unfitted transport model is enough and was the most reliable. HeatDraft is preferable where a new study is to be predicted and the reason for the prediction matters.

## 7.2 Ions and PFAS

The reference model overpredicts the rejection of the withheld ions by 19 pp on average, mostly for poorly rejected ions. Its equations treat each ion as a tracer in a 1:1 electrolyte. In a real salt mixture, ions are coupled by electroneutrality, and a well-retained divalent ion can drive a monovalent one through the membrane until its rejection becomes negative (Yaroshchuk, 2008). Partial loss of the hydration shell in narrow pores also depends on the ion (Richards et al., 2012). The fitted model can imitate these effects only by changing an effective radius, charge or affinity. This is a plausible reason why random forest, which is free of the tracer assumption, had a lower error, but the present tests do not prove it.

Most PFAS are rejected above 80%, so a constant is hard to beat, and none of the 645 test rows lies below 20%. High rejection of anionic PFAS is well documented for NF (Steinle-Darling and Reinhard, 2008), and a model adds value mainly if it can identify the exceptions. The PFAS coordinates are chosen on a handful of validation studies in which almost every value is high, so a small gain there says little about new studies. Leaving these coordinates at zero is the safer setting until more low-rejection data exist. Our tests also omit censored PFAS values, reported only as above a detection-limited rejection. Models that account for them use more of the available information (Tomsovic et al., 2026).

## 7.3 How much of the error lies in the records

Laboratories that test the same compound on the same membrane sometimes disagree widely. The primary dataset contains 98 compound–membrane combinations reported by more than one publication. For carbamazepine on NF270, study means run from 6% to 87%.

The size of this effect can be estimated from observations with nearly the same recorded conditions. In 48 pairs of publications, covering 45 combinations, pH agrees within 0.1 and pressure within 10%. Half of these pairs differ by less than 1.5 pp, in some cases perhaps because the same measurement was reported twice. The rest include large differences, and the average is 9.6 pp. A model that knows only the solute, the membrane name, pH and pressure must give both members of a pair nearly the same value. Its mean absolute error over the two is then at least half their difference, or 4.8 pp on average. HeatDraft's error on the same observations is 15.2 pp (Figure 15a). About a third of the error on these observations is therefore beyond any model restricted to those four inputs. The estimate rests on few pairs and on compounds popular enough to be measured twice.

![Half the difference between studies compared with model error on the same observations, and the largest disagreements](figures_v3/f12_between.png)

**Figure 15.** (a) Cumulative distributions over 48 pairs of publications that report the same compound and membrane at nearly the same pH and pressure: half the difference between the two studies, which is the smallest possible mean error of a model that cannot tell them apart, and the mean error of HeatDraft on the same observations. (b) Study means for the largest disagreements when pH may differ by one unit and pressure by a factor of two. Each point is one publication.

Variation between coupons, unreported salinity and cross-flow, short tests with adsorbing compounds and analytical error can all contribute, and the data do not separate them. Reporting water flux, salinity, temperature, cross-flow velocity, test duration and the NaCl rejection of the coupon would allow this. All but the last are already inputs of the transport model.

## 7.4 Limitations

**Physics.** The model contains no coupled ion transport, no swelling of the pore with pH or salinity, no fouling and no recovery along a module. Passage is limited to one, so negative rejection cannot be predicted; the limit was active for one primary observation. The Donnan and dielectric terms use the average charge of a partly ionized solute, which is inaccurate near its $\mathrm{p}K_a$ and concerns about 12% of the primary rows. The Stokes radius stands in for the Born radius. The wall osmotic pressure assumes complete salt retention at the wall. Several constants are assumptions (Table 2). Pressure-induced narrowing of the pore lacks direct support.

**Inputs.** Registry properties replace coupon properties. For the primary dataset, salinity, temperature and hydrodynamics are defaults, so errors in them are absorbed by the learned coordinates. A coordinate fitted under these conditions should not be read as a membrane property.

**Evaluation.** The splits were reused during development of HeatDraft, which favours it over comparators that were not tuned. The additive tree comparison and the reliability and ranking tests were added after the benchmark was complete. Many differences were examined without correction for multiple comparisons, so single intervals that narrowly exclude zero carry little weight. Publications are matched by citation text. The bootstrap reflects which studies were sampled but not the variation from refitting. Over three fits with different seeds, the MAE of HeatDraft was 12.9 to 13.3 pp on new membranes, 13.6 to 13.9 on new studies and 12.9 to 13.1 on new molecules. This spread is smaller than most differences in Table 6 but not negligible beside them.

## 7.5 Use in practice

The tests support two uses. The first is ranking candidate membranes for a compound, where the unfitted model ordered about four of five pairs that differ by at least 10 pp correctly, for new studies and new membranes alike. The second is planning measurements. The model shows which mechanism controls a prediction. A high predicted rejection that rests on charge calls for tests across pH and salinity, and one that rests on size calls for a neutral tracer of similar radius to check the effective pore size of the coupon. Where film effects dominate, flux and mixing must match between tests.

Individual predicted values are less reliable than the ranking. The average error is about 13 pp for organic contaminants, 25 to 30 pp for those that are poorly rejected and larger still for poorly rejected ions. More than half of the predictions below 20% were wrong, so a predicted low rejection should be confirmed by measurement. The intervals of Section 6.7 are too optimistic to support a treatment guarantee, and the model does not replace a pilot test.
