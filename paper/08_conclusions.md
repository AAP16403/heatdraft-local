# 8. Conclusions

This work asked when correcting the parameters of a transport model predicts solute rejection better than learning rejection directly, and what limits both.

1. **Transport calculation.** With literature and registry values alone, the nine-stage model predicted 1,501 observations of organic contaminants with an MAE of 14.7 pp, against 18 to 19 pp for a constant. Making the pores nearly uniform raised the error to 16.2 pp, so the spread of pore sizes has to be part of the model.
2. **Learning restricted to parameters.** Nineteen bounded coordinates, fitted to targets derived from the solver's sensitivities, lowered the error by 1.1 pp on new studies and 1.8 pp on new molecules. On new membranes the reduction of 0.7 pp was within its uncertainty. The largest corrections were to effective solute size.
3. **Comparison on unseen cases.** HeatDraft had the lowest average error on new studies (13.6 pp) and new membranes (13.3 pp), but its lead over the best alternatives was not resolved. The same tree learners applied to the output did as well on new studies and better on new molecules. Below 20% rejection HeatDraft had the smallest error for new membranes and new studies, at the cost of more false low predictions. It ordered 82% of membrane pairs correctly on new studies. For new membranes the unfitted model ranked best, with 82% against 77%.
4. **Limits.** Where two studies report the same compound and membrane at nearly the same pH and pressure, about a third of the model's error on those observations could not be removed by any model using those inputs. Adding 2,315 observations from other sources gave no resolved improvement. Parameter learning lowered the error for ions but not for PFAS, where results changed strongly between refits.

The transport equations carry most of the predictive value when the study or membrane is new. Learning parameters inside them keeps predictions traceable and does not make them generally more accurate than correcting the output. For new molecules on familiar membranes, direct learning is the better choice.

Two pieces of further work are most needed. One is a prospective test on measurements made after the model is fixed, with flux, salinity and NaCl rejection recorded for every coupon. The other is to replace the tracer treatment of ions with a coupled multicomponent solution in the same framework and to see how much of the ion error it removes.

# Data and code availability

Public data sources are linked in the references. The primary compilation, the model code and the scripts for all tests, tables and figures are in the project folder (Section S7). Row-level predictions are stored with the runs and are not part of the version-controlled repository. A citable archive has not yet been deposited.
