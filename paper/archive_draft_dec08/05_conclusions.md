# 5. Conclusions

Early global and zonal fits showed that a gain on one evaluation split could coexist with poorer cross-study transfer or large shifts in fitted pore radius. The final design uses the transport calculation to constrain where and how learned corrections enter. Bounded parameter learning improved performance over the reference transport calculation on all three grouped trace-organic splits. Against the comparison regressors, its advantage was clearest on held-out membrane and study groups and in the lowest rejection band. XGBoost led on overall error when molecular connectivity was held out. The comparison depends on the intended use of the model and on the weight placed on low-rejection observations.

Expanding the aqueous training pool improved transfer to held-out ion studies and worsened transfer to the PFAS and external-study holdouts. Random forest retained lower overall ion error after expansion. Empirical prediction-interval coverage was below nominal on all three holdouts for both training pools. The results support evaluating training additions by target class and reporting coverage and rejection-band performance alongside aggregate error. The physical decomposition can guide which membrane–solute combinations to test and which operating variables to measure. Independent study validation with measured feed chemistry, hydrodynamics and coupon properties is needed to establish which closure adjustments transfer across laboratories.

# Data and code availability

Public data sources are linked in the reference list. The primary compilation, loaders, fit and evaluation scripts, and summary metrics are identified in the Supporting Information. A citable archive for the study-specific dataset and code has yet to be established.
