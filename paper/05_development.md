# 5. How the design was reached

The final model is the last of a series, and each of its restrictions answers a failure of an earlier one. Section S10 documents the stages with their evidence. Three findings shaped the design.

**An additive correction can hide a failed physical model.** In the first transport engine one steric factor multiplied every path through the membrane, and it predicted nearly 100% rejection for most solutes. A regression model added to its output brought the error on new molecules from 29.3 to 12.8 pp, so the combination seemed to work although the physics contributed almost nothing. On PFAS the same hybrid was worse than a constant (10.6 against 8.9 pp). The present model combines routes as parallel passages. It also restricts learning to parameters, which exposes this kind of failure because a saturated solver has zero sensitivity.

**Learned parameters need limits.** After the transport equations had been rebuilt, they stayed fixed while the learned part changed (Figure 9). A global refit of the parameters was worse than no fit in all three tests. Neural networks that set the parameters gave mixed results. A single network and the version with band weights were worse than no fit on new studies, while separate networks by solute class and an ensemble were better in all three tests. The band-weighted version reduced the effective pore radius of NF270 from 0.42 to 0.22 nm and raised the error on withheld ion studies from 19.1 to 28.3 pp, because errors that belonged to the ions had been assigned to the membrane. This led to the low allowance on pore radius, the separate groups for ions and PFAS, and the exclusion of solute descriptors from membrane coordinates.

**Rescaling the output afterwards did not transfer.** A separate correction of the predicted rejection for each solute class lowered the error on withheld ions from 29.0 to 25.9 pp but raised it on new studies from 14.8 to 15.9 pp and on new membranes from 13.8 to 14.7 pp. The final model has no such step.

![Error on three held-out tests across development stages](figures_v3/f13_development.png)

**Figure 9.** MAE on the primary dataset for successive versions of the learned part, with the same test folds. The first six versions were run before the corrections described in Section 4.5, which change the unfitted model by 0.1 to 0.2 pp. Several choices changed between versions, so the differences do not isolate single causes. Bars on the last version show the range of five fits.
