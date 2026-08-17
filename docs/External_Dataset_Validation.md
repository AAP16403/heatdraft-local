# External Dataset Validation

## Scope

This validation tests the calibrated physics simulator and the bounded
situation-aware residual model against public NF/RO rejection measurements
that were not used as rows in the original model fitting workflow.

Primary new source:

- Tomsovic et al. (2026), *Mechanistic Insights into PFAS Rejection in
  Nanofiltration and Reverse Osmosis from Data-Driven Analysis*.
- DOI: https://doi.org/10.1021/acs.est.6c02287
- Source workbook: `datasets/external/PMC13173650_supplementary/es6c02287_si_002.xlsx`
- License: CC-BY 4.0.

Other inspected public sources:

- NF-10K: https://github.com/ignaczgerg/nf10k
- Jeong PFAS model archive: https://doi.org/10.5281/zenodo.13978802

The NF-10K repository contains trained models, molecule inputs, and model
predictions, but not the 9,921 measured training rows. The Jeong archive
contains notebooks that refer to `AFFF_data_final_20240308.xlsx`, but that
workbook is absent from the archive. Their predictions were therefore not
misrepresented as experimental external measurements and neither source was
scored.

## Dataset quality

The downloaded PFAS workbook contains 2,517 rows from 62 reference identifiers
and 37 PFAS labels. Four rows are exact duplicates. The paper describes 2,353
data points, leaving a 164-row difference that should be reconciled with the
authors before the workbook is treated as a canonical model-training source.

After exact deduplication:

- 306 source rows are right-censored at a detection limit.
- 28 ultrafiltration rows are outside the RO/NF simulator scope.
- 34 rows use two proprietary PFAS identifiers that could not be resolved to
  authoritative structures.
- 2,449 RO/NF rows are scoreable.
- 2,170 scoreable rows are uncensored.
- 1,423 uncensored rows have pH, zeta potential, contact angle, and pressure.
- 505 ultratrace feed concentrations fall below the simulator's declared
  numerical minimum and are explicitly clipped to that minimum.

The workbook does not report membrane pore radius. A bounded proxy maps each
membrane's log pure-water-permeance percentile into 0.20–0.35 nm for RO and
0.35–0.80 nm for NF. This is an uncertainty-bearing proxy, not a measured pore
radius. The median prediction change across the class endpoints is zero because
many PFAS predictions saturate, while the 90th percentile change is 6.01
rejection points.

PFAS structures were resolved through PubChem and checked against reported
molecular weights. The median relative discrepancy is 0%. PFBS potassium salt
is normalized to its membrane-active parent anion, producing the only
greater-than-5% formula-mass difference.

## Results

### Uncensored measurements

| Evaluation set | Rows | Physics MAE | Hybrid MAE | Physics RMSE | Hybrid RMSE | Hybrid within 20 |
|---|---:|---:|---:|---:|---:|---:|
| All scoreable | 2,170 | 10.70 | 10.58 | 17.92 | 17.03 | 85.76% |
| Complete conditions | 1,423 | 10.34 | 9.92 | 17.33 | 16.41 | 86.23% |
| Molecules unseen in training | 933 | 12.40 | 11.83 | 19.55 | 18.24 | 82.53% |

The hybrid correction improves the fully unseen-molecule MAE by 0.56 points and
reduces bias from +4.49 to +0.72 points. Across all uncensored rows, errors over
20 points fall from 343 for physics to 309 for the hybrid.

Equal-weighting the 60 references avoids allowing large papers to dominate:
macro MAE is 11.21 for physics and 11.05 for the hybrid.

### Censoring-aware result

For the 279 scoreable right-censored rows, the reported rejection is a lower
bound. A prediction at or above that bound receives zero error.

| Model | Rows | One-sided MAE | Within 20 or above limit |
|---|---:|---:|---:|
| Physics | 2,449 | 10.16 | 85.55% |
| Hybrid | 2,449 | 10.33 | 86.93% |

The hybrid improves threshold coverage but slightly worsens mean one-sided
error. Both measures should be retained.

## Where performance succeeds and fails

Best membrane set:

- RO: hybrid MAE 2.96 on 165 uncensored rows.

Weakest membrane set:

- NF: hybrid MAE 11.20 on 2,005 uncensored rows.

The main failure is low measured rejection:

| Actual rejection band | Rows | Physics MAE | Hybrid MAE | Hybrid bias |
|---|---:|---:|---:|---:|
| 0–20 | 6 | 80.57 | 76.38 | +76.38 |
| 20–40 | 25 | 61.16 | 58.15 | +58.15 |
| 40–60 | 85 | 38.26 | 34.92 | +29.77 |
| 60–80 | 239 | 22.19 | 17.54 | +9.68 |
| 80–100 | 1,815 | 6.97 | 7.65 | -5.10 |

The model systematically assumes strong PFAS rejection in conditions where
loose NF, membrane defects, charge screening, dissolved organic matter, or
concentration polarization permit substantial transmission. The current
hybrid improves the low/mid bands but slightly degrades the dominant 80–100%
band.

By PFAS chemistry, PFECA is the weakest class at hybrid MAE 14.46. PFSA performs
better at 8.61, but its hybrid correction is slightly worse than physics alone.

## Assessment

**Share with caveats.**

The model is useful for high-rejection RO and many high-rejection NF cases. It
is not reliable as a universal PFAS predictor because low-rejection behavior is
poorly represented, the pore radius is not measured, water-matrix interaction
features are absent from the production hybrid, and six of 34 resolved external
molecules overlap the original training chemistry.

The PFAS set should remain an evaluation set. Any PFAS-specific correction
should be trained with whole-reference holdouts and evaluated on papers never
used during fitting; tuning directly on this benchmark would invalidate its
external status.

## Reproducibility

Run:

```text
python benchmark_pfas_external.py
```

Outputs:

- `pfas_external_results.json`
- `pfas_external_predictions.csv`
- `datasets/external/pfas_pubchem_smiles.json`

