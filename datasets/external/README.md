# External Dataset Provenance

Downloaded 2026-07-28.

## Tomsovic PFAS NF/RO corpus

- Article: https://pmc.ncbi.nlm.nih.gov/articles/PMC13173650/
- DOI: https://doi.org/10.1021/acs.est.6c02287
- License: CC-BY 4.0
- Download API:
  `https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13173650/supplementaryFiles`
- Archive: `PMC13173650_supplementary.zip`
- Source workbook:
  `PMC13173650_supplementary/es6c02287_si_002.xlsx`
- Workbook SHA-256:
  `ECD4349B334D6DFAD4E3A076481E0345A59D71ED7D2523D0EB4A4082E8095A3A`
- Archive SHA-256:
  `18F94DFDE8C8657E63C220A2B9D9622B30CAB84C2510BCFCE71E558034AFB264`

This is the source used by `heatdraft.data.loaders.load_pfas_external_dataset`.

## Nature paper.xlsx (Primary Internal Organic TrOC Corpus)

- Local path: `data/Nature paper.xlsx`
- Size: `615,207` bytes (`1,501` rows)
- Workbook SHA-256:
  `26366F0ADF578018C3794B77F14F06C3CF2B36BB2B1F41A740444133856DA749`
- Loader: `heatdraft.data.loaders.load_nature_dataset` (with verified SMILES repair & SI harmonization provenance).

## NF-10K

- Article: https://doi.org/10.1038/s41560-024-01668-7
- Repository: https://github.com/ignaczgerg/nf10k
- Local commit: `07f8c3e9fc8f925bfc1867d5a4ab6c748e180005`
- Repository license: MIT

The repository contains trained models, molecule inputs, and predictions. It
does not contain the 9,921 measured NF-10K training rows, so it is retained for
provenance and not scored as an experimental benchmark.

## Jeong PFAS model archive

- DOI: https://doi.org/10.5281/zenodo.13978802
- License: CC-BY 4.0
- Archive: `PFAS_XGB_transformer_zenodo.zip`
- Archive SHA-256:
  `4E49B97B89815C1AA959CAB0EA945ACEC847BD446BB1BA5D16578DBCF80F4F5D`

The archive contains two notebooks that reference
`AFFF_data_final_20240308.xlsx`, but that workbook is absent. It is therefore
not scored.
