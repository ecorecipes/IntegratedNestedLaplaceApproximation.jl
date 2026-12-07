# 01 Latent Gaussian models and a first INLA fit

The vignette follows the first INLA example of Moraga's *Geospatial Health
Data* (2019, chapter 4) and the introduction to INLA of Gómez-Rubio's
*Bayesian Inference with INLA* (2020, chapter 2). No text, figures or code
are copied from either book, whose online texts are CC BY-NC-ND 4.0.

## Data

| File | Source | Licence |
|:--|:--|:--|
| `surg.csv` | R-INLA's `Surg`: the number of operations (`n`) and of deaths (`r`) in cardiac surgery on babies at 12 hospitals (`hospital`, A to L), the "Surgical" example of the WinBUGS/OpenBUGS examples, volume I | MIT (R-INLA) |

`surg.csv` is written by `Rscript export_data.R 01_inla_basics`. R-INLA is
MIT-licensed; the data themselves come from the BUGS examples, which state
no terms of their own, so the risk in redistributing them under R-INLA's
licence is low.

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fit with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.
