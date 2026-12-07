# 02 Bayesian linear regression

The vignette follows the linear regression chapter of Wang, Yue and
Faraway's *Bayesian Regression Modeling with INLA* (2018, ch. 3) and its
script [`blr.R`](https://julianfaraway.github.io/brinla/scripts/blr.R),
and Gómez-Rubio's *Bayesian Inference with INLA* (2020, §2.3.1). No text,
figures or code are copied from these sources: the online text of
Gómez-Rubio's book is CC BY-NC-ND 4.0, and the first book's package,
brinla, is GPL.

## Data

`data.R` downloads the data from the book's repository, at a fixed
commit, makes the data frames that the R vignette uses, and writes them
to CSV files for the Julia vignette, with doubles to 17 significant
digits so that Julia reads exactly the same numbers (R's own reader is
not correctly rounded, so the R vignette does not read the CSV files).
The R vignette runs it when rendered, so render the R vignette first.

| File | Dataset | Source | Licence | Checked in |
|:--|:--|:--|:--|:--|
| `usair.csv` | brinla `usair` | SO2 concentrations, climate and industry of 41 US cities (Sokal and Rohlf, 1981, *Biometry*; Hand et al., 1994, *A Handbook of Small Data Sets*) | brinla: GPL | no |
| `nzunemploy.csv` | brinla `nzunemploy` | quarterly unemployment rates of youths (15–19) and adults in New Zealand, 1986–2011, and the minimum wage policy; with a time index and the centred adult rate added | brinla: GPL | no |

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.
