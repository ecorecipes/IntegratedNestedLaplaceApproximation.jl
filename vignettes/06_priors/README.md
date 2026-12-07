# 06 Choosing priors

The vignette follows the mixed models chapter of Wang, Yue and Faraway's
*Bayesian Regression Modeling with INLA* (2018, ch. 5) and its script
[`glmm.R`](https://julianfaraway.github.io/brinla/scripts/glmm.R),
Faraway's example "Define your own prior with INLA" on the same data, the
chapter on priors of Gómez-Rubio's *Bayesian Inference with INLA* (2020,
§5.2–5.4), Bakka's "An explanation of PC priors", and Krainski et al.'s
*Advanced Spatial Modeling with Stochastic Partial Differential Equations
Using R and INLA* (2019, §1.6.5). No text, figures or code are copied
from these sources: the books' online texts are CC BY-NC-ND 4.0, and the
book's package, brinla, is GPL.

## Data

`data.R` downloads the data from the book's repository, at a fixed
commit, makes the data frame that the R vignette uses, and writes it to a
CSV file for the Julia vignette, with doubles to 17 significant digits so
that Julia reads exactly the same numbers (R's own reader is not
correctly rounded, so the R vignette does not read the CSV file). The R
vignette runs it when rendered, so render the R vignette first.

| File | Dataset | Source | Licence | Checked in |
|:--|:--|:--|:--|:--|
| `reeds.csv` | brinla `reeds` | nitrogen content (%) of five reeds at each of three sites in Fowlmere, Cambridgeshire (Hawkins, *Biomeasurement*) | brinla: GPL | no |

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.
