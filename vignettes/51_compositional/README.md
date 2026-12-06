# 51_compositional: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `compositions.csv` | 1000 compositions of three parts (`y1`, `y2`, `y3`, to six decimals) with a covariate `x`, from the logistic-normal distribution with Dirichlet covariance: additive log-ratios log(y1/y3) and log(y2/y3) normal with means −1 + 3x and −1 + 5x, variances 0.6 and 0.5 and covariance 0.1 | simulated by `../generate_data.jl` (MIT), after the design of Martínez-Minaya's R-INLA vignette "Fitting CoDa using the logistic Gaussian distribution with Dirichlet covariance structure" |

`R/results_official.json` and `R/results_fixes.json` are written by the R
vignette: the summaries of its fits with R-INLA's official and forked
builds, which the Julia vignette's comparison reads.

The analysis follows Martínez-Minaya's R-INLA vignette (MIT, in R-INLA's
repository) and Martínez-Minaya and Rue (2024); no text or code is copied
from them.
