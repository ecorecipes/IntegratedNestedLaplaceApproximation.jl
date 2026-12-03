# 10_brinla_glmm: linear and generalised linear mixed models

Ported from the mixed-model chapters of Faraway, J., Wang, X. and Yue, Y.
(2018), *Bayesian Regression Modeling with INLA*, Chapman & Hall/CRC
(ISBN 9781498727259), and their script
[`glmm.R`](https://julianfaraway.github.io/brinla/scripts/glmm.R).

| Model | R-INLA |
|---|---|
| Gaussian, one iid random effect, PC prior | `nitrogen ~ 1 + f(site, model = "iid", hyper = list(prec = list(prior = "pc.prec", param = c(U, 0.01))))` |
| Gaussian, correlated random intercepts and slopes, prediction for a new subject | `piat ~ cagegrp + f(numid, model = "iid2d", n = 2 * nid) + f(slopeid, cagegrp, copy = "numid")`, `control.predictor = list(compute = TRUE)` |
| Poisson, iid random effect, CPO | `live ~ sconc * brood + f(id, model = "iid")`, `family = "poisson"` |
| Binomial, AR(1) replicated per subject | `resp ~ agef + smoke + f(obst, model = "ar1", replicate = repl)`, `family = "binomial"` |

The book also fits the reading data with random intercepts alone, which
is left out: with R-INLA's default log-gamma(1, 5e-5) prior for their
precision, R-INLA's optimiser stops at a spurious mode (log precision
about 9.9, the mode of the prior) from the default initial value 4.

## Data

`data.R` makes the data frames that the R companion uses and writes them
to CSV files for the Julia vignette, with doubles to 17 significant digits
so that Julia reads exactly the same numbers (R's own reader is not
correctly rounded, so the companion does not read the CSV files). The R
companion runs it when rendered.

| File | Dataset | Source | Licence | Checked in |
|---|---|---|---|---|
| `reeds.csv` | brinla `reeds` | Nitrogen content of reeds at three sites in Fowlmere, Cambridgeshire (Hawkins, *Biomeasurement*) | brinla: GPL-2 (`DESCRIPTION`) / GPL-3.0 (repository) | no |
| `reading.csv` | brinla `reading` | Reading (PIAT) scores of 89 children at three ages (Singer and Willett, *Applied Longitudinal Data Analysis*); with the centred age added | as above | no |
| `ohio.csv` | brinla `ohio` | Wheeze status of 537 children of the Six Cities study (Fitzmaurice and Laird, 1993, *Biometrika* 80, 141–151); with the visit and child indices added | as above | no |
| `nitrofen.csv` | boot `nitrofen` | Live offspring of 50 water fleas in three broods at five nitrofen concentrations (Bailer and Oris, 1994; Davison and Hinkley, 1997, *Bootstrap Methods and Their Application*), in long form with the scaled concentration added | boot: "Unlimited" | yes |

The brinla data are downloaded from <https://github.com/julianfaraway/brinla>
at commit `80c4ea33c4319f194d9212e8b9dfde34396be662`. boot is distributed
with R.
