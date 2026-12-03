# 09_brinla_regression: Bayesian linear regression

Ported from the linear regression chapter of Faraway, J., Wang, X. and
Yue, Y. (2018), *Bayesian Regression Modeling with INLA*, Chapman &
Hall/CRC (ISBN 9781498727259), and its script
[`blr.R`](https://julianfaraway.github.io/brinla/scripts/blr.R).

| Model | R-INLA |
|---|---|
| Gaussian linear regression with default priors, predictions for three new cities (missing responses), DIC, WAIC, CPO/PIT | `inla(SO2 ~ negtemp + manuf + wind + precip + days, control.predictor = list(compute = TRUE, link = 1))` |
| The same with informative priors | `control.fixed = list(mean.intercept = 100, prec.intercept = 0.01, mean = list(negtemp = 2, wind = -3, default = 0), prec = 1)`, `control.family = list(hyper = list(prec = list(prior = "gaussian", param = c(0, 1))))` |
| Student-t errors | `family = "T"` |
| AR(1) errors, Gaussian precision fixed | `youth ~ centeredadult * policy + f(time, model = "ar1")`, `control.family = list(hyper = list(prec = list(initial = 8, fixed = TRUE)))` (the book has 15, see the vignette) |

## Data

`data.R` makes the data frames that the R companion uses and writes them
to CSV files for the Julia vignette, with doubles to 17 significant digits
so that Julia reads exactly the same numbers (R's own reader is not
correctly rounded, so the companion does not read the CSV files). The R
companion runs it when rendered. The data come from brinla, the book's R package
(<https://github.com/julianfaraway/brinla>), whose `DESCRIPTION` declares
GPL-2 and whose repository declares GPL-3.0. Neither allows them to be
redistributed under the MIT licence, so they are downloaded from the
repository at commit `80c4ea33c4319f194d9212e8b9dfde34396be662` and not
checked in (`.gitignore`).

| File | brinla dataset | Source |
|---|---|---|
| `usair.csv` | `usair` | SO2 concentrations, climate and industry of 41 US cities: Sokal and Rohlf (1981), *Biometry*; Hand et al. (1994), *A Handbook of Small Data Sets* |
| `nzunemploy.csv` | `nzunemploy` | Quarterly unemployment rates of youths (15–19) and adults in New Zealand, 1986–2011, and the minimum wage policy; with a time index and the centred adult rate added |
