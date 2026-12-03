# 11_brinla_gp: Gaussian process regression with SPDE models

Ported from the Gaussian process regression chapter of Faraway, J., Wang,
X. and Yue, Y. (2018), *Bayesian Regression Modeling with INLA*, Chapman &
Hall/CRC (ISBN 9781498727259), and its script
[`gpr.R`](https://julianfaraway.github.io/brinla/scripts/gpr.R). The
book's `inla.mesh.1d` and `inla.spde.make.A` are fmesher's `fm_mesh_1d`
and `fm_basis`.

| Model | R-INLA |
|---|---|
| Gaussian, Matérn field on a 1-D quadratic B-spline mesh, `B.tau`/`B.kappa` parameterisation, stack | `inla.spde2.matern(mesh, alpha = 2, B.tau = cbind(log(tau0), 1, 0), B.kappa = cbind(log(kappa0), 0, 1), theta.prior.prec = 1e-4)`, `y ~ -1 + f(field, model = spde)`, `control.predictor = list(A = inla.stack.A(stack))` |
| The same with PC priors | `inla.spde2.pcmatern(mesh, alpha = 2, prior.range = c(5, 0.05), prior.sigma = c(2, 0.05))` |
| Interpolation of six points, fixed noise precision, prediction stack | `inla.stack(stack_est, stack_pred)`, `control.family = list(hyper = list(prec = list(initial = 12, fixed = TRUE)))` |
| Weibull survival with a Matérn field of age | `inla.surv(time, delta) ~ -1 + f(field, model = spde_age)`, `family = "weibullsurv"` |

The book's non-stationary example (B-spline bases for `B.tau` and
`B.kappa` from `inla.mesh.basis`) is left out. In the book's interpolation
call, `control.family(hyper = ...)` is passed without a name, so it lands
in `inla()`'s `contrasts` argument and the intended fixed noise precision
(given as `initial = 1e8`, on the log scale) is not applied; here the log
precision is fixed at 12.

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
checked in (`.gitignore`). The six interpolated points are in the
vignettes.

| File | brinla dataset | Source |
|---|---|---|
| `fossil.csv` | `fossil` | Strontium isotope ratios of 106 mid-Cretaceous fossil shells (Bralower et al., 1997, *GSA Bulletin* 109, 1421–1442); with `y = 100 (sr - 0.7)` added |
| `larynx.csv` | `larynx` | Survival of 90 men with cancer of the larynx (Kardaun, 1983, *Statistica Neerlandica* 37, 103–125; Klein and Moeschberger, *Survival Analysis*) |
