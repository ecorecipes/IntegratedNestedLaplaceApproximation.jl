# 20_survival: AFT, stratified Cox and mixture cure models

A subset of the models of Alvares, D., van Niekerk, J., Krainski, E. T.,
Rue, H. and Rustand, D. (2024), "Bayesian survival analysis with INLA",
*Statistics in Medicine* 43(20), 3975–4010, doi:10.1002/sim.10160, and
their script <https://github.com/DenisRustand/Bayes-surv-INLA>, which
fits them with INLAjoint. Here they are direct `inla()` calls, with
INLAjoint's default priors where R-INLA's differ (fixed effects, including
the intercept, N(0, 100); a PC prior P(σ > 0.5) = 0.01 for the baseline
random walk; N(0, 100) for the cure coefficients). The script has no
licence; only the models are taken from it.

| Model | R-INLA |
|---|---|
| Weibull AFT (Gumbel errors), right-censored | `inla.surv(time, delta) ~ stage + age_std + diagyr_std`, `family = "weibullsurv"`, `control.family = list(variant = 1)` |
| Log-normal AFT | `family = "lognormalsurv"` |
| Cox model with a baseline hazard per stratum | `inla.surv(time, delta) ~ stage + age_std + diagyr_std`, `family = "coxph"`, `control.hazard = list(model = "rw1", n.intervals = 15, scale.model = TRUE, strata.name = "stratum", hyper = ...)` |
| Weibull mixture cure model | `inla.surv(Time, Status, cure = cbind(1, TRT)) ~ TRT`, `family = "weibullsurv"`, `control.family = list(hyper = list(beta1 = ..., beta2 = ...))` |

The script's other models (competing risks, multi-state, frailty, joint
longitudinal and survival models) are left out; vignette 04 has a frailty.

## Data

`data.R` makes the data frames that the R companion uses and writes them
to CSV files for the Julia vignette, with doubles to 17 significant digits
so that Julia reads exactly the same numbers (R's own reader is not
correctly rounded, so the companion does not read the CSV files). The R
companion runs it when rendered. Neither dataset may be redistributed under the MIT
licence, so both are downloaded at fixed versions and not checked in
(`.gitignore`).

| File | Dataset | Source | Licence |
|---|---|---|---|
| `larynx.csv` | brinla `larynx`, from <https://github.com/julianfaraway/brinla> at commit `80c4ea33c4319f194d9212e8b9dfde34396be662` (also KMsurv's `larynx`) | Survival of 90 men with cancer of the larynx (Kardaun, 1983, *Statistica Neerlandica* 37, 103–125; Klein and Moeschberger, *Survival Analysis*); with the age and year of diagnosis standardised | GPL-2 (`DESCRIPTION`) / GPL-3.0 (repository) |
| `bmt.csv` | smcure 2.2 `bmt`, from the CRAN mirror <https://github.com/cran/smcure> | Survival of 91 patients with refractory acute lymphoblastic leukaemia after allogeneic or autologous bone marrow transplants (Kersey et al., 1987, *New England Journal of Medicine* 317, 461–467) | GPL-2 |
