# Frailty models and recurrent events with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The covariates and the frailty](#the-covariates-and-the-frailty)
  - [The patients’ frailties](#the-patients-frailties)
- [A Cox model with a frailty](#a-cox-model-with-a-frailty)
- [Recurrent events](#recurrent-events)
- [Gamma frailty](#gamma-frailty)
- [A joint frailty model](#a-joint-frailty-model)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Survival times are often grouped: the infections of one patient, the
readmissions of another. Times in a group share risks that the
covariates do not record, so they are not independent. A **frailty** is
a random effect of the group on the hazard, which multiplies it by
$e^{v_i}$ (McGilchrist and Aisbett 1991):

$$h_{ij}(t) = h_0(t)\, \exp(\eta_{ij} + v_i),$$

for event $j$ of group $i$. A Gaussian $v_i \sim N(0, \sigma^2)$ makes
the frailty $e^{v_i}$ log-normal, and the model a latent Gaussian model;
a gamma frailty, the classical choice, can be had through a second
likelihood that gives $v_i$ a log-gamma density. When a terminal event,
such as death, ends the recurrent events, a **joint frailty model**
shares the frailty between the two hazards, scaled in the second by
$\gamma$ (Liu et al. 2004):

$$r_{ij}(t) = r_0(t)\, \exp(\mathbf{x}_i^\top \boldsymbol\beta + v_i), \qquad
\lambda_i(t) = \lambda_0(t)\, \exp(\mathbf{x}_i^\top \boldsymbol\alpha + \gamma v_i),$$

so that $\gamma > 0$ when the patients readmitted more often also die
sooner.

| Term | Meaning |
|:---|:---|
| $h_{ij}$, $h_0$ | the hazard of event $j$ of group $i$, and the baseline hazard |
| $v_i$, $\sigma$ | the log frailty of group $i$, and its standard deviation |
| $r_{ij}$, $\lambda_i$ | the hazards of readmission and of death in the joint model |
| $\boldsymbol\beta$, $\boldsymbol\alpha$ | their coefficients |
| $\gamma$ | the scale of the frailty in the hazard of death |

The vignette follows the frailty models of Rustand et al. (2026, secs
2.10–2.11) and Alvares et al. (2024), the kidney infection example of
Wang et al. (2018, ch. 6), and Gómez-Rubio (2020, sec. 10.6). The kidney
data are R-INLA’s; the readmission data come from the R package
frailtypack (Rondeau et al. 2012). The models are fitted with integrated
nested Laplace approximations (INLA, Rue et al. 2009) in R-INLA (Rue et
al. 2017, 2026; van Niekerk et al. 2023) and R (R Core Team 2026), with
figures drawn by ggplot2 (Wickham 2016). The [Julia
vignette](../38_frailty_recurrent.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(ggplot2)
```

R-INLA runs on one thread, with the TAUCS sparse solver and without its
internal online optimisations, which makes its results reproducible: by
default it runs in parallel and tunes some of its routines by timing
them, so the last digits of its results vary from run to run. A tuning
step at start-up is timed even so; rarely, it changes the last digits of
a fit with many likelihood terms. TAUCS also avoids R-INLA’s default
solver, sTiles, whose evaluation licence has expired.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

`export_data.R` writes R-INLA’s `Kidney` data to a CSV file, which both
vignettes read:

``` r
kidney <- read.csv("../kidney.csv")
head(kidney)
```

      time event age sex disease dis1 dis2 dis3 ID
    1    8     1  28   0       1    1    0    0  1
    2   16     1  28   0       1    1    0    0  1
    3   23     1  48   1       2    0    1    0  2
    4   13     0  48   1       2    0    1    0  2
    5   22     1  32   0       1    1    0    0  3
    6   28     1  32   0       1    1    0    0  3

The 38 patients of McGilchrist and Aisbett (1991) used portable dialysis
equipment. `time` is the time from the insertion of a catheter to an
infection at its site (`event` = 1), or to its removal for another
reason (`event` = 0), in days; each patient has two such times. The
covariates are `age`, `sex` (1 for women) and the kind of kidney
`disease`, one of four, whose first three kinds the indicators `dis1`,
`dis2` and `dis3` mark.

``` r
c(patients = length(unique(kidney$ID)), times = nrow(kidney), infections = sum(kidney$event))
```

      patients      times infections 
            38         76         58 

## The model

The hazard of infection $j$ of patient $i$ is that of a Weibull
proportional hazards model,

$$h_{ij}(t) = \alpha t^{\alpha - 1} \exp(\beta_0 + \beta_{\text{age}}\, \text{age}_i +
\beta_{\text{sex}}\, \text{sex}_i + \beta_{\text{disease}_i} + v_i),$$

with a frailty $v_i$ of the patient, an `iid` effect. Its precision
$1/\sigma^2$ has a penalised complexity (PC) prior (Simpson et al.
2017), $P(\sigma > 1) = 0.01$, which INLAjoint’s authors suggest in
place of its default inverse gamma prior on the variance (Rustand et al.
2026, sec. 2.12). The Weibull shape has R-INLA’s default PC prior, and
the fixed effects R-INLA’s default priors: flat for the intercept, and
$N(0, 1000)$ for the others.

``` r
pc_frailty <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
formula0 <- inla.surv(time, event) ~ age + sex + dis1 + dis2 + dis3
formula <- update(formula0, . ~ . + f(ID, model = "iid", hyper = pc_frailty))
```

## Fitting the model

The model is fitted with and without the frailty:

``` r
compute <- list(dic = TRUE, waic = TRUE)
fit_weibull <- inla(formula, family = "weibullsurv", data = kidney, control.compute = compute)
fit_independent <- inla(formula0, family = "weibullsurv", data = kidney, control.compute = compute)
```

## Results

### The covariates and the frailty

``` r
fit_weibull$summary.fixed[, 1:5]
```

                        mean         sd  0.025quant     0.5quant  0.975quant
    (Intercept) -5.180493527 0.91279692 -7.00499222 -5.169777479 -3.41762310
    age          0.002679216 0.01235875 -0.02157036  0.002664456  0.02701581
    sex         -1.686708962 0.39078325 -2.47283043 -1.680553689 -0.93706704
    dis1         1.232874976 0.68040361 -0.13218887  1.242066099  2.54442904
    dis2         1.307363832 0.62801008  0.04719695  1.315745592  2.51934224
    dis3         1.769716736 0.64824073  0.48006945  1.775066856  3.02841367

The coefficients are log hazard ratios. Women’s hazard of infection is
about a fifth of men’s, $e^{-1.69} = 0.18$, with a 95% credible interval
from 0.08 to 0.39; age makes no difference, and the hazard is higher
with the first three kinds of disease than with the fourth, which only
four patients had, with wide intervals. Without the frailty the effect
of sex is a little weaker, as a model that leaves out shared risks makes
hazard ratios closer to 1:

``` r
data.frame(frailty = fit_weibull$summary.fixed[, "mean"], independent = fit_independent$summary.fixed[, "mean"],
           row.names = rownames(fit_weibull$summary.fixed))
```

                     frailty  independent
    (Intercept) -5.180493527 -5.204863922
    age          0.002679216  0.002391803
    sex         -1.686708962 -1.613877700
    dis1         1.232874976  1.387026375
    dis2         1.307363832  1.420683976
    dis3         1.769716736  1.903167616

``` r
fit_weibull$summary.hyperpar[, 1:5]
```

                                         mean         sd 0.025quant 0.5quant
    alpha parameter for weibullsurv  1.047861  0.1453586  0.7976296 1.035702
    Precision for ID                24.171766 75.1590487  0.3877350 7.385033
                                    0.975quant
    alpha parameter for weibullsurv   1.368847
    Precision for ID                153.348584

The posterior of the standard deviation of the log frailty, $\sigma$,
follows from that of the log precision $\theta = \log(1/\sigma^2)$, as
$\sigma = e^{-\theta/2}$:

``` r
sigma <- inla.tmarginal(function(theta) exp(-theta / 2), fit_weibull$internal.marginals.hyperpar[["Log precision for ID"]])
unlist(inla.zmarginal(sigma, silent = TRUE)[c("mean", "sd", "quant0.025", "quant0.5", "quant0.975")])
```

          mean         sd quant0.025   quant0.5 quant0.975 
    0.48467135 0.40740518 0.08077493 0.36739572 1.58534960 

Its posterior is wide, from 0.08 to 1.6: two times for each of 38
patients say little about how much their frailties vary.

### The patients’ frailties

``` r
frailties <- fit_weibull$summary.random$ID
frailties$rank <- rank(frailties$mean, ties.method = "first")
ggplot(frailties, aes(rank, mean)) +
    geom_hline(yintercept = 0, linetype = "dashed", colour = "grey50") +
    geom_pointrange(aes(ymin = `0.025quant`, ymax = `0.975quant`), size = 0.2) +
    labs(x = "patient, in order of the posterior mean", y = "log frailty") +
    theme_minimal()
```

<div id="fig-frailties">

![](38_frailty_recurrent_files/figure-commonmark/fig-frailties-1.svg)

Figure 1: Posterior means and 95% credible intervals of the patients’
log frailties, $v_i$, in increasing order.

</div>

The patients’ frailties are shrunk towards 0, and all their credible
intervals contain it: no patient stands out.

## A Cox model with a frailty

The frailty enters a Cox model in the same way. The baseline is a step
function on 15 intervals, whose log is a first-order random walk with
the PC prior of Rustand et al. (2026, sec. 2.12),
$P(\sigma_b > 0.5) = 0.01$:

``` r
hazard <- list(model = "rw1", n.intervals = 15, hyper = list(prec = list(prior = "pc.prec", param = c(0.5, 0.01))))
fit_cox <- inla(formula, family = "coxph", data = kidney, control.hazard = hazard, control.compute = compute)
fit_cox$summary.fixed[, 1:5]
```

                        mean         sd  0.025quant    0.5quant  0.975quant
    (Intercept) -4.899676882 0.83757586 -6.47395359 -4.92593597 -3.17016482
    age          0.002993013 0.01251826 -0.02159212  0.00298217  0.02764116
    sex         -1.605578435 0.38402249 -2.36904274 -1.60273141 -0.85914992
    dis1         1.197903309 0.68515494 -0.18515080  1.20982740  2.51161126
    dis2         1.298810072 0.63512439  0.02039519  1.30830935  2.52225547
    dis3         1.718528365 0.65110816  0.41321187  1.72710311  2.97462154

``` r
fit_cox$summary.hyperpar[, 1:5]
```

                                        mean          sd 0.025quant   0.5quant
    Precision for ID                123.7812    775.2918   1.725064   17.91287
    Precision for baseline.hazard 13120.5625 116079.6516  53.799202 1255.24032
                                  0.975quant
    Precision for ID                839.4189
    Precision for baseline.hazard 86442.8730

The Cox model gives about the same effect of sex, and a smaller frailty,
whose standard deviation is about 0.24 at the posterior median of its
precision. The precision of the baseline’s random walk is large: the
baseline hazard is nearly constant, as the Weibull shape, close to 1,
says too.

## Recurrent events

The readmission data follow 403 patients operated on for colorectal
cancer at a hospital in Barcelona, from their surgery to their death or
the end of the study, and record each readmission to hospital (González
et al. 2005). They are distributed with frailtypack under the GNU
General Public License, so they are not part of this repository: this
vignette reads them from frailtypack’s repository on CRAN’s GitHub
mirror, at a fixed commit (version 3.8.2), and writes the CSV file that
the Julia vignette reads (render this vignette first).

``` r
frailtypack <- "https://raw.githubusercontent.com/cran/frailtypack/9748ae2fc38984e5fa6d028611a624785637b21d"
connection <- url(paste0(frailtypack, "/data/readmission.rda"), "rb")
compressed <- readBin(connection, "raw", 1e7)
close(connection)
packaged <- new.env()
load(rawConnection(memDecompress(compressed, "unknown")), envir = packaged)
readmission <- packaged$readmission
readmission[] <- lapply(readmission, function(v) if (is.factor(v)) as.character(v) else v)
write.csv(readmission, "../readmission.csv", row.names = FALSE, quote = FALSE)
head(readmission)
```

      id enum t.start t.stop time event      chemo    sex dukes charlson death
    1  1    1       0     24   24     1    Treated Female     D        3     0
    2  1    2      24    457  433     1    Treated Female     D        0     0
    3  1    3     457   1037  580     0    Treated Female     D        0     0
    4  2    1       0    489  489     1 NonTreated   Male     C        0     0
    5  2    2     489   1182  693     0 NonTreated   Male     C        0     0
    6  3    1       0     15   15     1 NonTreated   Male     C        3     0

Each row is a stretch of a patient’s follow-up: `time` days from the
surgery or the previous readmission, `t.start` and `t.stop` the days at
its ends, `event` 1 if it ended in a readmission, and `death` 1 on the
last row of a patient who died. The covariates are `sex`, chemotherapy
`chemo`, and the cancer’s Dukes stage `dukes` (A–B, C or D); the
Charlson comorbidity index `charlson` changes with time, and is left out
here.

``` r
c(patients = length(unique(readmission$id)), readmissions = sum(readmission$event),
  deaths = sum(readmission$death))
```

        patients readmissions       deaths 
             403          458          109 

The times between readmissions, the **gap times**, in years, are the
responses of a Weibull model with a frailty of the patient: each
readmission restarts the clock, and the frailty makes a patient’s gap
times alike.

``` r
readmission$gap <- readmission$time / 365.25
readmission$female <- as.numeric(readmission$sex == "Female")
readmission$chemo <- as.numeric(readmission$chemo == "Treated")
readmission$dukesC <- as.numeric(readmission$dukes == "C")
readmission$dukesD <- as.numeric(readmission$dukes == "D")
fit_recurrent <- inla(inla.surv(gap, event) ~ female + chemo + dukesC + dukesD + f(id, model = "iid", hyper = pc_frailty),
                      family = "weibullsurv", data = readmission, control.compute = compute)
fit_recurrent$summary.fixed[, 1:5]
```

                      mean        sd  0.025quant   0.5quant  0.975quant
    (Intercept) -1.0689859 0.1613230 -1.39125397 -1.0669892 -0.75817968
    female      -0.4731957 0.1396077 -0.74797119 -0.4729115 -0.20004264
    chemo       -0.1946861 0.1441065 -0.47801099 -0.1945054  0.08759868
    dukesC       0.3438510 0.1612752  0.02775926  0.3437156  0.66072263
    dukesD       1.3055565 0.1871507  0.94099287  1.3046007  1.67559294

``` r
fit_recurrent$summary.hyperpar[, 1:5]
```

                                         mean         sd 0.025quant  0.5quant
    alpha parameter for weibullsurv 0.6443451 0.02558303  0.5952248 0.6439145
    Precision for id                1.7117437 0.34763357  1.1351061 1.6755345
                                    0.975quant
    alpha parameter for weibullsurv  0.6959366
    Precision for id                 2.4980126

Women are readmitted less often than men, with a hazard ratio of
$e^{-0.47} = 0.62$, as González et al. (2005) found, and the more
advanced cancers more often; chemotherapy makes little difference. The
Weibull shape, about 0.64, makes the hazard of readmission fall with the
time since the surgery or the last readmission. The frailty’s standard
deviation, about $1/\sqrt{1.71} = 0.76$, makes patients’ rates of
readmission vary about two-fold either way.

## Gamma frailty

A gamma frailty, $e^{v_i} \sim \text{Gamma}(a, a)$ with mean 1 and
variance $1/a$, is not Gaussian, but R-INLA’s `loggammafrailty`
likelihood gives it its density. It ignores its response and is the
density of its linear predictor, the log-gamma density of $v_i$; with a
nearly flat Gaussian prior on the `iid` effect, a second block of
observations, one per patient, whose predictor is $v_i$, then makes the
frailty gamma. The precision $a$ gets the same PC prior as the
log-normal frailty’s, as $1/\sqrt{a}$ is close to the standard deviation
of $v_i$. The response is a list of the two blocks’ responses, with `NA`
in the other block’s rows, and each block has its own covariates, zero
in the other:

``` r
n <- nrow(readmission)
m <- max(readmission$id)
zeros <- rep(0, m)
gamma_data <- list(Y = list(inla.surv(c(readmission$gap, rep(NA, m)), c(readmission$event, rep(NA, m))),
                            c(rep(NA, n), zeros)),
                   a0 = c(rep(1, n), zeros), female = c(readmission$female, zeros), chemo = c(readmission$chemo, zeros),
                   dukesC = c(readmission$dukesC, zeros), dukesD = c(readmission$dukesD, zeros),
                   id = c(readmission$id, seq_len(m)))
flat <- list(prec = list(initial = -10, fixed = TRUE))
gamma_prior <- list(hyper = list(prec = list(prior = "pc.prec", param = c(1, 0.01))))
fit_gamma <- inla(Y ~ -1 + a0 + female + chemo + dukesC + dukesD + f(id, model = "iid", hyper = flat),
                  family = c("weibullsurv", "loggammafrailty"), data = gamma_data,
                  control.family = list(list(), gamma_prior))
fit_gamma$summary.fixed[, 1:5]
```

                 mean        sd  0.025quant   0.5quant  0.975quant
    a0     -0.7306838 0.1392585 -1.00404762 -0.7306297 -0.45762372
    female -0.4956609 0.1266245 -0.74499526 -0.4953411 -0.24814694
    chemo  -0.2092730 0.1301799 -0.46462520 -0.2092933  0.04619264
    dukesC  0.3560914 0.1463065  0.06911436  0.3560736  0.64316963
    dukesD  1.2508393 0.1680855  0.92178905  1.2505748  1.58141763

``` r
fit_gamma$summary.hyperpar[, 1:5]
```

                                            mean         sd 0.025quant  0.5quant
    alpha parameter for weibullsurv    0.6202788 0.02483982  0.5725881 0.6198597
    precision for the gamma frailty[2] 2.4267434 0.55126788  1.5383930 2.3609869
                                       0.975quant
    alpha parameter for weibullsurv     0.6703737
    precision for the gamma frailty[2]  3.6972898

The gamma frailty’s precision is about 2.4, and the standard deviation
of its logarithm, $\sqrt{\psi'(a)}$ with $\psi'$ the trigamma function,
about 0.71, close to the log-normal frailty’s 0.76. The coefficients
barely change: the frailty’s distribution matters little here.

## A joint frailty model

The patients’ deaths add a second survival model, with one row per
patient: the time from the surgery to death or the end of follow-up. Its
frailty is a copy of the readmissions’ frailty, scaled by $\gamma$
(`copy` with `fixed = FALSE`), to which we give a normal prior with mean
0 and standard deviation 1, neutral as to the sign of the association.
The data have the two models’ rows, one after the other, each block with
its own intercept and covariates, and its own frailty index, `NA` in the
other block:

``` r
patients <- readmission[!duplicated(readmission$id, fromLast = TRUE), ]
patients$followup <- patients$t.stop / 365.25
n2 <- nrow(patients)
joint_data <- list(Y = list(inla.surv(c(readmission$gap, rep(NA, n2)), c(readmission$event, rep(NA, n2))),
                            inla.surv(c(rep(NA, n), patients$followup), c(rep(NA, n), patients$death))),
                   mu1 = c(rep(1, n), rep(0, n2)), mu2 = c(rep(0, n), rep(1, n2)),
                   id1 = c(readmission$id, rep(NA, n2)), id2 = c(rep(NA, n), patients$id))
for (covariate in c("female", "chemo", "dukesC", "dukesD")) {
    joint_data[[paste0(covariate, "_r")]] <- c(readmission[[covariate]], rep(0, n2))
    joint_data[[paste0(covariate, "_d")]] <- c(rep(0, n), patients[[covariate]])
}
association <- list(beta = list(prior = "normal", param = c(0, 1)))
formula_joint <- Y ~ -1 + mu1 + female_r + chemo_r + dukesC_r + dukesD_r + mu2 + female_d + chemo_d + dukesC_d +
    dukesD_d + f(id1, model = "iid", hyper = pc_frailty) + f(id2, copy = "id1", fixed = FALSE, hyper = association)
fit_joint <- inla(formula_joint, family = c("weibullsurv", "weibullsurv"), data = joint_data,
                  control.compute = compute)
fit_joint$summary.fixed[, 1:5]
```

                   mean        sd 0.025quant   0.5quant 0.975quant
    mu1      -1.1599781 0.1664876 -1.4940160 -1.1573434 -0.8407651
    female_r -0.4622721 0.1399550 -0.7374311 -0.4620967 -0.1881189
    chemo_r  -0.1376149 0.1446253 -0.4213153 -0.1376615  0.1463445
    dukesC_r  0.4327076 0.1648435  0.1104084  0.4322873  0.7574055
    dukesD_r  1.6196951 0.1948291  1.2421527  1.6180178  2.0066932
    mu2      -5.0673516 0.4916751 -6.0680929 -5.0513455 -4.1485010
    female_d -0.3002939 0.2443634 -0.7822553 -0.2995524  0.1774128
    chemo_d   1.0108560 0.2656886  0.5023316  1.0062210  1.5455234
    dukesC_d  1.6544508 0.3615946  0.9534046  1.6514577  2.3725984
    dukesD_d  4.3013196 0.4434222  3.4737838  4.2861441  5.2088068

``` r
fit_joint$summary.hyperpar[, 1:5]
```

                                           mean         sd 0.025quant  0.5quant
    alpha parameter for weibullsurv    0.660696 0.02610622  0.6105211 0.6602736
    alpha parameter for weibullsurv[2] 1.226892 0.12157500  1.0052450 1.2208305
    Precision for id1                  1.500063 0.27611462  1.0343362 1.4737990
    Beta for id2                       1.248879 0.23888021  0.7823314 1.2476040
                                       0.975quant
    alpha parameter for weibullsurv     0.7132923
    alpha parameter for weibullsurv[2]  1.4834426
    Precision for id1                   2.1177016
    Beta for id2                        1.7228859

The frailty’s standard deviation is about $1/\sqrt{1.5} = 0.82$, and
$\gamma$ is about 1.25, with a 95% credible interval from 0.78 to 1.72:
the patients who are readmitted more often also die sooner, their hazard
of death multiplied by $e^{1.25 v_i}$. Women’s lower hazard of
readmission remains, and the hazard of death rises steeply with the
Dukes stage; the patients given chemotherapy died sooner, which an
observational study cannot attribute to the treatment. The death model’s
Weibull shape, about 1.23, makes its hazard grow with the time since the
surgery.

``` r
ggplot(as.data.frame(fit_joint$marginals.hyperpar[["Beta for id2"]]), aes(x, y)) +
    geom_line() +
    geom_vline(xintercept = 0, linetype = "dashed", colour = "grey50") +
    labs(x = expression(gamma), y = "density") +
    theme_minimal()
```

<div id="fig-association">

![](38_frailty_recurrent_files/figure-commonmark/fig-association-1.svg)

Figure 2: Posterior density of $\gamma$, the scale of the readmissions’
frailty in the hazard of death.

</div>

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build of R-INLA that
carries those fixes. This section refits the models with the forked
build, in a separate R process, and names the fix behind each
difference. The helper `rinla_builds.R` finds the forked build through
the environment variable `INLA_FORK_LIB` (see the vignettes’ README),
and writes the summaries of both builds’ fits for the Julia vignette’s
comparison.

``` r
source("../../rinla_builds.R")
official_fits <- list(weibull = fit_weibull, independent = fit_independent, cox = fit_cox, recurrent = fit_recurrent,
                      gamma = fit_gamma, joint = fit_joint)
write_rinla_results(official_fits, "official")
fork_available <- rinla_fork_available()
str(rinla_build())
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+5972dd5"
     $ fmesher: chr "0.8.0.9005"
     $ inlabru: chr "2.15.0.9007"

``` r
forked <- with_rinla_fork(function(kidney, readmission, gamma_data, joint_data) {
    pc_frailty <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
    formula0 <- inla.surv(time, event) ~ age + sex + dis1 + dis2 + dis3
    formula <- update(formula0, . ~ . + f(ID, model = "iid", hyper = pc_frailty))
    compute <- list(dic = TRUE, waic = TRUE)
    hazard <- list(model = "rw1", n.intervals = 15,
                   hyper = list(prec = list(prior = "pc.prec", param = c(0.5, 0.01))))
    flat <- list(prec = list(initial = -10, fixed = TRUE))
    gamma_prior <- list(hyper = list(prec = list(prior = "pc.prec", param = c(1, 0.01))))
    association <- list(beta = list(prior = "normal", param = c(0, 1)))
    formula_joint <- Y ~ -1 + mu1 + female_r + chemo_r + dukesC_r + dukesD_r + mu2 + female_d + chemo_d + dukesC_d +
        dukesD_d + f(id1, model = "iid", hyper = pc_frailty) + f(id2, copy = "id1", fixed = FALSE, hyper = association)
    fits <- list(
        weibull = inla(formula, family = "weibullsurv", data = kidney, control.compute = compute),
        independent = inla(formula0, family = "weibullsurv", data = kidney, control.compute = compute),
        cox = inla(formula, family = "coxph", data = kidney, control.hazard = hazard, control.compute = compute),
        recurrent = inla(inla.surv(gap, event) ~ female + chemo + dukesC + dukesD +
                             f(id, model = "iid", hyper = pc_frailty),
                         family = "weibullsurv", data = readmission, control.compute = compute),
        gamma = inla(Y ~ -1 + a0 + female + chemo + dukesC + dukesD + f(id, model = "iid", hyper = flat),
                     family = c("weibullsurv", "loggammafrailty"), data = gamma_data,
                     control.family = list(list(), gamma_prior)),
        joint = inla(formula_joint, family = c("weibullsurv", "weibullsurv"), data = joint_data,
                     control.compute = compute))
    list(fits = fits, build = rinla_build())
}, kidney = kidney, readmission = readmission, gamma_data = gamma_data, joint_data = joint_data)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-8a9f5a1"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the fixed effects and hyperparameters, in units of the
forked build’s posterior standard deviations:

``` r
largest <- function(a, b) max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(ifelse(differences == 0, "0", sprintf("%.1e", differences)), align = "r")
```

|                         | weibull | independent |      cox | recurrent |   gamma |   joint |
|:------------------------|--------:|------------:|---------:|----------:|--------:|--------:|
| log marginal likelihood | 3.4e+00 |     3.4e+00 | -9.8e-08 |   3.4e+00 | 3.4e+00 | 6.8e+00 |
| fixed effects (sd)      | 1.6e-03 |     1.8e-04 |  5.9e-06 |   1.2e-05 | 2.9e-05 | 1.5e-02 |
| hyperparameters (sd)    | 3.5e-02 |     1.1e-03 |  1.9e-06 |   5.5e-05 | 7.5e-05 | 7.3e-03 |

The models differ little. The log marginal likelihoods of the models
with a Weibull baseline are higher by
$\lambda - \log \lambda \approx 3.39$ for each Weibull shape’s PC prior,
of rate $\lambda = 5$, twice in the joint model: the official build’s PC
prior on the shape adds $\lambda$ where its density has $\log \lambda$
([R-INLA bug
029](https://github.com/ecorecipes/r-inla/tree/fix/029-pc-alphaw-lambda-not-log-lambda)).
Through the rounding of R-INLA’s optimisation, the constant also moves
the joint model’s summaries by up to 5e-3 posterior standard deviations,
as a refit with the official program plus that fix shows. As refits with
the official program plus one fix, and with earlier forks, show, two
more fixes account for the larger differences. The fix of the censored
terms of survival likelihoods, which the forked build takes from the log
survival function rather than from differences of the distribution
function ([R-INLA bug
126](https://github.com/ecorecipes/r-inla/tree/fix/126-survival-truncation-precision-loss)),
moves the joint model by 0.01 posterior standard deviations, and the
kidney model with a frailty by 0.02, in the summaries of the frailty’s
precision, whose posterior is flat with a long right tail. That model
also moves by 0.03 through a portability bug of the official macOS build
([R-INLA bug
054](https://github.com/ecorecipes/r-inla/tree/fix/054-cmin-inf-platform-dependent)):
with the default `cmin = -Inf` it takes the adaptive step of the
likelihood’s finite differences that other builds take only for
`cmin = Inf`. The other differences are below 2e-3 posterior standard
deviations.

## Summary

In this vignette we:

1.  Read the kidney infection and the readmission data.
2.  Fitted Weibull models of the kidney infections with and without a
    log-normal frailty of the patient, and saw the frailty sharpen the
    effect of sex.
3.  Drew the patients’ frailties, and fitted a Cox model with the same
    frailty.
4.  Fitted the gap times between readmissions with a log-normal frailty,
    and with a gamma frailty through a second likelihood.
5.  Fitted a joint frailty model of readmissions and death, whose
    frailty is shared and scaled, and estimated the association.
6.  Refitted the models with R-INLA’s forked build, and named the fixes
    behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-alvares2024bayesian" class="csl-entry">

Alvares, Danilo, Janet van Niekerk, Elias Teixeira Krainski, Håvard Rue,
and Denis Rustand. 2024. “Bayesian Survival Analysis with INLA.”
*Statistics in Medicine* 43 (20): 3975–4010.
<https://doi.org/10.1002/sim.10160>.

</div>

<div id="ref-gomezrubio2020bayesianinference" class="csl-entry">

Gómez-Rubio, Virgilio. 2020. *Bayesian Inference with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781315175584>.

</div>

<div id="ref-gonzalez2005sex" class="csl-entry">

González, Juan Ramon, Esteve Fernandez, Víctor Moreno, et al. 2005. “Sex
Differences in Hospital Readmission Among Colorectal Cancer Patients.”
*Journal of Epidemiology and Community Health* 59 (6): 506–11.
<https://doi.org/10.1136/jech.2004.028902>.

</div>

<div id="ref-liu2004shared" class="csl-entry">

Liu, Lei, Robert A. Wolfe, and Xuelin Huang. 2004. “Shared Frailty
Models for Recurrent Events and a Terminal Event.” *Biometrics* 60 (3):
747–56. <https://doi.org/10.1111/j.0006-341X.2004.00225.x>.

</div>

<div id="ref-mcgilchrist1991regression" class="csl-entry">

McGilchrist, C. A., and C. W. Aisbett. 1991. “Regression with Frailty in
Survival Analysis.” *Biometrics* 47 (2): 461–66.
<https://doi.org/10.2307/2532138>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

</div>

<div id="ref-rondeau2012frailtypack" class="csl-entry">

Rondeau, Virginie, Yassin Mazroui, and Juan R. Gonzalez. 2012.
“<span class="nocase">frailtypack</span>: An R Package for the Analysis
of Correlated Survival Data with Frailty Models Using Penalized
Likelihood Estimation or Parametrical Estimation.” *Journal of
Statistical Software* 47 (4): 1–28.
<https://doi.org/10.18637/jss.v047.i04>.

</div>

<div id="ref-rue2026inla" class="csl-entry">

Rue, Håvard, Finn Lindgren, Esmail Abdul Fattah, Elias Teixeira
Krainski, and Sara Martino. 2026. *INLA: Full Bayesian Analysis of
Latent Gaussian Models Using Integrated Nested Laplace Approximations*.
<https://www.r-inla.org>.

</div>

<div id="ref-rue2009approximate" class="csl-entry">

Rue, Håvard, Sara Martino, and Nicolas Chopin. 2009. “Approximate
Bayesian Inference for Latent Gaussian Models by Using Integrated Nested
Laplace Approximations.” *Journal of the Royal Statistical Society
Series B: Statistical Methodology* 71 (2): 319–92.
<https://doi.org/10.1111/j.1467-9868.2008.00700.x>.

</div>

<div id="ref-rue2017bayesian" class="csl-entry">

Rue, Håvard, Andrea Riebler, Sigrunn H. Sørbye, Janine B. Illian, Daniel
P. Simpson, and Finn K. Lindgren. 2017. “Bayesian Computing with INLA: A
Review.” *Annual Review of Statistics and Its Application* 4 (1):
395–421. <https://doi.org/10.1146/annurev-statistics-060116-054045>.

</div>

<div id="ref-rustand2026bayesian" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Krainski, and Håvard Rue. 2026.
*Bayesian Survival, Longitudinal, and Joint Models with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781003646822>.

</div>

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

<div id="ref-wang2018bayesian" class="csl-entry">

Wang, Xiaofeng, Yuryan Yue, and Julian J. Faraway. 2018. *Bayesian
Regression Modeling with INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781351165761>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
