# Joint models of longitudinal and time-to-event data with R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The marker](#the-marker)
  - [The association](#the-association)
  - [The baseline hazard](#the-baseline-hazard)
- [Association structures](#association-structures)
- [Dynamic predictions](#dynamic-predictions)
- [The PBC trial](#the-pbc-trial)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Studies often measure a **marker** repeatedly, a blood test at each
visit, and record the time to an **event**, such as death. The two are
linked: a patient whose marker worsens is more likely to die, and death
ends the measurements, so that the patients still measured late in the
study are the healthier ones. A **joint model** fits both together
(Henderson et al. 2000; Rizopoulos 2012): a mixed model for the marker,

$$Y_i(t) = \eta_i(t) + \varepsilon_i(t), \qquad
\eta_i(t) = \mathbf{x}_i(t)^\top \boldsymbol\beta + \mathbf{z}_i(t)^\top \mathbf{b}_i,$$

with Gaussian errors $\varepsilon_i(t)$ and random effects
$\mathbf{b}_i \sim N(\mathbf{0}, \boldsymbol\Sigma)$, and a proportional
hazards model for the event, whose hazard depends on the marker through
an **association**:

$$h_i(t) = h_0(t) \exp\bigl(\mathbf{w}_i^\top \boldsymbol\gamma + \alpha\, a_i(t)\bigr).$$

| Association | $a_i(t)$ | INLAjoint’s `assoc` |
|:---|:---|:---|
| shared random effects | each random effect, $b_{i0}$, $b_{i1}$, with its own $\alpha$ | `SRE_ind` |
| current value | the marker’s true value now, $\eta_i(t)$ | `CV` |
| current slope | its rate of change now, $d\eta_i(t)/dt$ | `CS` |

Fitting the two together corrects the marker’s model for the dropout
that the event causes, and lets the hazard depend on the marker’s true
value rather than on noisy measurements of it. It also gives **dynamic
predictions**: as a patient’s measurements accumulate, their posterior
updates the patient’s random effects, and with them the prediction of
the marker and of the risk of the event.

All these are latent Gaussian models (Rustand, van Niekerk, Krainski,
Rue, and Proust-Lima 2024): the Cox model becomes a Poisson model on a
piecewise-constant baseline (Martino et al. 2011), and the current value
enters the hazard through copies of the marker’s linear predictor at the
middle of each interval. INLAjoint builds them (Rustand, van Niekerk,
Krainski, and Rue 2024; Rustand, Teixeira Krainski, et al. 2026). The
vignette follows Rustand, van Niekerk, et al. (2026, secs 4.3–4.5) on
data simulated as in the book, and on the Mayo Clinic trial of
D-penicillamine in primary biliary cirrhosis (Murtaugh et al. 1994), as
distributed with JMbayes2 (Rizopoulos et al. 2026). The models are
fitted with integrated nested Laplace approximations (INLA, Rue et al.
2009) in R-INLA (Rue et al. 2017, 2026; van Niekerk et al. 2023) and R
(R Core Team 2026), with figures drawn by ggplot2 (Wickham 2016). The
[Julia vignette](../43_joint_models.qmd) fits the same models with
IntegratedNestedLaplaceApproximation.jl (Frost 2026) in Julia (Bezanson
et al. 2017).

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(INLAjoint)
```

    Package 'INLAjoint' version 26.6.2
    Type 'citation("INLAjoint")' for citing this R package in publications.

``` r
library(ggplot2)
```

R-INLA runs on one thread, with the TAUCS sparse solver and without its
internal online optimisations, which makes its results reproducible: by
default it runs in parallel and tunes some of its routines by timing
them, so the last digits of its results vary from run to run. A tuning
step at start-up is timed even so; rarely, it changes the last digits of
a fit with many likelihood terms. TAUCS also avoids the expired
evaluation licence of R-INLA’s default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

INLAjoint’s `joint()` switches the internal optimisations back on for
its fits (its `control.compute` has `internal.opt = TRUE`), so the
models are fitted through a small function that takes `joint()`’s
arguments, builds INLAjoint’s model with `run = FALSE` (from a call that
INLAjoint’s `predict()` can evaluate again), switches them off, and fits
it with `joint.run()`:

``` r
joint_fit <- function(...) {
    call <- match.call()
    call[[1]] <- quote(joint)
    call$run <- FALSE
    model <- eval(call, parent.frame())
    model$.args$control.compute$internal.opt <- FALSE
    joint.run(model)
}
```

INLAjoint’s `predict()` fits a model of the new subjects’ random effects
for each of 20 draws of the hyperparameters, all in one run of the inla
program. With R-INLA 26.11.21, that run crashes in about one call of
three, whatever the solver: the program reads each model’s description
past the end of a buffer (an R-INLA bug that the forked build of the
section “Official and forked R-INLA” fixes). `predict()` then stops with
an error, and the same call usually succeeds. A second small function
runs `predict()` again if it fails, and silences a harmless warning of
R-INLA’s about the names of the data that INLAjoint gives it. Its draws
take seeds of their own, which `set.seed()` does not set, so that its
numbers vary a little from render to render:

``` r
predict_joint <- function(...) {
    for (attempt in 1:10) {
        prediction <- tryCatch(withCallingHandlers(predict(...), warning = function(w) {
            if (grepl("names in 'data'", conditionMessage(w))) invokeRestart("muffleWarning")
        }), error = identity)
        if (!inherits(prediction, "error")) return(prediction)
    }
    stop(prediction)
}
```

## Data

`generate_data.jl` simulates a marker and an event of 300 subjects, as
Rustand, van Niekerk, et al. (2026, sec. 4.3) do, and writes them to two
CSV files that both vignettes read:

``` r
long <- read.csv("../long.csv")
surv <- read.csv("../surv.csv")
head(long)
```

      id time trt       y
    1  1    0   0  3.5103
    2  2    0   1  1.0653
    3  2    1   1  1.0877
    4  2    2   1  1.9531
    5  3    0   0 -0.1216
    6  3    1   0 -1.4072

``` r
head(surv)
```

      id  time event trt
    1  1 0.952     1   0
    2  2 2.361     1   1
    3  3 5.000     0   0
    4  4 5.000     0   1
    5  5 1.708     1   1
    6  6 5.000     0   0

``` r
c(subjects = nrow(surv), measurements = nrow(long), events = sum(surv$event))
```

        subjects measurements       events 
             300         1190          145 

Half of the subjects are treated (`trt` = 1). The marker is measured
every year from 0 to 5; its true value is
$\eta_i(t) = 1 + b_{i0} + (0.5 + b_{i1})\, t - 0.5\, \text{trt}_i\, t$,
with random intercepts and slopes of standard deviations 1 and 0.7 and
correlation 0.6, measured with Gaussian errors of standard deviation
0.5: the untreated’s marker rises, the treated’s less. The hazard of the
event is $0.05\, e^{0.5\, \eta_i(t)}$, its current value’s, and the
subjects are followed for 5 years; their measurements stop at the event.

``` r
some <- merge(long[long$id <= 40, ], surv[, c("id", "event")])
some$status <- ifelse(some$event == 1, "event", "censored")
ggplot(some, aes(time, y, group = id)) +
    geom_line(alpha = 0.5) + facet_wrap(~status) +
    labs(x = "time (years)", y = "marker") +
    theme_minimal()
```

<div id="fig-trajectories">

![](43_joint_models_files/figure-commonmark/fig-trajectories-1.svg)

Figure 1: The marker of 40 subjects, by whether they had the event.

</div>

The subjects with the event have higher, rising markers, and fewer
measurements.

## The model

The marker has the linear predictor of the simulation, a random
intercept and slope correlated by an unstructured covariance (with
INLAjoint’s inverse Wishart prior), and the hazard is linked to its
current value,

$$h_i(t) = h_0(t) \exp\bigl(\alpha\, \eta_i(t)\bigr),$$

whose log baseline is a first-order random walk over 15 intervals, with
INLAjoint’s PC prior on its precision, $P(\sigma > 0.5) = 0.01$ (Simpson
et al. 2017). The fixed effects have $N(0, 100)$ priors and $\alpha$ an
$N(0, 100)$ prior. INLAjoint’s `joint()` takes the marker’s formula, in
lme4’s notation, and the event’s, with an `inla.surv()` response and no
covariates here (`-1`), their data, the subjects’ and the times’
columns, and the association:

## Fitting the model

``` r
M_cv <- joint_fit(formLong = y ~ time * trt + (1 + time | id), formSurv = inla.surv(time, event) ~ -1,
                  dataLong = long, dataSurv = surv, id = "id", timeVar = "time", assoc = "CV")
```

    Prepare model...

    ...done!

    Fit model...

    ...done!

## Results

### The marker

``` r
M_cv$summary.fixed[, 1:5]
```

                        mean         sd 0.025quant   0.5quant  0.975quant
    Intercept_L1   1.0980624 0.08672741  0.9279941  1.0980239  1.26834988
    time_L1        0.4875893 0.06030807  0.3699722  0.4873328  0.60666651
    trt_L1        -0.1612621 0.12229510 -0.4012717 -0.1612486  0.07867085
    time.X.trt_L1 -0.6229154 0.08250838 -0.7850889 -0.6228274 -0.46124311

The fixed effects are close to their true values, 1, 0.5, 0 and −0.5.

``` r
set.seed(1)
summary(M_cv, sdcor = TRUE)$ReffList
```

    [[1]]
                              mean         sd 0.025quant  0.5quant 0.975quant
    Intercept_L1         0.9791277 0.04880824  0.8867736 0.9774858  1.0763518
    time_L1              0.6395496 0.03196548  0.5806929 0.6392605  0.7047877
    Intercept_L1:time_L1 0.6244856 0.04986384  0.5168149 0.6278566  0.7142111

The random intercepts’ and slopes’ standard deviations and correlation
are close to the simulated 1, 0.7 and 0.6.

### The association

``` r
M_cv$summary.hyperpar[, 1:5]
```

                                                    mean           sd 0.025quant
    Precision for the Gaussian observations    4.1693023 2.315880e-01  3.7298431
    Precision for baseline1.hazard          5795.6826050 5.919487e+04 15.9573050
    Theta1 for IDIntercept_L1                  0.2725994 6.630102e-02  0.1439463
    Theta2 for IDIntercept_L1                  0.4499135 5.082155e-02  0.3498894
    Theta3 for IDIntercept_L1                 -1.2596785 1.673536e-01 -1.5979034
    Beta for CV_L1_S1                          0.4313393 4.102909e-02  0.3506397
                                               0.5quant    0.975quant
    Precision for the Gaussian observations   4.1636216     4.6413779
    Precision for baseline1.hazard          448.4263198 37080.7793889
    Theta1 for IDIntercept_L1                 0.2719651     0.4049933
    Theta2 for IDIntercept_L1                 0.4499041     0.5499924
    Theta3 for IDIntercept_L1                -1.2567113    -0.9391323
    Beta for CV_L1_S1                         0.4313139     0.5121861

The association, `Beta for CV_L1_S1`, is 0.43, and its 95% credible
interval holds its true value, 0.5: each unit of the marker’s current
value multiplies the hazard by about $e^{0.43} = 1.5$.

### The baseline hazard

``` r
s <- M_cv$summary.random$baseline1.hazard
ggplot(data.frame(time = s$ID, median = exp(s$`0.5quant`), lower = exp(s$`0.025quant`), upper = exp(s$`0.975quant`)),
       aes(time, median)) +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.2) + geom_line() +
    geom_hline(yintercept = 0.05, linetype = "dashed") +
    labs(x = "time (years)", y = "baseline hazard") +
    theme_minimal()
```

<div id="fig-baseline">

![](43_joint_models_files/figure-commonmark/fig-baseline-1.svg)

Figure 2: Posterior median and 95% credible interval of the baseline
hazard, with its true value (dashed).

</div>

## Association structures

The same data can be fitted with the other associations: the random
effects shared and scaled each by its own $\alpha$ (`SRE_ind`), or the
current slope (`CS`) (Rustand, van Niekerk, et al. 2026, secs 4.3.1,
4.3.4):

``` r
M_sre <- joint_fit(formLong = y ~ time * trt + (1 + time | id), formSurv = inla.surv(time, event) ~ -1,
                   dataLong = long, dataSurv = surv, id = "id", timeVar = "time", assoc = "SRE_ind")
```

    Prepare model...

    ...done!

    Fit model...

    ...done!

``` r
M_cs <- joint_fit(formLong = y ~ time * trt + (1 + time | id), formSurv = inla.surv(time, event) ~ -1,
                  dataLong = long, dataSurv = surv, id = "id", timeVar = "time", assoc = "CS")
```

    Prepare model...
    ...done!

    Fit model...

    ...done!

``` r
association <- function(fit) fit$summary.hyperpar[grep("^Beta for", rownames(fit$summary.hyperpar)), 1:2]
rbind(association(M_sre), association(M_cs))
```

                                      mean        sd
    Beta for SRE_Intercept_L1_S1 0.2981575 0.1386164
    Beta for SRE_time_L1_S1      1.1284377 0.2345296
    Beta for CS_L1_S1            1.4101541 0.1519931

``` r
criteria <- function(fit) c(mlik = fit$mlik[1, 1], DIC = fit$dic$dic, WAIC = fit$waic$waic)
rbind(SRE_ind = criteria(M_sre), CV = criteria(M_cv), CS = criteria(M_cs))
```

            mlik.log marginal-likelihood (integration)      DIC     WAIC
    SRE_ind                                  -2312.364 3533.673 3534.661
    CV                                      -15712.473 3514.561 3505.487
    CS                                      -15698.670 3523.245 3530.750

Shared random effects describe the same link less directly: the hazard
rises with the subject’s intercept and slope, which raise the current
value. DIC and WAIC prefer the current value, the association of the
simulation. The current value and the current slope enter the hazard
through pseudo-observations, Gaussian observations of zero with a large
fixed precision, that tie copies of the marker’s linear predictor to it.
INLAjoint leaves their likelihood out of DIC and WAIC, but the marginal
likelihoods include it, and the shared random effects’ model lacks it,
so they compare only the current value and the current slope; they
prefer the current slope.

## Dynamic predictions

Two new untreated subjects have been measured at 0, 1, 2 and 3 years,
one with a low, stable marker, the other with a high, rising one:

``` r
new <- data.frame(id = rep(1:2, each = 4), time = rep(0:3, 2), trt = 0,
                  y = c(0.2, 0.0, 0.4, 0.1, 1.8, 3.0, 3.9, 5.2))
```

INLAjoint’s `predict()` draws their random effects from their posterior
given their measurements, and their survival from the last measurement,
the landmark, to the horizon (Rustand, van Niekerk, et al. 2026, sec.
4.3.1):

``` r
P <- predict_joint(M_cv, new, horizon = 5, timePoints = seq(0, 5, by = 0.25), survival = TRUE)
```

    Sample...

    Compute predictions...

    Estimate conditional posterior of random effects (N = 2)...

    ...done!

``` r
P$PredL[P$PredL$time %in% c(3.25, 4.25), ]
```

       id time Outcome      Mean        Sd quant0.025  quant0.5 quant0.975
    14  1 3.25       y 0.1833513 0.5369605 -0.8660772 0.1809351   1.240968
    18  1 4.25       y 0.1700193 0.7065290 -1.2199198 0.1756497   1.549925
    35  2 3.25       y 5.2358348 0.5354419  4.1928550 5.2389947   6.280478
    39  2 4.25       y 6.2905227 0.7030427  4.9069259 6.2972759   7.661067

> [!NOTE]
>
> INLAjoint’s `predict()` (version 26.6.2) draws the new subjects’
> random effects without regard to the draw of the fixed effects they
> are added to, so that the fixed effects’ uncertainty counts twice, and
> its standard deviations of the marker are too large. The model’s own
> posterior for a new subject comes from fitting the model again with
> the subject in its data, with missing measurements at the times of
> interest, the alternative to `predict()` that Rustand, van Niekerk, et
> al. (2026, sec. 1.5.5) mention:
>
> ``` r
> times <- c(3.25, 3.75, 4.25, 4.75)
> ids <- max(surv$id) + 1:2
> long_new <- rbind(long, data.frame(id = rep(ids, each = 4), time = new$time, trt = 0, y = new$y),
>                   data.frame(id = rep(ids, each = 4), time = rep(times, 2), trt = 0, y = NA))
> long_new <- long_new[order(long_new$id, long_new$time), ]
> surv_new <- rbind(surv, data.frame(id = ids, time = 3, event = 0, trt = 0))
> M_new <- joint_fit(formLong = y ~ time * trt + (1 + time | id), formSurv = inla.surv(time, event) ~ -1,
>                    dataLong = long_new, dataSurv = surv_new, id = "id", timeVar = "time", assoc = "CV")
> ```
>
>     Prepare model...
>
>     ...done!
>
>     Fit model...
>
>     ...done!
>
> ``` r
> d <- M_new$.args$data
> rows <- which(d$IDIntercept_L1 %in% match(ids, sort(unique(long_new$id))) & d$time_L1 %in% times)
> posterior <- M_new$summary.linear.predictor[rows, c("mean", "sd")]
> predicted <- P$PredL[P$PredL$time %in% times, c("id", "time", "Mean", "Sd")]
> cbind(predicted, posterior = posterior)
> ```
>
>        id time      Mean        Sd posterior.mean posterior.sd
>     14  1 3.25 0.1833513 0.5369605      0.1915339    0.4166520
>     16  1 3.75 0.1766853 0.6200275      0.1861765    0.4915297
>     18  1 4.25 0.1700193 0.7065290      0.1808191    0.5699667
>     20  1 4.75 0.1633534 0.7953454      0.1754618    0.6506769
>     35  2 3.25 5.2358348 0.5354419      5.3021681    0.4151812
>     37  2 3.75 5.7631788 0.6175459      5.8369674    0.4899589
>     39  2 4.25 6.2905227 0.7030427      6.3717667    0.5682976
>     41  2 4.75 6.8178667 0.7908327      6.9065660    0.6489088
>
> INLAjoint’s means are close to the posterior’s, but its standard
> deviations are about a quarter larger.

``` r
marker <- data.frame(P$PredL[, c("id", "time")], value = P$PredL$quant0.5, lower = P$PredL$quant0.025,
                     upper = P$PredL$quant0.975, panel = "marker")
survival <- data.frame(P$PredS[, c("id", "time")], value = P$PredS$Surv_quant0.5, lower = P$PredS$Surv_quant0.025,
                       upper = P$PredS$Surv_quant0.975, panel = "survival")
survival <- survival[survival$time >= 3, ]
ggplot(rbind(marker, survival), aes(time, value, colour = factor(id), fill = factor(id))) +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.15, colour = NA) + geom_line() +
    geom_point(data = transform(new, value = y, panel = "marker"), aes(time, value)) +
    facet_wrap(~panel, scales = "free_y") + labs(x = "time (years)", y = NULL, colour = "subject", fill = "subject") +
    theme_minimal()
```

<div id="fig-dynamic">

![](43_joint_models_files/figure-commonmark/fig-dynamic-1.svg)

Figure 3: Dynamic predictions of two new subjects measured to year 3:
the marker’s true value (left) and the survival from year 3 (right),
with INLAjoint’s posterior medians and 95% intervals.

</div>

The first subject’s marker stays low and its survival to year 5 is high;
the second’s keeps rising, and so does its risk.

## The PBC trial

The Mayo Clinic trial randomised 312 patients with primary biliary
cirrhosis to D-penicillamine or placebo, and measured their serum
bilirubin, among other markers, at repeated visits until death,
transplantation or the end of follow-up (Murtaugh et al. 1994). The data
are distributed with JMbayes2 under the GNU General Public License, so
they are not part of this repository: this vignette reads them from
JMbayes2’s repository on CRAN’s GitHub mirror, at a fixed commit
(version 0.6-6), and writes the CSV files that the Julia vignette reads
(render this vignette first). The models are fitted to the data as
written, to 15 significant digits, so that both vignettes fit the same
numbers.

``` r
jmbayes2 <- "https://raw.githubusercontent.com/cran/JMbayes2/87b2545e7ddc36b6cce1e7f988712d74079c6db1"
read_rda <- function(name) {
    connection <- url(paste0(jmbayes2, "/data/", name, ".rda"), "rb")
    compressed <- readBin(connection, "raw", 1e7)
    close(connection)
    packaged <- new.env()
    load(rawConnection(memDecompress(compressed, "unknown")), envir = packaged)
    packaged[[name]]
}
pbc2 <- read_rda("pbc2")
pbc2.id <- read_rda("pbc2.id")
pbc_long <- data.frame(id = as.integer(as.character(pbc2$id)), year = pbc2$year, drug = as.numeric(pbc2$drug == "D-penicil"),
                       serBilir = pbc2$serBilir)
pbc_surv <- data.frame(id = as.integer(as.character(pbc2.id$id)), years = pbc2.id$years,
                       death = as.numeric(pbc2.id$status == "dead"),
                       transplant = as.numeric(pbc2.id$status == "transplanted"),
                       drug = as.numeric(pbc2.id$drug == "D-penicil"))
write.csv(pbc_long, "../pbc_long.csv", row.names = FALSE)
write.csv(pbc_surv, "../pbc_surv.csv", row.names = FALSE)
pbc_long <- read.csv("../pbc_long.csv")
pbc_surv <- read.csv("../pbc_surv.csv")
c(patients = nrow(pbc_surv), measurements = nrow(pbc_long), deaths = sum(pbc_surv$death),
  transplants = sum(pbc_surv$transplant))
```

        patients measurements       deaths  transplants 
             312         1945          140           29 

The model follows Rustand, van Niekerk, et al. (2026, sec. 4.5.1),
reduced to one marker: serum bilirubin, log-normal, with a linear trend
in time that depends on the treatment, and a random intercept and slope;
and two competing events, death and transplantation, each with its own
baseline, a second-order random walk, and each linked to the current
value of log bilirubin:

$$\log \text{bilirubin}_i(t) = \eta_i(t) + \varepsilon_i(t), \qquad
h_{ki}(t) = h_{k0}(t) \exp\bigl(\alpha_k\, \eta_i(t)\bigr), \quad k = \text{death}, \text{transplantation}.$$

``` r
M_pbc <- joint_fit(formLong = serBilir ~ year * drug + (1 + year | id),
                   formSurv = list(inla.surv(years, death) ~ -1, inla.surv(years, transplant) ~ -1),
                   dataLong = pbc_long, dataSurv = pbc_surv, id = "id", timeVar = "year", family = "lognormal",
                   basRisk = "rw2", assoc = c("CV", "CV"))
```

    Prepare model...

    ...done!

    Fit model...

    ...done!

``` r
M_pbc$summary.fixed[, 1:5]
```

                          mean         sd  0.025quant    0.5quant 0.975quant
    Intercept_L1    0.55356512 0.08286689  0.39106836  0.55353265 0.71624727
    year_L1         0.19617816 0.02077869  0.15578002  0.19604571 0.23733107
    drug_L1        -0.13039196 0.11649215 -0.35897878 -0.13038395 0.09814906
    year.X.drug_L1 -0.01105951 0.02834122 -0.06688197 -0.01099028 0.04436921

``` r
M_pbc$summary.hyperpar[, 1:5]
```

                                                      mean           sd  0.025quant
    Precision for the lognormal observations  8.419535e+00 3.205962e-01  7.80429025
    Precision for baseline1.hazard            9.439450e+04 2.202323e+06 14.09742452
    Precision for baseline2.hazard            1.193559e+01 1.385436e+01  1.67740671
    Theta1 for IDIntercept_L1                 8.102681e-02 5.115795e-02 -0.02021293
    Theta2 for IDIntercept_L1                 1.579273e+00 6.252540e-02  1.45621823
    Theta3 for IDIntercept_L1                -2.004880e+00 4.334939e-01 -2.83663722
    Beta for CV_L1_S1                         1.218345e+00 9.109483e-02  1.04161240
    Beta for CV_L1_S2                         1.188026e+00 1.895499e-01  0.82002228
                                                 0.5quant    0.975quant
    Precision for the lognormal observations   8.41403239  9.066393e+00
    Precision for baseline1.hazard           414.98128606  2.607203e+05
    Precision for baseline2.hazard             7.84563438  4.786019e+01
    Theta1 for IDIntercept_L1                  0.08120705  1.812149e-01
    Theta2 for IDIntercept_L1                  1.57926017  1.702404e+00
    Theta3 for IDIntercept_L1                 -2.01210134 -1.130133e+00
    Beta for CV_L1_S1                          1.21746306  1.400279e+00
    Beta for CV_L1_S2                          1.18627750  1.566337e+00

Bilirubin rises by about 0.2 on the log scale per year, and
D-penicillamine changes neither its level nor its rise. Its current
value is strongly associated with both events: each unit of log
bilirubin, a factor of $e$ in bilirubin, multiplies the hazards of death
and of transplantation by about $e^{1.2} = 3.3$.

The predictions of a patient’s cumulative incidences of death and
transplantation update with the patient’s measurements. Patient 32, on
placebo and alive after 14 years, had bilirubin measured 16 times,
falling from 1.8 to under 1 mg/dl. The predictions start from the
measurements to year 3, and from those to year 8:

``` r
patient <- pbc_long[pbc_long$id == 32, ]
landmarks <- rbind(transform(patient[patient$year <= 3, ], id = 1), transform(patient[patient$year <= 8, ], id = 2))
P_pbc <- predict_joint(M_pbc, landmarks, horizon = 14, CIF = TRUE)
```

    Sample...

    Compute predictions...

    Estimate conditional posterior of random effects (N = 2)...

    ...done!

``` r
P_pbc$PredS[P_pbc$PredS$year == 14, c("id", "Outcome", "CIF_quant0.5", "CIF_quant0.025", "CIF_quant0.975")]
```

        id Outcome CIF_quant0.5 CIF_quant0.025 CIF_quant0.975
    51   1     S_1   0.34634768    0.046478688     0.81794421
    102  1     S_2   0.07084112    0.011703181     0.31044288
    153  2     S_1   0.06964588    0.021197367     0.22832211
    204  2     S_2   0.01016590    0.002750379     0.04242991

``` r
cif <- P_pbc$PredS
cif$landmark <- ifelse(cif$id == 1, "measurements to year 3", "measurements to year 8")
cif$event <- ifelse(cif$Outcome == "S_1", "death", "transplantation")
ggplot(cif, aes(year, CIF_quant0.5, colour = event, fill = event, linetype = event)) +
    geom_ribbon(aes(ymin = CIF_quant0.025, ymax = CIF_quant0.975), alpha = 0.15, colour = NA) + geom_line() +
    facet_wrap(~landmark) + labs(x = "time (years)", y = "cumulative incidence") +
    theme_minimal()
```

<div id="fig-pbc">

![](43_joint_models_files/figure-commonmark/fig-pbc-1.svg)

Figure 4: Predicted cumulative incidences of death and transplantation
of patient 32, from the measurements to year 3 (left) and to year 8
(right), with INLAjoint’s posterior medians and 95% intervals.

</div>

From year 3, the predicted risk of death by year 14 is about a third,
with a wide interval; from year 8, after five more years of low
bilirubin, it is under a tenth. The intervals count the fixed effects’
uncertainty twice, as for the simulated subjects above, but here they
are close to the model’s posterior, which the Julia vignette computes.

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
official_fits <- list(cv = M_cv, sre = M_sre, cs = M_cs, augmented = M_new, pbc = M_pbc)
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
forked <- with_rinla_fork(function(long, surv, long_new, surv_new, pbc_long, pbc_surv) {
    suppressPackageStartupMessages(library(INLAjoint))
    joint_fit <- function(...) {
        call <- match.call()
        call[[1]] <- quote(joint)
        call$run <- FALSE
        model <- eval(call, parent.frame())
        model$.args$control.compute$internal.opt <- FALSE
        joint.run(model)
    }
    model <- function(assoc, long, surv) {
        joint_fit(formLong = y ~ time * trt + (1 + time | id), formSurv = inla.surv(time, event) ~ -1,
                  dataLong = long, dataSurv = surv, id = "id", timeVar = "time", assoc = assoc)
    }
    fits <- list(cv = model("CV", long, surv), sre = model("SRE_ind", long, surv), cs = model("CS", long, surv),
                 augmented = model("CV", long_new, surv_new),
                 pbc = joint_fit(formLong = serBilir ~ year * drug + (1 + year | id),
                                 formSurv = list(inla.surv(years, death) ~ -1, inla.surv(years, transplant) ~ -1),
                                 dataLong = pbc_long, dataSurv = pbc_surv, id = "id", timeVar = "year",
                                 family = "lognormal", basRisk = "rw2", assoc = c("CV", "CV")))
    list(fits = fits, build = rinla_build())
}, long = long, surv = surv, long_new = long_new, surv_new = surv_new, pbc_long = pbc_long, pbc_surv = pbc_surv)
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

|                         |      cv |     sre |      cs | augmented |      pbc |
|:------------------------|--------:|--------:|--------:|----------:|---------:|
| log marginal likelihood | 2.7e-06 | 8.2e-07 | 1.1e-06 |  -2.4e-06 | -5.8e-06 |
| fixed effects (sd)      | 1.5e-06 | 2.5e-06 | 8.7e-06 |   1.3e-06 |  1.6e-06 |
| hyperparameters (sd)    | 1.6e-04 | 5.1e-05 | 2.3e-04 |   1.7e-04 |  1.1e-04 |

The fits differ by up to 2e-4 posterior standard deviations, in the
hyperparameters’ standard deviations, through their skewness correction
([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)):
a refit with the official program plus that fix alone gives the forked
build’s fits to within 2e-7 posterior standard deviations, with the same
log marginal likelihoods.

## Summary

In this vignette we:

1.  Simulated a marker and an event linked by the marker’s current
    value, as in Rustand, van Niekerk, et al. (2026).
2.  Fitted a joint model with the current value association, and
    recovered the marker’s trajectory, its random effects and the
    association.
3.  Compared the shared random effects, current value and current slope
    associations by their marginal likelihoods, DIC and WAIC.
4.  Predicted the marker and the survival of two new subjects from their
    measurements, and compared the predictions with the model’s
    posterior.
5.  Fitted a joint model of bilirubin and two competing events, death
    and transplantation, to the PBC trial, and predicted a patient’s
    risks at two landmarks.
6.  Refitted the models with R-INLA’s forked build, and named the fixes
    behind the differences.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-frost2026integratednestedlaplaceapproximation"
class="csl-entry">

Frost, Simon. 2026.
*<span class="nocase">IntegratedNestedLaplaceApproximation.jl</span>:
Integrated Nested Laplace Approximation in Julia: R-INLA and
<span class="nocase">inlabru</span>*.
<https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl>.

</div>

<div id="ref-henderson2000joint" class="csl-entry">

Henderson, Robin, Peter Diggle, and Angela Dobson. 2000. “Joint
Modelling of Longitudinal Measurements and Event Time Data.”
*Biostatistics* 1 (4): 465–80.
<https://doi.org/10.1093/biostatistics/1.4.465>.

</div>

<div id="ref-martino2011approximate" class="csl-entry">

Martino, Sara, Rupali Akerkar, and Håvard Rue. 2011. “Approximate
Bayesian Inference for Survival Models.” *Scandinavian Journal of
Statistics* 38 (3): 514–28.
<https://doi.org/10.1111/j.1467-9469.2010.00715.x>.

</div>

<div id="ref-murtaugh1994primary" class="csl-entry">

Murtaugh, Paul A., Rolland E. Dickson, Gooitzen M. Van Dam, et al. 1994.
“Primary Biliary Cirrhosis: Prediction of Short–Term Survival Based on
Repeated Patient Visits.” *Hepatology* 20 (1): 126–34.
<https://doi.org/10.1002/hep.1840200120>.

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

<div id="ref-rizopoulos2012joint" class="csl-entry">

Rizopoulos, Dimitris. 2012. *Joint Models for Longitudinal and
Time-to-Event Data*. Chapman & Hall/CRC.
<https://doi.org/10.1201/b12208>.

</div>

<div id="ref-rizopoulos2026jmbayes2" class="csl-entry">

Rizopoulos, Dimitris, Pedro Miranda-Afonso, and Grigorios Papageorgiou.
2026. *JMbayes2: Extended Joint Models for Longitudinal and
Time-to-Event Data*. <https://CRAN.R-project.org/package=JMbayes2>.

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

<div id="ref-rustand2024joint" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Teixeira Krainski, and Håvard
Rue. 2024. *Joint Modeling of Multivariate Longitudinal and Survival
Outcomes with the R Package INLAjoint*. arXiv preprint arXiv:2402.08335.
<https://doi.org/10.48550/arXiv.2402.08335>.

</div>

<div id="ref-rustand2024fast" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Teixeira Krainski, Håvard Rue,
and Cécile Proust-Lima. 2024. “Fast and Flexible Inference for Joint
Models of Multivariate Longitudinal and Survival Data Using Integrated
Nested Laplace Approximations.” *Biostatistics* 25 (2): 429–48.
<https://doi.org/10.1093/biostatistics/kxad019>.

</div>

<div id="ref-rustand2026bayesian" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Krainski, and Håvard Rue. 2026.
*Bayesian Survival, Longitudinal, and Joint Models with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781003646822>.

</div>

<div id="ref-rustand2026inlajoint" class="csl-entry">

Rustand, Denis, Elias Teixeira Krainski, Håvard Rue, and Janet van
Niekerk. 2026. *INLAjoint: Multivariate Joint Modeling for Longitudinal
and Time-to-Event Outcomes with INLA*.
<https://CRAN.R-project.org/package=INLAjoint>.

</div>

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
