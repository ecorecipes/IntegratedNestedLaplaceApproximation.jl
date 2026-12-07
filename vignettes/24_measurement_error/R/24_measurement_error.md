# Measurement error in covariates: classical and Berkson models in R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [The slope](#the-slope)
  - [The precisions](#the-precisions)
  - [Attenuation](#attenuation)
- [The same model with copy](#the-same-model-with-copy)
- [Replicate measurements: the Framingham heart
  study](#replicate-measurements-the-framingham-heart-study)
- [Berkson error: the bronchitis
  study](#berkson-error-the-bronchitis-study)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

A covariate is often measured with error. A blood pressure taken at one
visit is not the long-term blood pressure that matters for heart
disease, and the dust concentration recorded for a work place is not the
dose that each worker breathes. Two models describe such errors (Carroll
et al. 2006). In the **classical** model, the measurement $w_i$ scatters
around the true value $x_i$,

$$w_i = x_i + u_i ,$$

and in the **Berkson** model (Berkson 1950) the true value scatters
around an assigned one,

$$x_i = w_i + u_i ,$$

with errors $u_i \sim N(0, 1/\tau_u)$ independent of the value they
perturb. Ignoring the error and regressing the response on $w$ (the
**naive** analysis) has different effects in the two. Classical error
**attenuates** a linear regression’s slope towards zero by the
reliability ratio $\lambda = \sigma_x^2 / (\sigma_x^2 + \sigma_u^2)$,
the proportion of the variance of $w$ that is true variation, while
Berkson error leaves it unbiased; in non-linear models, such as a
logistic regression, both bias the estimates (Carroll et al. 2006).

A Bayesian analysis treats the true values $x_i$ as unknowns, with a
hierarchical model of three parts (Muff et al. 2015):

| Part | Classical error | Berkson error |
|:---|:---|:---|
| outcome model | $y_i \mid x_i \sim$ a GLM with $\eta_i = \beta_0 + \beta_x x_i + \boldsymbol{\beta}_z^\top \mathbf{z}_i$ | the same |
| error model | $w_i \mid x_i \sim N(x_i, 1/(\tau_u s_i))$ | $x_i \mid w_i \sim N(w_i, 1/(\tau_u s_i))$ |
| exposure model | $x_i \mid \mathbf{z}_i \sim N(\alpha_0 + \boldsymbol{\alpha}_z^\top \mathbf{z}_i, 1/\tau_x)$ | none |

Here $\mathbf{z}_i$ are covariates measured without error and $s_i$
optional scales that make the error heteroscedastic. With $\beta_x$ as a
hyperparameter, the $x_i$ form a latent Gaussian field, so the model can
be fitted by integrated nested Laplace approximations. R-INLA has two
latent models for it, `mec` (classical) and `meb` (Berkson), and the
general form is a joint model of several likelihoods that share the
$x_i$ through `copy` (Muff et al. 2015; Martins et al. 2013).

The vignette follows the chapter on errors in variables of Wang et al.
(2018, ch. 10), whose analyses of a simulated dataset and of two studies
from Carroll et al. (2006) it repeats, and the models of Muff et al.
(2015). The studies are the Framingham heart study, with repeated
measurements of blood pressure, and a study of chronic bronchitis and
dust exposure in a German factory, both as distributed with brinla
(Faraway et al. 2023). The models are fitted with integrated nested
Laplace approximations (INLA, Rue et al. 2009) in R-INLA (Rue et al.
2017, 2026; van Niekerk et al. 2023) and R (R Core Team 2026), and the
figure is drawn with ggplot2 (Wickham 2016). The [Julia
vignette](../24_measurement_error.qmd) fits the same models with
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
them, so the last digits of its results vary from run to run. TAUCS also
avoids the expired evaluation licence of R-INLA’s default solver.

``` r
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE)
```

## Data

The first dataset is simulated, as in Wang et al. (2018, ch. 10): 100
true covariates $x_i \sim N(0, 1)$, measurements $w_i = x_i + u_i$ with
heteroscedastic errors $u_i \sim N(0, 1/d_i)$, where the scales $d_i$
are uniform on $[0.5, 1.5]$, and responses
$y_i = 1 + 5 x_i + \varepsilon_i$ with $\varepsilon_i \sim N(0, 1)$. The
file `simulated.csv`, written by the vignettes’ `generate_data.jl`, also
keeps the true $x_i$, which the analysis treats as unknown.

``` r
simulated <- read.csv("../simulated.csv")
head(simulated, 3)
```

            y      w      d       x
    1 -3.2988 1.3514 0.7695 -0.8545
    2  1.9004 1.7785 0.5162  0.0234
    3 -1.5408 0.6701 1.2098 -0.5874

``` r
c(var_x = var(simulated$x), var_w = var(simulated$w), mean_error_variance = mean(1 / simulated$d))
```

                  var_x               var_w mean_error_variance 
               1.266901            2.729263            1.146978 

The measurements vary about twice as much as the true values, so their
reliability ratio is about one half.

The other two datasets are distributed with brinla under the GNU General
Public License, so they are not part of this repository: this vignette
reads them from brinla’s repository, at a fixed commit, and writes the
CSV files that the Julia vignette reads (render this vignette first),
with doubles to 17 significant digits.

``` r
brinla <- "https://raw.githubusercontent.com/julianfaraway/brinla/80c4ea33c4319f194d9212e8b9dfde34396be662"
load(gzcon(url(paste0(brinla, "/data/framingham.rda"))))
load(gzcon(url(paste0(brinla, "/data/bronch.rda"))))
bronch$smoking <- as.integer(as.character(bronch$smoking))
write_csv17 <- function(df, file) {
    df[] <- lapply(df, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    write.csv(df, file, row.names = FALSE, quote = FALSE)
}
write_csv17(framingham, "../framingham.csv")
write_csv17(bronch, "../bronch.csv")
```

The Framingham data (Carroll et al. 2006) follow 1615 men aged 31 to 65.
`FIRSTCHD` records whether coronary heart disease appeared at one of the
exams 3 to 6, `SMOKE` whether the man smoked, and `AGE` his age. His
systolic blood pressure was measured twice at exam 2 (`SBP21`, `SBP22`)
and twice at exam 3 (`SBP31`, `SBP32`). As Carroll et al. (2006), we
summarise each exam by $\log(\overline{\text{SBP}} - 50)$, the log of
the exam’s mean pressure less 50, so that each man has two replicate
measurements $W_1$ and $W_2$ of his long-term blood pressure on that
scale, and $W$ is their mean.

``` r
framingham$W1 <- log((framingham$SBP21 + framingham$SBP22) / 2 - 50)
framingham$W2 <- log((framingham$SBP31 + framingham$SBP32) / 2 - 50)
framingham$W <- (framingham$W1 + framingham$W2) / 2
c(men = nrow(framingham), cases = sum(framingham$FIRSTCHD))
```

      men cases 
     1615   128 

The difference of the two replicates is pure error, so half its variance
estimates the error variance of one replicate, and a quarter of it that
of their mean:

``` r
error_variance <- var(framingham$W1 - framingham$W2) / 2
c(error_variance = error_variance, var_W = var(framingham$W),
  reliability_W = 1 - error_variance / 2 / var(framingham$W))
```

    error_variance          var_W  reliability_W 
        0.01260208     0.04542674     0.86129225 

The error is small next to the variation between men: about 86% of the
variance of $W$ is true variation.

In the bronchitis study (Carroll et al. 2006), `cbr` records whether
each of 1246 workers of a plant in Munich had chronic bronchitis,
`smoking` whether they smoked and `expo` the duration of their exposure.
Each worker’s dust exposure, `dust`, was not measured on the worker but
assigned from measurements at the work place, the typical setting of a
Berkson error. brinla’s documentation gives it as a concentration in
mg/m³, but its values are natural logarithms: they run from $\log 1.2$
to $\log 25$.

``` r
range(bronch$dust)
```

    [1] 0.182322 3.218880

``` r
exp(range(bronch$dust))
```

    [1]  1.200001 25.000104

As Wang et al. (2018), we analyse the 488 workers with `dust` of at
least 1.28, who share 215 distinct values of it:

``` r
dusty <- subset(bronch, dust >= 1.28)
c(workers = nrow(dusty), cases = sum(dusty$cbr), distinct_dust = length(unique(dusty$dust)))
```

          workers         cases distinct_dust 
              488           148           215 

## The model

For the simulated data, the outcome model is a linear regression,

$$y_i \mid x_i \sim N(\beta_0 + \beta_x x_i, 1/\tau_y),$$

the error model is classical and heteroscedastic,
$w_i \mid x_i \sim N(x_i, 1/(\tau_u d_i))$, and the exposure model is
$x_i \sim N(\mu_x, 1/\tau_x)$, with $\mu_x = 0$ known here.

The model is not identified by the data alone. The pairs $(y_i, w_i)$
determine the variances of $y$ and $w$ and their covariance, three
quantities for the four parameters $\beta_x$, $\tau_y$, $\tau_u$ and
$\tau_x$: a larger error variance with a steeper slope fits nearly as
well as a smaller one with a flatter slope. Information about the error
variance has to come from elsewhere: from replicate measurements, from
validation data, or from the prior (Carroll et al. 2006; Muff et al.
2015). As Wang et al. (2018), we give the three precisions informative
$\text{Gamma}(10, 10)$ priors, with mean 1 and standard deviation 0.32,
around the values of the simulation, and $\beta_0$ and $\beta_x$ vague
$N(0, 10^4)$ priors.

R-INLA’s `mec` model holds $\beta_x x_i$ as its latent field, with
$\beta_x$, $\tau_u$, $\mu_x$ and $\tau_x$ as its hyperparameters, and
its `scale` argument gives the $d_i$. Its covariate, here `w`, is both
the measurement and the index of the latent values, and `values = w`
keeps these in the order of the data, which is the order of `scale`.

## Fitting the model

The naive model regresses $y$ on the measurements:

``` r
fit_naive <- inla(y ~ w, data = simulated)
fit_naive$summary.fixed[, 1:5]
```

                    mean        sd 0.025quant 0.5quant 0.975quant
    (Intercept) 1.013929 0.4285644  0.1718182 1.013929   1.856040
    w           2.324008 0.2606929  1.8117528 2.324009   2.836254

The classical error model:

``` r
gamma_10 <- list(prior = "loggamma", param = c(10, 10), initial = 0)
vague <- list(prior = "gaussian", param = c(0, 1e-4))
mec_hyper <- list(beta = vague, prec.u = c(gamma_10, fixed = FALSE),
                  prec.x = c(gamma_10, fixed = FALSE))
fit_mec <- inla(y ~ f(w, model = "mec", scale = d, values = w, hyper = mec_hyper),
                data = simulated, control.fixed = list(prec.intercept = 1e-4),
                control.family = list(hyper = list(prec = gamma_10)))
summary(fit_mec)
```

    Time used:
        Pre = 0.518, Running = 0.611, Post = 0.057, Total = 1.19 
    Fixed effects:
                 mean    sd 0.025quant 0.5quant 0.975quant  mode kld
    (Intercept) 1.119 0.422       0.29    1.119      1.949 1.119   0

    Random effects:
      Name    Model
        w MEC

    Model hyperparameters:
                                             mean    sd 0.025quant 0.5quant
    Precision for the Gaussian observations 1.018 0.326      0.511    0.974
    MEC beta for w                          5.409 0.505      4.457    5.396
    MEC prec_u for w                        0.834 0.111      0.635    0.828
    MEC prec_x for w                        0.944 0.194      0.627    0.921
                                            0.975quant  mode
    Precision for the Gaussian observations       1.78 0.892
    MEC beta for w                                6.45 5.333
    MEC prec_u for w                              1.07 0.817
    MEC prec_x for w                              1.39 0.875

    Marginal log-Likelihood:  -486.94 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

## Results

### The slope

The naive slope is less than half the true slope of 5, while the
classical error model recovers it. Its posterior is wider than the naive
slope’s, as it should be, since it accounts for the uncertainty about
the true covariates:

``` r
rbind(naive = fit_naive$summary.fixed["w", 1:5],
      classical = fit_mec$summary.hyperpar["MEC beta for w", 1:5])
```

                  mean        sd 0.025quant 0.5quant 0.975quant
    naive     2.324008 0.2606929   1.811753 2.324009   2.836254
    classical 5.409444 0.5054382   4.457274 5.395541   6.445501

### The precisions

The precision of the residuals, $\tau_y$, is close to 1 in the error
model, but the naive model’s residual variance absorbs the error and the
lost slope:

``` r
precisions <- rbind(fit_naive$summary.hyperpar[, 1:5], fit_mec$summary.hyperpar[-2, 1:5])
rownames(precisions) <- c("tau_y, naive", "tau_y", "tau_u", "tau_x")
precisions
```

                      mean          sd 0.025quant  0.5quant 0.975quant
    tau_y, naive 0.0553369 0.007825116 0.04108757 0.0549703 0.07170827
    tau_y        1.0179557 0.325607081 0.51137026 0.9736788 1.77906172
    tau_u        0.8341206 0.110817949 0.63478619 0.8277045 1.07026246
    tau_x        0.9435615 0.194415004 0.62679585 0.9214821 1.38889130

The posteriors of $\tau_u$ and $\tau_x$ lie within their priors, which
supply much of the information about them.

### Attenuation

<a href="#fig-attenuation" class="quarto-xref">Figure 1</a> shows the
data with the true line, the naive fit and the corrected one, whose
slope is the posterior mean of $\beta_x$:

``` r
lines <- data.frame(model = c("true", "naive", "classical error"),
                    intercept = c(1, fit_naive$summary.fixed$mean[1], fit_mec$summary.fixed$mean[1]),
                    slope = c(5, fit_naive$summary.fixed$mean[2], fit_mec$summary.hyperpar["MEC beta for w", "mean"]))
ggplot(simulated, aes(w, y)) +
    geom_point(colour = "grey50") +
    geom_abline(aes(intercept = intercept, slope = slope, colour = model, linetype = model), data = lines) +
    scale_colour_manual(values = c(true = "black", naive = "blue", "classical error" = "red")) +
    scale_linetype_manual(values = c(true = "solid", naive = "dashed", "classical error" = "solid")) +
    labs(x = "w", y = "y", colour = NULL, linetype = NULL) +
    theme_minimal()
```

<div id="fig-attenuation">

![](24_measurement_error_files/figure-commonmark/fig-attenuation-1.svg)

Figure 1: Responses against the measured covariate, with the true line
(black), the naive fit (blue, dashed) and the classical error model
(red).

</div>

The naive line is too flat: the points with large $|w|$ owe part of
their distance from zero to their errors, and the naive fit takes their
responses, which are closer to the mean, at face value.

## The same model with copy

The `mec` model can also be written as a joint model of two likelihoods
(Muff et al. 2015). The latent field holds the true covariates $x_i$,
with the exposure model as their prior, an `iid` effect of precision
$\tau_x$. The measurements form a Gaussian likelihood of mean $x_i$ and
precision $\tau_u d_i$, the error model, and the responses a second
Gaussian likelihood whose predictor holds a copy of $x$ scaled by
$\beta_x$ (Martins et al. 2013). The response is a matrix with one
column per likelihood, and each covariate is `NA` in the rows of the
other likelihood:

``` r
n <- nrow(simulated)
na <- rep(NA, n)
joint <- list(Y = cbind(c(simulated$y, na), c(na, simulated$w)),
              intercept = c(rep(1, n), na),
              x_outcome = c(1:n, na),
              x = c(na, 1:n),
              d = c(rep(1, n), simulated$d))
fit_copy <- inla(Y ~ 0 + intercept + f(x, model = "iid", values = 1:n, hyper = list(prec = gamma_10)) +
                     f(x_outcome, copy = "x", hyper = list(beta = c(vague, fixed = FALSE))),
                 data = joint, family = c("gaussian", "gaussian"), scale = d,
                 control.fixed = list(prec = 1e-4),
                 control.family = list(list(hyper = list(prec = gamma_10)),
                                       list(hyper = list(prec = gamma_10))))
fit_copy$summary.hyperpar[, 1:5]
```

                                                    mean        sd 0.025quant
    Precision for the Gaussian observations    1.0174079 0.3230137  0.5107895
    Precision for the Gaussian observations[2] 0.8339236 0.1106992  0.6348147
    Precision for x                            0.9431543 0.1939448  0.6263623
    Beta for x_outcome                         5.4081701 0.5040724  4.4547322
                                                0.5quant 0.975quant
    Precision for the Gaussian observations    0.9747411   1.768453
    Precision for the Gaussian observations[2] 0.8275102   1.069827
    Precision for x                            0.9213763   1.386649
    Beta for x_outcome                         5.3954688   6.437998

The four hyperparameters are those of the `mec` model, in another order
and with other names, and their posteriors agree, as do the marginal
likelihoods:

``` r
hyper_means <- function(fit, rows) {
    setNames(fit$summary.hyperpar[rows, "mean"], c("beta_x", "tau_y", "tau_u", "tau_x"))
}
rbind(mec = hyper_means(fit_mec, c(2, 1, 3, 4)), copy = hyper_means(fit_copy, c(4, 1, 2, 3)))
```

           beta_x    tau_y     tau_u     tau_x
    mec  5.409444 1.017956 0.8341206 0.9435615
    copy 5.408170 1.017408 0.8339236 0.9431543

``` r
c(mec = fit_mec$mlik[1], copy = fit_copy$mlik[1])
```

          mec      copy 
    -489.1535 -489.1537 

The joint form is longer to write, but it extends to what `mec` cannot
do: replicate measurements, covariates in the exposure model, and errors
in a covariate of another likelihood.

## Replicate measurements: the Framingham heart study

The Framingham analysis of Wang et al. (2018), after Carroll et al.
(2006) and Muff et al. (2015), has a logistic outcome model for coronary
heart disease, an exposure model in which the long-term blood pressure
$x_i$ depends on smoking and age, and a classical error model for the
two replicates:

$$\begin{aligned}
\text{logit}\, P(\texttt{FIRSTCHD}_i = 1) &= \beta_0 + \beta_x x_i + \beta_s \texttt{SMOKE}_i + \beta_a \texttt{AGE}_i, \\
x_i &= \alpha_0 + \alpha_s \texttt{SMOKE}_i + \alpha_a \texttt{AGE}_i + e_i, \quad e_i \sim N(0, 1/\tau_x), \\
W_{ij} &= x_i + u_{ij}, \quad u_{ij} \sim N(0, 1/\tau_u), \quad j = 1, 2 .
\end{aligned}$$

The naive model uses the mean $W$ in place of $x$:

``` r
fit_fram_naive <- inla(FIRSTCHD ~ SMOKE + AGE + W, family = "binomial", data = framingham)
fit_fram_naive$summary.fixed[, 1:5]
```

                        mean        sd   0.025quant     0.5quant  0.975quant
    (Intercept) -13.30734983 1.7984130 -16.83217456 -13.30734983 -9.78252510
    SMOKE         0.59057616 0.2484152   0.10369136   0.59057616  1.07746097
    AGE           0.05335021 0.0116144   0.03058641   0.05335021  0.07611401
    W             1.77340217 0.4110351   0.96778811   1.77340217  2.57901622

In the joint model, the latent field holds the $x_i$ with a nearly flat
`iid` prior (its precision fixed at $e^{-15}$), and the exposure model
becomes a Gaussian likelihood of zeros,
$0 = \alpha_0 + \alpha_s \texttt{SMOKE}_i + \alpha_a \texttt{AGE}_i - x_i + e_i$,
where the weight $-1$ gives $x_i$ its sign. The replicates form a third
likelihood, the outcome model’s predictor holds a copy of $x$ scaled by
$\beta_x$, with a $N(0, 100)$ prior, and the fixed effects of each part
are covariates that are `NA` in the other parts’ rows. The precisions
keep R-INLA’s default priors: the replicates identify the error
variance.

``` r
m <- nrow(framingham)
na <- rep(NA, m)
one <- rep(1, m)
fram_joint <- list(
    Y = cbind(c(framingham$FIRSTCHD, na, na, na), c(na, rep(0, m), na, na),
              c(na, na, framingham$W1, framingham$W2)),
    beta0 = c(one, na, na, na), beta_smoke = c(framingham$SMOKE, na, na, na),
    beta_age = c(framingham$AGE, na, na, na),
    alpha0 = c(na, one, na, na), alpha_smoke = c(na, framingham$SMOKE, na, na),
    alpha_age = c(na, framingham$AGE, na, na),
    x_outcome = c(1:m, na, na, na), x = c(na, 1:m, 1:m, 1:m), x_weight = c(na, -one, one, one))
flat <- list(prec = list(initial = -15, fixed = TRUE))
beta_100 <- list(beta = list(param = c(0, 0.01), fixed = FALSE))
fit_fram <- inla(Y ~ 0 + beta0 + beta_smoke + beta_age + alpha0 + alpha_smoke + alpha_age +
                     f(x, x_weight, model = "iid", values = 1:m, hyper = flat) +
                     f(x_outcome, copy = "x", hyper = beta_100),
                 data = fram_joint, family = c("binomial", "gaussian", "gaussian"), Ntrials = 1)
summary(fit_fram)
```

    Time used:
        Pre = 0.612, Running = 1.72, Post = 0.236, Total = 2.57 
    Fixed effects:
                   mean    sd 0.025quant 0.5quant 0.975quant    mode kld
    beta0       -14.623 2.061    -18.413  -14.666    -10.743 -14.639   0
    beta_smoke    0.600 0.249      0.112    0.599      1.088   0.599   0
    beta_age      0.052 0.012      0.029    0.052      0.074   0.052   0
    alpha0        4.107 0.030      4.047    4.107      4.166   4.107   0
    alpha_smoke  -0.027 0.012     -0.051   -0.027     -0.002  -0.027   0
    alpha_age     0.006 0.001      0.005    0.006      0.007   0.006   0

    Random effects:
      Name    Model
        x IID model
       x_outcome Copy

    Model hyperparameters:
                                                mean    sd 0.025quant 0.5quant
    Precision for the Gaussian observations[2] 27.74 1.162      25.52    27.72
    Precision for the Gaussian observations[3] 78.30 2.752      72.99    78.26
    Beta for x_outcome                          2.08 0.461       1.16     2.08
                                               0.975quant  mode
    Precision for the Gaussian observations[2]      30.09 27.69
    Precision for the Gaussian observations[3]      83.82 78.21
    Beta for x_outcome                               2.97  2.10

    Marginal log-Likelihood:  -13152.91 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

The effect of blood pressure is larger once its error is accounted for,
and less certain:

``` r
rbind(naive = fit_fram_naive$summary.fixed["W", 1:5],
      corrected = fit_fram$summary.hyperpar["Beta for x_outcome", 1:5])
```

                  mean        sd 0.025quant 0.5quant 0.975quant
    naive     1.773402 0.4110351  0.9677881 1.773402   2.579016
    corrected 2.076477 0.4609884  1.1562941 2.080772   2.971340

The ratio of the two posterior means is close to the reliability ratio
of $W$, as it would be in a linear regression. The error precision of a
replicate, `Precision for the Gaussian observations[3]`, agrees with the
moment estimate above ($1/0.0126 \approx 79$), and smokers’ blood
pressure is slightly lower once age is allowed for ($\alpha_s < 0$).

## Berkson error: the bronchitis study

The naive logistic regression of bronchitis on dust exposure, smoking
and the duration of exposure:

``` r
fit_bronch_naive <- inla(cbr ~ dust + smoking + expo, family = "binomial", data = dusty)
fit_bronch_naive$summary.fixed[, 1:5]
```

                       mean          sd  0.025quant    0.5quant  0.975quant
    (Intercept) -4.32786304 1.004290901 -6.29623703 -4.32786304 -2.35948904
    dust         0.86661840 0.477406277 -0.06908070  0.86661840  1.80231751
    smoking      1.06311501 0.268352416  0.53715394  1.06311501  1.58907608
    expo         0.03587858 0.009619839  0.01702404  0.03587858  0.05473311

In the `meb` model, the latent field holds $\beta_x x_j$, with
$x_j \sim N(w_j, 1/\tau_u)$, for the distinct values $w_j$ of `dust`: as
for `mec`, the covariate is also the index of the latent values, so
workers with the same assigned exposure share one true exposure. With
215 values for 488 workers, this is a Berkson error per value, such as a
work area, rather than per worker. As Wang et al. (2018), we give
$\beta_x$ a $N(0, 100)$ prior, start $\tau_u$ at $1/1.3$, and give it a
vague $\text{Gamma}(1/1.3, 0.01)$ prior:

``` r
berkson_vague <- list(prior = "loggamma", param = c(1 / 1.3, 0.01), initial = log(1 / 1.3))
fit_meb <- inla(cbr ~ smoking + expo +
                    f(dust, model = "meb", hyper = list(beta = list(param = c(0, 0.01)), prec.u = berkson_vague)),
                family = "binomial", data = dusty)
summary(fit_meb)
```

    Time used:
        Pre = 0.494, Running = 0.673, Post = 0.0307, Total = 1.2 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept) -4.900 1.384     -7.562   -5.052     -2.371 -5.215   0
    smoking      1.241 0.295      0.666    1.240      1.822  1.240   0
    expo         0.042 0.012      0.019    0.042      0.065  0.042   0

    Random effects:
      Name    Model
        dust MEB

    Model hyperparameters:
                        mean    sd 0.025quant 0.5quant 0.975quant  mode
    MEB beta for dust   1.07 0.531      0.127    1.041       2.21 0.895
    MEB prec_u for dust 2.33 6.227      0.102    0.867      13.94 0.239

    Marginal log-Likelihood:  -288.93 
     is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

Several workers share each true exposure, so the data say something
about $\tau_u$: workers with the same assigned exposure are more alike
in their bronchitis than the covariates explain, and the model
attributes this to their common error. The posterior of $\tau_u$ is far
narrower than its prior, with a median below 1. The slope is larger than
the naive one, and its posterior a little wider.

A Berkson error per worker needs the joint form, with one latent $x_i$
for each worker. The error model $x_i \sim N(w_i, 1/\tau_u)$ is, as a
function of $x_i$ and $\tau_u$, the Gaussian likelihood of $w_i$ with
mean $x_i$, so it is a second likelihood, and $x$ has a flat prior (no
exposure model):

``` r
k <- nrow(dusty)
na <- rep(NA, k)
berkson_joint <- list(Y = cbind(c(dusty$cbr, na), c(na, dusty$dust)),
                      beta0 = c(rep(1, k), na), smoking = c(dusty$smoking, na), expo = c(dusty$expo, na),
                      x_outcome = c(1:k, na), x = c(na, 1:k))
fit_berkson <- inla(Y ~ 0 + beta0 + smoking + expo + f(x, model = "iid", values = 1:k, hyper = flat) +
                        f(x_outcome, copy = "x", hyper = beta_100),
                    data = berkson_joint, family = c("binomial", "gaussian"), Ntrials = 1,
                    control.family = list(list(), list(hyper = list(prec = berkson_vague))))
fit_berkson$summary.hyperpar[, 1:5]
```

                                                     mean          sd  0.025quant
    Precision for the Gaussian observations[2] 86.1711827 110.1355499  3.46194365
    Beta for x_outcome                          0.8690272   0.4814186 -0.07581136
                                                 0.5quant 0.975quant
    Precision for the Gaussian observations[2] 50.1626453 375.995476
    Beta for x_outcome                          0.8680234   1.819708

Now the posterior of $\tau_u$ is close to its prior, whose mean is
$0.77/0.01 \approx 77$: with one binary response per worker, the data
cannot tell a worker’s error from the randomness of the response, and
the error variance would have to come from outside the data, for example
from repeated measurements of the workers’ exposures. The vague prior
puts most of its mass on small errors, so the slope is the naive one:

``` r
rbind(naive = fit_bronch_naive$summary.fixed["dust", 1:5],
      "meb, per value" = fit_meb$summary.hyperpar["MEB beta for dust", 1:5],
      "copy, per worker" = fit_berkson$summary.hyperpar["Beta for x_outcome", 1:5])
```

                          mean        sd  0.025quant  0.5quant 0.975quant
    naive            0.8666184 0.4774063 -0.06908070 0.8666184   1.802318
    meb, per value   1.0711140 0.5309532  0.12717912 1.0412556   2.205142
    copy, per worker 0.8690272 0.4814186 -0.07581136 0.8680234   1.819708

Larger errors per worker would steepen the slope, but only a little.
Approximating the logistic function by a normal distribution function, a
Berkson error of standard deviation $\sigma_u$ flattens the slope in $w$
by a factor of about $1/\sqrt{1 + \beta_x^2 \sigma_u^2 / 1.7^2}$, only
3% for $\sigma_u = 0.5$ and $\beta_x = 0.9$, whereas classical error
flattens it by the reliability ratio. The two Berkson models differ in
what shares an error, and only knowledge of how the exposures were
assigned can decide between them.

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
official_fits <- list(naive = fit_naive, mec = fit_mec, copy = fit_copy, framingham_naive = fit_fram_naive,
                      framingham = fit_fram, bronch_naive = fit_bronch_naive, meb = fit_meb,
                      berkson = fit_berkson)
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
forked <- with_rinla_fork(function(simulated, joint, framingham, fram_joint, dusty, berkson_joint) {
    n <- nrow(simulated)
    m <- nrow(framingham)
    k <- nrow(dusty)
    gamma_10 <- list(prior = "loggamma", param = c(10, 10), initial = 0)
    vague <- list(prior = "gaussian", param = c(0, 1e-4))
    mec_hyper <- list(beta = vague, prec.u = c(gamma_10, fixed = FALSE), prec.x = c(gamma_10, fixed = FALSE))
    flat <- list(prec = list(initial = -15, fixed = TRUE))
    beta_100 <- list(beta = list(param = c(0, 0.01), fixed = FALSE))
    berkson_vague <- list(prior = "loggamma", param = c(1 / 1.3, 0.01), initial = log(1 / 1.3))
    fits <- list(
        naive = inla(y ~ w, data = simulated),
        mec = inla(y ~ f(w, model = "mec", scale = d, values = w, hyper = mec_hyper),
                   data = simulated, control.fixed = list(prec.intercept = 1e-4),
                   control.family = list(hyper = list(prec = gamma_10))),
        copy = inla(Y ~ 0 + intercept + f(x, model = "iid", values = 1:n, hyper = list(prec = gamma_10)) +
                        f(x_outcome, copy = "x", hyper = list(beta = c(vague, fixed = FALSE))),
                    data = joint, family = c("gaussian", "gaussian"), scale = d,
                    control.fixed = list(prec = 1e-4),
                    control.family = list(list(hyper = list(prec = gamma_10)), list(hyper = list(prec = gamma_10)))),
        framingham_naive = inla(FIRSTCHD ~ SMOKE + AGE + W, family = "binomial", data = framingham),
        framingham = inla(Y ~ 0 + beta0 + beta_smoke + beta_age + alpha0 + alpha_smoke + alpha_age +
                              f(x, x_weight, model = "iid", values = 1:m, hyper = flat) +
                              f(x_outcome, copy = "x", hyper = beta_100),
                          data = fram_joint, family = c("binomial", "gaussian", "gaussian"), Ntrials = 1),
        bronch_naive = inla(cbr ~ dust + smoking + expo, family = "binomial", data = dusty),
        meb = inla(cbr ~ smoking + expo +
                       f(dust, model = "meb", hyper = list(beta = list(param = c(0, 0.01)), prec.u = berkson_vague)),
                   family = "binomial", data = dusty),
        berkson = inla(Y ~ 0 + beta0 + smoking + expo + f(x, model = "iid", values = 1:k, hyper = flat) +
                           f(x_outcome, copy = "x", hyper = beta_100),
                       data = berkson_joint, family = c("binomial", "gaussian"), Ntrials = 1,
                       control.family = list(list(), list(hyper = list(prec = berkson_vague)))))
    list(fits = fits, build = rinla_build())
}, simulated = simulated, joint = joint, framingham = framingham, fram_joint = fram_joint, dusty = dusty,
   berkson_joint = berkson_joint)
write_rinla_results(forked$fits, "fixes", info = forked$build)
str(forked$build)
```

    List of 4
     $ INLA   : chr "26.11.21"
     $ program: chr "26.11.21+fixes-0a32e95"
     $ fmesher: chr "ecorecipes/fmesher reference 9802ca5d (fixes 213917a1 without the fixes for 006 and 016), on upstream devel e943e57a8"
     $ inlabru: chr "ecorecipes/inlabru fixes 6dcd38b1, on upstream devel 33256cd4f (reinstalled 2026-12-02 for fix 019)"

The differences, official minus forked, in the log marginal likelihood
and the largest differences in the posterior means and standard
deviations of the fixed effects and of the hyperparameters, in units of
the forked build’s posterior standard deviations:

``` r
largest <- function(a, b) {
    if (is.null(b) || nrow(b) == 0) return(NA)
    max(abs(as.matrix(a[, c("mean", "sd")]) - as.matrix(b[, c("mean", "sd")])) / b$sd)
}
differences <- sapply(names(official_fits), function(k) {
    a <- official_fits[[k]]
    b <- forked$fits[[k]]
    c("log marginal likelihood" = unname(a$mlik[1, 1] - b$mlik[1, 1]),
      "fixed effects (sd)" = largest(a$summary.fixed, b$summary.fixed),
      "hyperparameters (sd)" = largest(a$summary.hyperpar, b$summary.hyperpar))
})
knitr::kable(t(ifelse(is.na(differences), "—", ifelse(differences == 0, "0", sprintf("%.1e", differences)))),
             align = "r")
```

|  | log marginal likelihood | fixed effects (sd) | hyperparameters (sd) |
|:---|---:|---:|---:|
| naive | -6.6e-07 | 3.5e-07 | 4.2e-07 |
| mec | 5.1e-05 | 1.5e-05 | 2.1e-04 |
| copy | -1.3e-03 | 4.2e-04 | 6.9e-03 |
| framingham_naive | 0 | 2.8e-05 | — |
| framingham | 1.5e-04 | 5.8e-04 | 3.2e-05 |
| bronch_naive | 0 | 5.9e-06 | — |
| meb | 1.5e-07 | 3.0e-05 | 6.7e-08 |
| berkson | 9.1e-07 | 1.5e-05 | 5.6e-06 |

The differences are small, at most $6.9 \times 10^{-3}$ posterior
standard deviations, in the hyperparameters of the model with the copy.
Refits with the official program plus one fix show that three fixes
explain them:

- The fix of the log posterior of the hyperparameters for all-Gaussian
  data, which R-INLA took from an expansion of the likelihood whose
  terms cancel ([R-INLA bug
  131](https://github.com/ecorecipes/r-inla/tree/fix/131-gaussian-data-large-precision-loses-digits)),
  accounts for nearly all the differences of the three Gaussian models
  of the simulated data.
- The fix of the skewness correction of the hyperparameters’ standard
  deviations ([R-INLA bug
  123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start))
  accounts for the rest of those, and for those of the hyperparameters,
  the marginal likelihoods and the outcome models’ intercepts of the
  joint models.
- The fix of the units of R-INLA’s variational Bayes correction of the
  means (van Niekerk and Rue 2024) ([R-INLA bug
  122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units))
  accounts for the other differences of the fixed effects of the
  logistic models, the largest $6 \times 10^{-4}$ posterior standard
  deviations, in the effect of age in the Framingham exposure model.

## Summary

In this vignette we:

1.  Simulated a covariate with heteroscedastic classical measurement
    error, and saw the naive regression attenuate its slope by about the
    reliability ratio.
2.  Fitted R-INLA’s classical error model `mec`, with informative priors
    on the precisions, which the model needs to be identified, and
    recovered the slope.
3.  Wrote the same model as a joint model of two likelihoods linked by
    `copy`, with the same posterior.
4.  Extended the joint model to the Framingham heart study, with
    replicate measurements of blood pressure that identify the error
    variance and an exposure model with covariates, and found a larger
    effect of blood pressure on coronary heart disease than the naive
    analysis.
5.  Fitted the Berkson error model `meb` to the bronchitis data, noted
    that it shares the error among workers with the same assigned
    exposure, and fitted errors per worker with `copy`, whose variance
    the binary responses cannot identify.
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-berkson1950two" class="csl-entry">

Berkson, Joseph. 1950. “Are There Two Regressions?” *Journal of the
American Statistical Association* 45 (250): 164–80.
<https://doi.org/10.1080/01621459.1950.10483349>.

</div>

<div id="ref-carroll2006measurement" class="csl-entry">

Carroll, Raymond J., David Ruppert, Leonard A. Stefanski, and Ciprian M.
Crainiceanu. 2006. *Measurement Error in Nonlinear Models*. 2nd ed.
Chapman & Hall/CRC. <https://doi.org/10.1201/9781420010138>.

</div>

<div id="ref-faraway2023brinla" class="csl-entry">

Faraway, Julian, Ryan Yue, and Xiaofeng Wang. 2023. *Brinla: Bayesian
Regression with INLA*. <https://github.com/julianfaraway/brinla>.

</div>

<div id="ref-martins2013bayesian" class="csl-entry">

Martins, Thiago G., Daniel Simpson, Finn Lindgren, and Håvard Rue. 2013.
“Bayesian Computing with INLA: New Features.” *Computational Statistics
& Data Analysis* 67: 68–83.
<https://doi.org/10.1016/j.csda.2013.04.014>.

</div>

<div id="ref-muff2015bayesian" class="csl-entry">

Muff, Stefanie, Andrea Riebler, Leonhard Held, Håvard Rue, and Philippe
Saner. 2015. “Bayesian Analysis of Measurement Error Models Using
Integrated Nested Laplace Approximations.” *Journal of the Royal
Statistical Society Series C: Applied Statistics* 64 (2): 231–52.
<https://doi.org/10.1111/rssc.12069>.

</div>

<div id="ref-vanniekerk2023new" class="csl-entry">

Niekerk, Janet van, Elias Krainski, Denis Rustand, and Håvard Rue. 2023.
“A New Avenue for Bayesian Inference with INLA.” *Computational
Statistics & Data Analysis* 181: 107692.
<https://doi.org/10.1016/j.csda.2023.107692>.

</div>

<div id="ref-vanniekerk2024low" class="csl-entry">

Niekerk, Janet van, and Håvard Rue. 2024. “Low-Rank Variational Bayes
Correction to the Laplace Method.” *Journal of Machine Learning
Research* 25 (62): 1–25. <https://jmlr.org/papers/v25/21-1405.html>.

</div>

<div id="ref-rcoreteam2026r" class="csl-entry">

R Core Team. 2026. *R: A Language and Environment for Statistical
Computing*. R Foundation for Statistical Computing.
<https://www.R-project.org/>.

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
