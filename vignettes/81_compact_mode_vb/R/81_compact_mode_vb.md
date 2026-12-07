# Compact mode and the variational Bayes correction in R-INLA
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the model](#fitting-the-model)
- [Results](#results)
  - [Seeds](#seeds)
  - [Sparse binary data](#sparse-binary-data)
- [The variational Bayes correction](#the-variational-bayes-correction)
- [Classic mode](#classic-mode)
- [Comparison with MCMC](#comparison-with-mcmc)
- [Restarting and rerunning](#restarting-and-rerunning)
- [Official and forked R-INLA](#official-and-forked-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

INLA approximates the posterior of a latent Gaussian model in two stages
(Rue et al. 2009): the posterior of the hyperparameters
$\boldsymbol\theta$, and, given them, that of the latent field
$\mathbf{x}$. R-INLA’s default **compact mode** (van Niekerk et al.
2023) keeps the linear predictor out of the latent field, which makes it
fast for large data, and approximates
$\pi(\mathbf{x} \mid \boldsymbol\theta,
\mathbf{y})$ by a Gaussian at its mode: the Laplace method. For
non-Gaussian data with little information on each latent variable, the
mode can be far from the mean. The **variational Bayes correction** (van
Niekerk and Rue 2024) moves the Gaussian’s mean, $\boldsymbol\mu$, to
the mean that brings it closest to the posterior in Kullback–Leibler
divergence, at little cost, by a correction of low rank: with
$\mathbf{Q}$ the Gaussian’s precision, $\mathbf{Q}_\pi$ the prior’s and
$I$ a few of the latent variables, such as the fixed effects,

$$\boldsymbol\mu^\ast = \boldsymbol\mu + \mathbf{Q}^{-1}_{\cdot I}\,\boldsymbol\lambda, \qquad
\tilde{\boldsymbol\lambda} = \arg\min_{\boldsymbol\lambda}\;
\mathrm{E}_{\mathbf{x} \sim N(\boldsymbol\mu^\ast, \mathbf{Q}^{-1})}
\left[-\log \pi(\mathbf{y} \mid \mathbf{x}, \boldsymbol\theta)\right]
+ \tfrac12\, \boldsymbol\mu^{\ast\top} \mathbf{Q}_\pi \boldsymbol\mu^\ast,$$

where $\mathbf{Q}^{-1}_{\cdot I}$ are the columns of the Gaussian’s
covariance for $I$, so that the correction of $|I|$ variables moves the
means of all. The vignette’s main example is a logistic regression with
random effects: $y_{ij}$ successes of $n_{ij}$ trials in group $j$, with

$$\operatorname{logit} p_{ij} = \beta_0 + \boldsymbol\beta^\top \mathbf{z}_{ij} + u_j, \qquad
u_j \sim N(0, \sigma^2).$$

| Term | Meaning |
|:---|:---|
| $\beta_0$, $\boldsymbol\beta$ | the intercept and the effects of the covariates $\mathbf{z}_{ij}$ |
| $u_j$, $\sigma$ | the effect of group $j$, and its standard deviation |
| $\boldsymbol\mu$, $\boldsymbol\mu^\ast$ | the posterior mode of the latent field given $\boldsymbol\theta$, and its corrected mean |

The vignette follows van Niekerk et al. (2023), van Niekerk and Rue
(2024) and Rustand et al. (2026, sec. 1.3): it fits the BUGS example
“Seeds” (Crowder 1978), whose binomial counts are informative, and
sparse binary data simulated by the vignettes’ `generate_data.jl`, where
they are not (Fong et al. 2010), with and without the correction; it
sets both against long runs of Markov chain Monte Carlo (MCMC) with JAGS
(Plummer 2003) through rjags (Plummer 2025), and against R-INLA’s former
**classic mode**; and it restarts and reruns a fit of the BUGS example
“Epil” (Thall and Vail 1990). The models are fitted with R-INLA (Rue et
al. 2017, 2026), in R (R Core Team 2026), with figures drawn by ggplot2
(Wickham 2016). The [Julia vignette](../81_compact_mode_vb.qmd) fits the
same models with IntegratedNestedLaplaceApproximation.jl, which
implements the compact mode only.

## Setup

``` r
library(INLA)
```

    Loading required package: Matrix

``` r
library(ggplot2)
```

rjags’s start-up messages, about JAGS’s version and modules, are hidden:

``` r
library(rjags)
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

`seeds.csv` is R-INLA’s `Seeds`: the seeds that germinated, `r`, of `n`
on each of 21 plates, by the seeds’ variety, `x1`, and the root extract
they grew in, `x2` (Crowder 1978). `sparse.csv` holds 60 groups of 3
binary outcomes, simulated with $\beta_0 = -1$, an effect 1 of a
standard normal covariate `x`, and $\sigma = 1.5$. `epil.csv` is
R-INLA’s `Epil`: the seizures of 59 patients with epilepsy in four
periods of two weeks, with treatment, baseline count, age and visit as
centred covariates (Thall and Vail 1990).

``` r
seeds <- read.csv("../seeds.csv")
sparse <- read.csv("../sparse.csv")
epil <- read.csv("../epil.csv")
c(plates = nrow(seeds), seeds = sum(seeds$n), groups = max(sparse$group), outcomes = nrow(sparse),
  successes = sum(sparse$y), patients = max(epil$Ind))
```

       plates     seeds    groups  outcomes successes  patients 
           21       831        60       180        57        59 

The plates hold 831 seeds, about 40 each. The sparse data have 57
successes in 180 outcomes, and the three outcomes of a group say little
about its effect.

## The model

Both binomial models have a random effect for each plate or group, with
a penalised complexity (PC) prior on its standard deviation,
$P(\sigma > 1) = 0.01$ (Simpson et al. 2017). The fixed effects have
R-INLA’s default priors: flat for the intercept, $N(0, 1000)$ for the
others. In Seeds, $\mathbf{z}$ holds the variety, the extract and their
interaction; in the sparse data, the covariate `x`:

``` r
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
seeds_formula <- r ~ x1 * x2 + f(plate, model = "iid", hyper = pc)
sparse_formula <- y ~ x + f(group, model = "iid", hyper = pc)
```

## Fitting the model

`inla` fits in compact mode, and makes the correction of the means
unless all data are Gaussian. `control.vb = list(enable = FALSE)` turns
it off, which leaves the Laplace method’s Gaussian at the mode:

``` r
no_vb <- list(control.vb = list(enable = FALSE))
fit_seeds <- inla(seeds_formula, family = "binomial", Ntrials = n, data = seeds)
fit_seeds_novb <- inla(seeds_formula, family = "binomial", Ntrials = n, data = seeds, control.inla = no_vb)
fit_sparse <- inla(sparse_formula, family = "binomial", data = sparse)
fit_sparse_novb <- inla(sparse_formula, family = "binomial", data = sparse, control.inla = no_vb)
```

## Results

The posterior means and standard deviations of the fixed effects, with
the correction and without:

``` r
with_without <- function(fit, fit_novb) {
    table <- cbind(fit$summary.fixed[, c("mean", "sd")], fit_novb$summary.fixed[, c("mean", "sd")])
    colnames(table) <- c("mean, VB", "sd, VB", "mean, Laplace", "sd, Laplace")
    table
}
```

### Seeds

``` r
with_without(fit_seeds, fit_seeds_novb)
```

                   mean, VB    sd, VB mean, Laplace sd, Laplace
    (Intercept) -0.55066501 0.1895435   -0.54464139   0.1895681
    x1           0.08250181 0.3083003    0.08467179   0.3081652
    x2           1.35213899 0.2690861    1.33699601   0.2687098
    x1:x2       -0.82516949 0.4280059   -0.81905510   0.4278159

With about 40 seeds on each plate, the correction moves the means by at
most 0.06 posterior standard deviations, that of the extract’s effect,
from 1.337 to 1.352.

### Sparse binary data

``` r
with_without(fit_sparse, fit_sparse_novb)
```

                 mean, VB    sd, VB mean, Laplace sd, Laplace
    (Intercept) -1.047848 0.2564130    -0.9374741   0.2357267
    x            1.110906 0.2550269     0.9951875   0.2355671

With three binary outcomes in each group, the correction moves the
intercept from $-0.94$ to $-1.05$ and the effect of `x` from 1.00 to
1.11, about half a posterior standard deviation each: the Laplace
method’s mode is shrunk towards zero. Their standard deviations grow by
8 to 9%.

## The variational Bayes correction

`control.vb` sets the correction. It takes the fixed effects, and the
random effects of terms with at most 30 of them
(`f.enable.limit = c(30, 25, 1024, 768)`); of a larger term, 30 spread
evenly. The 60 group effects of the sparse data are such a term, and
`vb.correct = FALSE` in a term’s `f()` leaves it out. Through the
covariance, the correction of these few variables moves the means of
all. `strategy = "variance"` corrects the variances too, by a similar
step:

``` r
fit_sparse_variance <- inla(sparse_formula, family = "binomial", data = sparse,
                            control.inla = list(control.vb = list(strategy = "variance")))
sparse_fixed_only <- y ~ x + f(group, model = "iid", hyper = pc, vb.correct = FALSE)
fit_sparse_fixed <- inla(sparse_fixed_only, family = "binomial", data = sparse)
shift <- function(fit) {
    c(fit$summary.fixed$mean - fit_sparse_novb$summary.fixed$mean,
      max(abs(fit$summary.random$group$mean - fit_sparse_novb$summary.random$group$mean)))
}
rbind(`mean correction` = shift(fit_sparse), `and variances` = shift(fit_sparse_variance),
      `fixed effects only` = shift(fit_sparse_fixed),
      `sd, variances` = c(fit_sparse_variance$summary.fixed$sd, NA)) |>
    `colnames<-`(c("intercept", "x", "largest group effect"))
```

                        intercept         x largest group effect
    mean correction    -0.1103741 0.1157181           0.08560579
    and variances      -0.1103891 0.1157327           0.08594476
    fixed effects only -0.1096222 0.1162423           0.08513230
    sd, variances       0.2609881 0.2616520                   NA

Correcting the means moves the intercept by $-0.110$ and the effect of
`x` by $+0.116$, and the group effects by up to 0.086. Correcting the
variances too leaves the means as they were, and raises the fixed
effects’ standard deviations a little more, to 0.261 and 0.262.
Correcting the fixed effects alone moves them almost as far, and the
group effects with them, through their covariance.

## Classic mode

R-INLA’s classic mode (Rue et al. 2009) puts the linear predictor in the
latent field, and approximates each latent variable’s marginal by a
Laplace approximation of its own (`strategy = "laplace"`), or by a
cheaper simplified one, its former default. It is slower, and the
corrections of the compact mode have replaced it (van Niekerk et al.
2023):

``` r
classic <- list(strategy = "laplace")
fit_seeds_classic <- inla(seeds_formula, family = "binomial", Ntrials = n, data = seeds,
                          inla.mode = "classic", control.inla = classic)
fit_sparse_classic <- inla(sparse_formula, family = "binomial", data = sparse,
                           inla.mode = "classic", control.inla = classic)
```

The posterior of the random effects’ standard deviation comes from the
internal log precision, $\sigma = e^{-\theta/2}$. The summaries of the
classic fits are written to `results_classic.json`, for the Julia
vignette:

``` r
sd_summary <- function(fit) {
    s <- inla.zmarginal(inla.tmarginal(function(t) exp(-t / 2), fit$internal.marginals.hyperpar[[1]]),
                        silent = TRUE)
    c(mean = s$mean, sd = s$sd, q025 = s$quant0.025, q975 = s$quant0.975)
}
summaries <- function(fit, sd_name) {
    fixed <- as.matrix(fit$summary.fixed[, c("mean", "sd", "0.025quant", "0.975quant")])
    table <- rbind(fixed, sd_summary(fit))
    dimnames(table) <- list(c(rownames(fixed), sd_name), c("mean", "sd", "q025", "q975"))
    table
}
as_json <- function(table) list(name = I(rownames(table)), mean = I(table[, "mean"]), sd = I(table[, "sd"]),
                                q025 = I(table[, "q025"]), q975 = I(table[, "q975"]))
classic_summaries <- list(seeds = summaries(fit_seeds_classic, "SD for plate"),
                          sparse = summaries(fit_sparse_classic, "SD for group"))
jsonlite::write_json(lapply(classic_summaries, as_json), "results_classic.json", auto_unbox = TRUE,
                     digits = I(17), pretty = TRUE)
```

The next section sets the classic fits beside the compact ones and MCMC.

## Comparison with MCMC

MCMC samples the same posteriors without approximating them. JAGS
(Plummer 2003) samples both models with the same priors, but for the
intercept’s, a normal prior with variance $10^6$ in place of the flat
one, and with the PC prior as an exponential prior on $\sigma$, which it
is. The group effects are written $u_j = \sigma v_j$, with
$v_j \sim N(0, 1)$, which mixes better when the data say little about
them. Four chains of 105,000 iterations, the first 5,000 discarded and
every twentieth kept, give 20,000 draws, with seeds that make them
reproducible:

``` r
binomial_jags <- "
model {
    for (i in 1:N) {
        y[i] ~ dbin(p[i], n[i])
        logit(p[i]) <- inprod(X[i, ], beta) + sigma * v[g[i]]
    }
    for (j in 1:G) {
        v[j] ~ dnorm(0, 1)
    }
    beta[1] ~ dnorm(0, 1.0E-6)
    for (k in 2:K) {
        beta[k] ~ dnorm(0, 0.001)
    }
    sigma ~ dexp(4.60517)
}"
load.module("glm", quiet = TRUE)
sample_jags <- function(y, n, X, g) {
    data <- list(y = y, n = n, X = X, g = g, N = length(y), G = max(g), K = ncol(X))
    inits <- lapply(1:4, function(k) list(.RNG.name = "base::Mersenne-Twister", .RNG.seed = k))
    sampler <- jags.model(textConnection(binomial_jags), data, inits = inits, n.chains = 4, quiet = TRUE)
    update(sampler, 5000, progress.bar = "none")
    coda.samples(sampler, c("beta", "sigma"), n.iter = 100000, thin = 20, progress.bar = "none")
}
samples <- list(seeds = sample_jags(seeds$r, seeds$n, model.matrix(~ x1 * x2, seeds), seeds$plate),
                sparse = sample_jags(sparse$y, rep(1, nrow(sparse)), model.matrix(~ x, sparse), sparse$group))
sapply(samples, function(s) c(psrf = max(gelman.diag(s, multivariate = FALSE)$psrf[, 1]),
                              ess = min(effectiveSize(s))))
```

                seeds       sparse
    psrf     1.000526     1.000311
    ess  19009.914062 15578.531349

The chains agree (potential scale reduction factors close to 1 (Gelman
and Rubin 1992)) and the effective sample sizes are in the thousands.
Their summaries, and the densities of the sparse data’s fixed effects,
are written to `results_mcmc.json` for the Julia vignette:

``` r
mcmc_summary <- function(s, names) {
    draws <- as.matrix(s)
    table <- t(apply(draws, 2, function(d) c(mean(d), sd(d), quantile(d, c(0.025, 0.975)))))
    dimnames(table) <- list(names, c("mean", "sd", "q025", "q975"))
    table
}
mcmc <- list(seeds = mcmc_summary(samples$seeds, c(rownames(fit_seeds$summary.fixed), "SD for plate")),
             sparse = mcmc_summary(samples$sparse, c(rownames(fit_sparse$summary.fixed), "SD for group")))
sparse_draws <- as.matrix(samples$sparse)
densities <- lapply(c(intercept = "beta[1]", x = "beta[2]"), function(k) {
    d <- density(sparse_draws[, k], n = 256)
    list(x = I(d$x), y = I(d$y))
})
jsonlite::write_json(list(summary = lapply(mcmc, as_json), densities = densities), "results_mcmc.json",
                     auto_unbox = TRUE, digits = I(17), pretty = TRUE)
```

The posterior means and standard deviations of the four approximations
beside MCMC’s:

``` r
side_by_side <- function(case, fits, sd_name) {
    columns <- lapply(fits, function(fit) {
        s <- summaries(fit, sd_name)
        sprintf("%.3f (%.3f)", s[, "mean"], s[, "sd"])
    })
    reference <- mcmc[[case]]
    table <- cbind(MCMC = sprintf("%.3f (%.3f)", reference[, "mean"], reference[, "sd"]), do.call(cbind, columns))
    rownames(table) <- rownames(reference)
    knitr::kable(table, align = "r")
}
side_by_side("seeds", list(`VB` = fit_seeds, `Laplace` = fit_seeds_novb, `classic` = fit_seeds_classic),
             "SD for plate")
```

|              |           MCMC |             VB |        Laplace |        classic |
|:-------------|---------------:|---------------:|---------------:|---------------:|
| (Intercept)  | -0.551 (0.183) | -0.551 (0.190) | -0.545 (0.190) | -0.551 (0.183) |
| x1           |  0.086 (0.302) |  0.083 (0.308) |  0.085 (0.308) |  0.088 (0.300) |
| x2           |  1.350 (0.262) |  1.352 (0.269) |  1.337 (0.269) |  1.349 (0.260) |
| x1:x2        | -0.819 (0.417) | -0.825 (0.428) | -0.819 (0.428) | -0.820 (0.416) |
| SD for plate |  0.261 (0.130) |  0.272 (0.120) |  0.272 (0.120) |  0.260 (0.128) |

``` r
side_by_side("sparse", list(`VB` = fit_sparse, `VB, variances` = fit_sparse_variance,
                            `Laplace` = fit_sparse_novb, `classic` = fit_sparse_classic), "SD for group")
```

|  | MCMC | VB | VB, variances | Laplace | classic |
|:---|---:|---:|---:|---:|---:|
| (Intercept) | -1.083 (0.287) | -1.048 (0.256) | -1.048 (0.261) | -0.937 (0.236) | -1.026 (0.252) |
| x | 1.145 (0.280) | 1.111 (0.255) | 1.111 (0.262) | 0.995 (0.236) | 1.090 (0.260) |
| SD for group | 1.000 (0.478) | 0.863 (0.392) | 0.863 (0.392) | 0.863 (0.392) | 0.778 (0.444) |

``` r
curves <- function(fit, label) {
    do.call(rbind, lapply(c(intercept = "(Intercept)", x = "x"), function(k) {
        m <- fit$marginals.fixed[[k]]
        data.frame(effect = ifelse(k == "x", "x", "intercept"), x = m[, 1], y = m[, 2], fit = label)
    }))
}
inla_curves <- rbind(curves(fit_sparse, "VB"), curves(fit_sparse_variance, "VB, variances"),
                     curves(fit_sparse_novb, "Laplace"))
mcmc_curves <- do.call(rbind, lapply(names(densities), function(k)
    data.frame(effect = k, x = as.numeric(densities[[k]]$x), y = as.numeric(densities[[k]]$y))))
ggplot() +
    geom_line(aes(x, y), data = mcmc_curves, colour = "black", linewidth = 0.8) +
    geom_line(aes(x, y, colour = fit, linetype = fit), data = inla_curves) +
    scale_colour_manual(values = c(VB = "steelblue", `VB, variances` = "forestgreen", Laplace = "grey40")) +
    scale_linetype_manual(values = c(VB = "solid", `VB, variances` = "solid", Laplace = "dashed")) +
    facet_wrap(~effect, scales = "free") +
    labs(x = NULL, y = "density", colour = NULL, linetype = NULL) +
    theme_minimal()
```

<div id="fig-mcmc">

![](81_compact_mode_vb_files/figure-commonmark/fig-mcmc-1.png)

Figure 1: The posterior densities of the sparse data’s fixed effects:
MCMC (black), and the compact mode’s Gaussians with the correction of
the means (blue), also of the variances (green), and without (dashed).

</div>

In Seeds, the approximations agree with MCMC: their means are within
0.06 posterior standard deviations of MCMC’s, the Laplace method’s the
farthest, and the compact mode’s standard deviations are 2 to 4% larger,
the classic mode’s within 1%. In the sparse data, the Laplace method’s
means of the fixed effects are half a posterior standard deviation from
MCMC’s, and the correction brings them to about 0.12, closer than the
classic mode’s 0.20. All the approximations’ standard deviations are
smaller than MCMC’s: by 9 to 11% with the corrected means, 7 to 9% with
the variances corrected too, and 16 to 18% without the correction. The
standard deviation of the group effects is lower too, 0.86 against
MCMC’s 1.00 (<a href="#fig-mcmc" class="quarto-xref">Figure 1</a>): with
three binary outcomes in a group, the Gaussian approximations, and the
Laplace approximation of the hyperparameters’ posterior, are at their
least accurate (Fong et al. 2010).

## Restarting and rerunning

A fit can start from another’s mode.
`control.mode = list(result = fit, restart = TRUE)` starts the search
for the hyperparameters’ mode there, which helps when a model is fitted
again with a small change. `inla.rerun` starts it from the fit’s own
mode with tighter settings, which checks that the search had converged.
With `fixed = TRUE`, the hyperparameters are known, fixed at the mode,
rather than integrated over. The model of Epil is a Poisson regression
with a random effect for each patient and one for each count:

``` r
epil_formula <- y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, model = "iid", hyper = pc) +
    f(rand, model = "iid", hyper = pc)
fit_epil <- inla(epil_formula, family = "poisson", data = epil)
fit_rerun <- inla.rerun(fit_epil)
fit_fixed <- inla(epil_formula, family = "poisson", data = epil,
                  control.mode = list(result = fit_epil, fixed = TRUE, restart = FALSE))
```

A stricter prior on the standard deviations, $P(\sigma > 0.5) = 0.01$,
fitted from scratch and from the first fit’s mode:

``` r
tight <- list(prec = list(prior = "pc.prec", param = c(0.5, 0.01)))
tight_formula <- y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, model = "iid", hyper = tight) +
    f(rand, model = "iid", hyper = tight)
fit_cold <- inla(tight_formula, family = "poisson", data = epil)
fit_warm <- inla(tight_formula, family = "poisson", data = epil,
                 control.mode = list(result = fit_epil, restart = TRUE))
```

``` r
restarts <- list(first = fit_epil, rerun = fit_rerun, `tight, cold` = fit_cold, `tight, warm` = fit_warm)
t(sapply(restarts, function(fit) c(`Precision for Ind` = fit$summary.hyperpar$mean[1],
                                    `Precision for rand` = fit$summary.hyperpar$mean[2],
                                    mlik = unname(fit$mlik[1, 1]), evaluations = fit$misc$nfunc)))
```

                Precision for Ind Precision for rand      mlik evaluations
    first                4.492082           8.202809 -658.7548         111
    rerun                4.491864           8.203482 -658.7548          78
    tight, cold          4.827361           8.495962 -661.1899         115
    tight, warm          4.827415           8.497185 -661.1899          97

The rerun changes the hyperparameters’ means by less than 0.01% and the
log marginal likelihood by less than $10^{-4}$: the first search had
converged, which the rerun’s 78 evaluations of the hyperparameters’
posterior confirm. With the stricter prior, the search from the first
fit’s mode ends where the search from scratch does, to 0.02% in the
means, after 97 evaluations rather than 115.

``` r
cbind(integrated = fit_epil$summary.fixed$sd, fixed = fit_fixed$summary.fixed$sd,
      ratio = fit_fixed$summary.fixed$sd / fit_epil$summary.fixed$sd) |>
    `rownames<-`(rownames(fit_epil$summary.fixed))
```

                integrated      fixed     ratio
    (Intercept) 0.07649516 0.07477024 0.9774506
    ClBase4     0.13544857 0.13372871 0.9873025
    CTrt        0.15250323 0.15053838 0.9871161
    CBT         0.20942273 0.20690551 0.9879802
    ClAge       0.35774708 0.35323639 0.9873914
    CV4         0.08585308 0.08540291 0.9947565

With the hyperparameters fixed at their mode, the fixed effects’
standard deviations are 0.5 to 2.3% smaller: that much of their
uncertainty comes from the hyperparameters’.

## Official and forked R-INLA

The fits above use R-INLA as installed, its official build. The Julia
package fixes a number of R-INLA’s bugs, listed with their fixes in
[upstream bugs and
fixes](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/upstream_fixes/),
and its `INLACompat()` mode follows a forked build of R-INLA that
carries those fixes. This section refits the compact-mode models with
the forked build, in a separate R process. The helper `rinla_builds.R`
finds the forked build through the environment variable `INLA_FORK_LIB`
(see the vignettes’ README), and writes the summaries of both builds’
fits for the Julia vignette’s comparison.

``` r
source("../../rinla_builds.R")
official_fits <- list(seeds = fit_seeds, seeds_novb = fit_seeds_novb, sparse = fit_sparse,
                      sparse_novb = fit_sparse_novb, sparse_variance = fit_sparse_variance,
                      sparse_fixed = fit_sparse_fixed, epil = fit_epil, epil_rerun = fit_rerun,
                      epil_fixed = fit_fixed, epil_cold = fit_cold, epil_warm = fit_warm)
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
forked <- with_rinla_fork(function(seeds, sparse, epil) {
    pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
    tight <- list(prec = list(prior = "pc.prec", param = c(0.5, 0.01)))
    no_vb <- list(control.vb = list(enable = FALSE))
    seeds_formula <- r ~ x1 * x2 + f(plate, model = "iid", hyper = pc)
    sparse_formula <- y ~ x + f(group, model = "iid", hyper = pc)
    sparse_fixed_only <- y ~ x + f(group, model = "iid", hyper = pc, vb.correct = FALSE)
    epil_formula <- y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, model = "iid", hyper = pc) +
        f(rand, model = "iid", hyper = pc)
    tight_formula <- y ~ ClBase4 + CTrt + CBT + ClAge + CV4 + f(Ind, model = "iid", hyper = tight) +
        f(rand, model = "iid", hyper = tight)
    fit_epil <- inla(epil_formula, family = "poisson", data = epil)
    fits <- list(
        seeds = inla(seeds_formula, family = "binomial", Ntrials = n, data = seeds),
        seeds_novb = inla(seeds_formula, family = "binomial", Ntrials = n, data = seeds, control.inla = no_vb),
        sparse = inla(sparse_formula, family = "binomial", data = sparse),
        sparse_novb = inla(sparse_formula, family = "binomial", data = sparse, control.inla = no_vb),
        sparse_variance = inla(sparse_formula, family = "binomial", data = sparse,
                               control.inla = list(control.vb = list(strategy = "variance"))),
        sparse_fixed = inla(sparse_fixed_only, family = "binomial", data = sparse),
        epil = fit_epil, epil_rerun = inla.rerun(fit_epil),
        epil_fixed = inla(epil_formula, family = "poisson", data = epil,
                          control.mode = list(result = fit_epil, fixed = TRUE, restart = FALSE)),
        epil_cold = inla(tight_formula, family = "poisson", data = epil),
        epil_warm = inla(tight_formula, family = "poisson", data = epil,
                         control.mode = list(result = fit_epil, restart = TRUE)))
    list(fits = fits, build = rinla_build())
}, seeds = seeds, sparse = sparse, epil = epil)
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
| seeds | -4.9e-09 | 2.4e-08 | 3.4e-07 |
| seeds_novb | -4.9e-09 | 2.4e-08 | 3.4e-07 |
| sparse | 3.3e-07 | 3.1e-07 | 2.6e-06 |
| sparse_novb | 3.3e-07 | 1.8e-07 | 2.6e-06 |
| sparse_variance | 3.3e-07 | 3.0e-07 | 2.6e-06 |
| sparse_fixed | 3.3e-07 | 3.2e-07 | 2.6e-06 |
| epil | -1.9e-07 | 4.0e-07 | 7.0e-06 |
| epil_rerun | 6.5e-08 | 1.1e-08 | 4.6e-08 |
| epil_fixed | 0 | 2.2e-08 | — |
| epil_cold | -1.2e-07 | 2.1e-06 | 1.9e-05 |
| epil_warm | -2.2e-07 | 2.1e-06 | 1.9e-05 |

The forked build reproduces the official build’s fits to within 2e-5
posterior standard deviations, and their log marginal likelihoods to
within 4e-7. The skewness correction of the hyperparameters’ standard
deviations starts one of its evaluations of their posterior from a stale
latent field ([R-INLA bug
123](https://github.com/ecorecipes/r-inla/tree/fix/123-skewness-correction-stale-start)):
the official program plus that fix reproduces the forked build’s log
marginal likelihoods exactly, and its posteriors to 5e-8 posterior
standard deviations. The fit with the hyperparameters fixed has no such
correction; its difference, 2e-8, comes from the variational Bayes
correction of the means, whose regularisation depends on the units of
the corrected variables ([R-INLA bug
122](https://github.com/ecorecipes/r-inla/tree/fix/122-vb-mean-correction-units)):
the official program plus that fix reproduces it.

## Summary

In this vignette we:

1.  Fitted logistic regressions with random effects to informative and
    to sparse binomial data in R-INLA’s compact mode, with the
    variational Bayes correction of the means and without.
2.  Corrected the variances too, and chose the corrected variables with
    `control.vb` and `vb.correct`.
3.  Fitted the same models in R-INLA’s classic mode.
4.  Set the approximations against long runs of MCMC with JAGS.
5.  Restarted fits from another’s mode, reran a fit, and fixed the
    hyperparameters at their mode, with `control.mode` and `inla.rerun`.
6.  Refitted the compact-mode models with the forked build of R-INLA.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-crowder1978beta" class="csl-entry">

Crowder, Martin J. 1978. “Beta-Binomial Anova for Proportions.” *Applied
Statistics* 27 (1): 34–37. <https://doi.org/10.2307/2346223>.

</div>

<div id="ref-fong2010bayesian" class="csl-entry">

Fong, Y., H. Rue, and J. Wakefield. 2010. “Bayesian Inference for
Generalized Linear Mixed Models.” *Biostatistics* 11 (3): 397–412.
<https://doi.org/10.1093/biostatistics/kxp053>.

</div>

<div id="ref-gelman1992inference" class="csl-entry">

Gelman, Andrew, and Donald B. Rubin. 1992. “Inference from Iterative
Simulation Using Multiple Sequences.” *Statistical Science* 7 (4):
457–72. <https://doi.org/10.1214/ss/1177011136>.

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

<div id="ref-plummer2003jags" class="csl-entry">

Plummer, Martyn. 2003. “JAGS: A Program for Analysis of Bayesian
Graphical Models Using Gibbs Sampling.” In *Proceedings of the 3rd
International Workshop on Distributed Statistical Computing (DSC 2003)*,
edited by Kurt Hornik, Friedrich Leisch, and Achim Zeileis. Vienna,
Austria.
<https://www.r-project.org/conferences/DSC-2003/Proceedings/Plummer.pdf>.

</div>

<div id="ref-plummer2025rjags" class="csl-entry">

Plummer, Martyn. 2025. *Rjags: Bayesian Graphical Models Using MCMC*.
<https://doi.org/10.32614/CRAN.package.rjags>.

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

<div id="ref-thall1990some" class="csl-entry">

Thall, Peter F., and Stephen C. Vail. 1990. “Some Covariance Models for
Longitudinal Count Data with Overdispersion.” *Biometrics* 46 (3):
657–71. <https://doi.org/10.2307/2532086>.

</div>

<div id="ref-wickham2016ggplot2" class="csl-entry">

Wickham, Hadley. 2016. *<span class="nocase">ggplot2</span>*. 2nd ed.
Springer International Publishing.
<https://doi.org/10.1007/978-3-319-24277-4>.

</div>

</div>
