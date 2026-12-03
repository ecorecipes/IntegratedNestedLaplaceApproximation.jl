# A likelihood R-INLA lacks, with R-INLA’s cloglike: the Conway–Maxwell–Poisson
Simon Frost

- [Simulated underdispersed counts](#simulated-underdispersed-counts)
- [The likelihood in C](#the-likelihood-in-c)
- [The fit](#the-fit)

This is the R companion of the [Julia
vignette](../21_custom_likelihood.qmd), which defines the same
likelihood with IntegratedNestedLaplaceApproximation.jl’s `Family` and
compares the results.

R-INLA has no Conway–Maxwell–Poisson (COM-Poisson) family. A user can
add one with `cloglike`: the log-likelihood, its CDF, the number of
hyperparameters, their initial values and their prior are written as one
C function, compiled into a shared library and registered with
`inla.cloglike.define`. With log link $\log\mu_i = \eta_i$ and
dispersion $\nu = e^\theta$,

$$P(Y_i = y) = \frac{(\mu_i^y / y!)^\nu}{Z(\mu_i, \nu)}, \qquad
Z(\mu, \nu) = \sum_{j \ge 0} \left(\frac{\mu^j}{j!}\right)^\nu,$$

so that $\nu > 1$ gives counts less dispersed than the Poisson’s
($\nu = 1$). The model has two covariates and an independent random
effect per group:
$\eta_i = \beta_0 + \beta_1 x_i + \beta_2 z_i + u_{g(i)}$,
$u_g \sim N(0, \tau^{-1})$, with $\theta = \log\nu \sim N(0, 1)$.

``` r
source("../../common.R")
```

## Simulated underdispersed counts

300 counts in 30 groups, with $\nu = 2.5$, drawn from the probabilities
above (truncated where they are negligible), are written to
`compoisson_counts.csv` for the Julia vignette.

``` r
set.seed(20261127)
n <- 300
d <- data.frame(x = round(rnorm(n), 4), z = rbinom(n, 1, 0.5), g = rep(1:30, length.out = n))
u <- rnorm(30, sd = 0.3)
eta <- 1.2 + 0.4 * d$x - 0.5 * d$z + u[d$g]
rcompoisson <- function(log_mu, nu) {
    k <- 0:200
    logp <- nu * (k * log_mu - lgamma(k + 1))
    sample(k, 1, prob = exp(logp - max(logp)))
}
d$y <- sapply(eta, rcompoisson, nu = 2.5)
write_exact_csv(d, "../compoisson_counts.csv")
c(mean = mean(d$y), variance = var(d$y))
```

        mean variance 
    2.483333 3.307414 

## The likelihood in C

The C function (`../compoisson.c`) answers R-INLA’s commands: the
initial values, the log prior, the log-likelihood at a vector of linear
predictors and the CDF. The linear predictor is passed as is (cloglike’s
link is the identity), so the C code applies the log link itself.

``` r
cat(readLines("../compoisson.c"), sep = "\n")
```

    /*
     * The Conway-Maxwell-Poisson (COM-Poisson) likelihood for R-INLA's cloglike
     * (inla.cloglike.define), for the R companion of vignette 21:
     *
     *     P(Y = y) = (mu^y / y!)^nu / Z(mu, nu),   Z(mu, nu) = sum_j (mu^j / j!)^nu,
     *
     * with log(mu) = eta, the linear predictor, and theta = log(nu): nu < 1 for
     * overdispersed counts, nu > 1 for underdispersed ones, nu = 1 the Poisson.
     * R-INLA passes eta itself (cloglike has the identity link), so the log link
     * is applied here, and the hyperparameter's prior is computed here too.
     *
     * Compiled at render time with R CMD SHLIB against R-INLA's cgeneric.h.
     */
    #include <math.h>
    #include <stdlib.h>

    #include "cgeneric.h"

    /*
     * log Z(mu, nu): the terms nu (j log(mu) - log j!) rise until j is about mu
     * and then fall faster than geometrically; they are summed relative to the
     * largest until they are below exp(-40) of it.
     */
    static double com_log_normaliser(double log_mu, double nu)
    {
        int jmax = 0;
        while (log(jmax + 1.0) < log_mu) {
            jmax++;
        }
        double tmax = nu * (jmax * log_mu - lgamma(jmax + 1.0));
        double sum = 0.0;
        for (int k = 0;; k++) {
            double t = nu * (k * log_mu - lgamma(k + 1.0)) - tmax;
            sum += exp(t);
            if (k > jmax && t < -40.0) {
                break;
            }
        }
        return tmax + log(sum);
    }

    static double com_logpmf(double y, double log_mu, double nu, double log_z)
    {
        return nu * (y * log_mu - lgamma(y + 1.0)) - log_z;
    }

    double *inla_cloglike_compoisson(inla_cloglike_cmd_tp cmd, double *theta, inla_cgeneric_data_tp *data,
                     int ny, double *y, int nx, double *x, double *result)
    {
        double *ret = NULL;
        double nu = theta ? exp(theta[0]) : NAN;

        switch (cmd) {
        case INLA_CLOGLIKE_INITIAL:
            /* the number of hyperparameters, then their initial values */
            ret = malloc(2 * sizeof(double));
            ret[0] = 1;
            ret[1] = 0.0;
            break;

        case INLA_CLOGLIKE_LOG_PRIOR:
            /* a N(0, 1) prior on log(nu) */
            ret = malloc(sizeof(double));
            ret[0] = -0.91893853320467274178 - 0.5 * theta[0] * theta[0];
            break;

        case INLA_CLOGLIKE_LOGLIKE:
            /* log P(Y = y[0]) at each linear predictor x[i] */
            for (int i = 0; i < nx; i++) {
                result[i] = com_logpmf(y[0], x[i], nu, com_log_normaliser(x[i], nu));
            }
            break;

        case INLA_CLOGLIKE_CDF:
            /* P(Y <= y[0]), for PIT values */
            for (int i = 0; i < nx; i++) {
                double log_z = com_log_normaliser(x[i], nu), p = 0.0;
                for (int k = 0; k <= (int) y[0]; k++) {
                    p += exp(com_logpmf(k, x[i], nu, log_z));
                }
                result[i] = p;
            }
            break;

        case INLA_CLOGLIKE_QUIT:
            break;
        }
        return ret;
    }

It is compiled against R-INLA’s `cgeneric.h`, which includes `omp.h`;
Apple’s compiler has none, and the code uses no OpenMP, so an empty one
will do.

``` r
build <- "build"
dir.create(build, showWarnings = FALSE)
file.copy("../compoisson.c", build, overwrite = TRUE)
```

    [1] TRUE

``` r
writeLines("", file.path(build, "omp.h"))
Sys.setenv(PKG_CPPFLAGS = paste0("-I", normalizePath(build), " -I", system.file("include", package = "INLA")))
shlib <- file.path(normalizePath(build), "compoisson.so")
status <- system2(file.path(R.home("bin"), "R"), c("CMD", "SHLIB", "-o", shlib, file.path(build, "compoisson.c")),
                  stdout = FALSE)
stopifnot(status == 0)
compoisson <- inla.cloglike.define(model = "inla_cloglike_compoisson", shlib = shlib)
```

## The fit

The response is passed as `inla.mdata`, and the family as `cloglike`
with its definition in `control.family`.

``` r
data <- list(Y = inla.mdata(d$y), x = d$x, z = d$z, g = d$g)
fit <- inla(Y ~ 1 + x + z + f(g, model = "iid"), family = "cloglike", data = data,
            control.family = list(cloglike = compoisson), control.predictor = list(compute = TRUE),
            control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE), control.inla = list(cmin = 0))
summary(fit)
```

    Time used:
        Pre = 0.754, Running = 2.32, Post = 0.0454, Total = 3.12 
    Fixed effects:
                  mean    sd 0.025quant 0.5quant 0.975quant   mode kld
    (Intercept)  1.113 0.055      1.003    1.114      1.220  1.114   0
    x            0.412 0.027      0.359    0.412      0.466  0.412   0
    z           -0.408 0.050     -0.506   -0.407     -0.310 -0.407   0

    Random effects:
      Name    Model
        g IID model

    Model hyperparameters:
                            mean    sd 0.025quant 0.5quant 0.975quant   mode
    Theta1 for INLA.Data1  0.759 0.096      0.567     0.76      0.947  0.764
    Precision for g       19.946 7.064      9.571    18.80     37.006 16.693

    Deviance Information Criterion (DIC) ...............: 911.15
    Deviance Information Criterion (DIC, saturated) ....: 346.30
    Effective number of parameters .....................: 26.07

    Watanabe-Akaike information criterion (WAIC) ...: 911.00
    Effective number of parameters .................: 23.86

    Marginal log-Likelihood:  -487.87 
    CPO, PIT is computed 
    Posterior summaries for the linear predictor and the fitted values are computed
    (Posterior marginals needs also 'control.compute=list(return.marginals.predictor=TRUE)')

R-INLA names the dispersion “Theta1 for INLA.Data1”, on the internal
scale: $\log\nu$. On the scale of $\nu$:

``` r
inla.zmarginal(inla.tmarginal(exp, fit$marginals.hyperpar[[1]]), silent = TRUE)[c("mean", "sd", "quant0.025", "quant0.975")]
```

    $mean
    [1] 2.146776

    $sd
    [1] 0.2056149

    $quant0.025
    [1] 1.766216

    $quant0.975
    [1] 2.573039

A Poisson model of the same counts overstates their variability, and
both criteria prefer the COM-Poisson:

``` r
fit_poisson <- inla(y ~ 1 + x + z + f(g, model = "iid"), family = "poisson", data = d,
                    control.compute = list(dic = TRUE, waic = TRUE), control.inla = list(cmin = 0))
rbind(compoisson = c(DIC = fit$dic$dic, WAIC = fit$waic$waic),
      poisson = c(DIC = fit_poisson$dic$dic, WAIC = fit_poisson$waic$waic))
```

                   DIC     WAIC
    compoisson 911.151 910.9987
    poisson    972.408 964.9246
