## ar1's third hyperparameter, the mean (theta3, fixed at 0 by default):
## free, as for the level of the log variance of a stochastic volatility
## model (Ravishanker, Raman and Soyer 2022, ch. 10), free with another prior
## and initial value on replicated Poisson counts, and fixed at another value.
## Inputs are exact in R-INLA's 7-digit files; the goldens leave out the stored
## configurations, which the tests do not use.
##
## Run all models, or only those named on the command line:
##   Rscript test/reference/R/ar1_mean.R stochvol
source(file.path("test", "reference", "R", "golden_io.R"))

models <- list()

## Stochastic volatility, Ravishanker, Raman and Soyer's simulated example
## (2022, section 10.2.1) on 400 days: r_t = exp(h_t / 2) e_t, h an AR(1)
## around mu = -2 with phi = 0.9, its precision's prior loggamma(1, 1e-4).
## Without the configurations and the latent marginals, to keep the file small.
models$stochvol <- function() {
    set.seed(1234)
    n <- 400
    phi <- 0.9
    mu <- -2
    h <- rep(mu, n)
    for (i in 2:n) h[i] <- mu + phi * (h[i - 1] - mu) + rnorm(1, 0, sqrt(0.25))
    d <- data.frame(time = 1:n, ret = signif(exp(h / 2) * rnorm(n), 6))
    hyper <- list(prec = list(param = c(1, 0.0001)), mean = list(fixed = FALSE))
    r <- golden_inla(ret ~ 0 + f(time, model = "ar1", hyper = hyper), data = d, family = "stochvol",
                     control.compute = list(config = FALSE))
    out <- golden_extract(r)
    out$marginals_random <- NULL
    write_golden("ar1_mean_stochvol",
                 inputs = list(data = as.list(d),
                               formula = paste("ret ~ 0 + f(time, model = \"ar1\", hyper = list(prec = list(param =",
                                               "c(1, 0.0001)), mean = list(fixed = FALSE)))"),
                               family = "stochvol"),
                 output = out,
                 description = "stochvol with an AR(1) log volatility whose mean is free (RRS section 10.2.1, n = 400)")
}

## Poisson counts, two replicates of an AR(1) with a free mean, its prior
## N(1, precision 0.5) and initial value 0.5.
models$replicate <- function() {
    set.seed(20261205)
    m <- 40
    x <- c(as.numeric(arima.sim(list(ar = 0.8), n = m, sd = 0.5)),
           as.numeric(arima.sim(list(ar = 0.8), n = m, sd = 0.5)))
    d <- data.frame(t = rep(1:m, 2), r = rep(1:2, each = m))
    d$y <- rpois(2 * m, exp(1.5 + x))
    hyper <- list(mean = list(fixed = FALSE, initial = 0.5, prior = "normal", param = c(1, 0.5)))
    r <- golden_inla(y ~ 0 + f(t, model = "ar1", replicate = r, hyper = hyper), data = d, family = "poisson",
                     control.compute = list(config = FALSE))
    write_golden("ar1_mean_replicate",
                 inputs = list(data = as.list(d),
                               formula = paste("y ~ 0 + f(t, model = \"ar1\", replicate = r, hyper = list(mean =",
                                               "list(fixed = FALSE, initial = 0.5, prior = \"normal\",",
                                               "param = c(1, 0.5))))"),
                               family = "poisson"),
                 output = golden_extract(r),
                 description = "Poisson counts, replicated AR(1) with a free mean, prior N(1, 0.5), initial 0.5")
}

## Gaussian data, an AR(1) whose mean is fixed at 1.5 (beside an intercept).
models$fixed <- function() {
    set.seed(20261206)
    k <- 40
    x <- round(rnorm(k), 4)
    a <- as.numeric(arima.sim(list(ar = 0.7), n = k))
    d <- data.frame(t = 1:k, x = x, y = round(0.5 + 0.3 * x + 1.5 + a + rnorm(k, sd = 0.5), 4))
    hyper <- list(mean = list(initial = 1.5, fixed = TRUE))
    r <- golden_inla(y ~ 1 + x + f(t, model = "ar1", hyper = hyper), data = d, family = "gaussian",
                     control.compute = list(config = FALSE))
    write_golden("ar1_mean_fixed",
                 inputs = list(data = as.list(d),
                               formula = paste("y ~ 1 + x + f(t, model = \"ar1\",",
                                               "hyper = list(mean = list(initial = 1.5, fixed = TRUE)))"),
                               family = "gaussian"),
                 output = golden_extract(r),
                 description = "Gaussian data, an AR(1) whose mean is fixed at 1.5")
}

which <- commandArgs(trailingOnly = TRUE)
if (length(which) == 0) which <- names(models)
for (name in which) models[[name]]()
