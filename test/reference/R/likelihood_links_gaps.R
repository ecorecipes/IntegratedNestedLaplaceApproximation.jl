## The links of R-INLA's families that its program can fit and the package
## lacked, and iidgamma: the quantile links of xpoisson, xbinomial (also its
## population quantile link) and exppower, the loga link of iidlogitbeta, and
## iidgamma with its hyperparameters fixed (also with R-INLA's VB correction of
## the means: iidgamma_vb). One golden file per model, named
## family_<name>, with DIC, WAIC and CPO/PIT. Inputs are exact in R-INLA's
## 7-digit files (covariates to 4 decimals, continuous responses to 6
## significant digits).
##
## inla.models() also lists the quantile link for nbinomial, cennbinomial2,
## 0poisson and 0poissonS, and the population quantile link for 0poissonS,
## but the inla program aborts for them (inla-parse.c, Assert in the QUANTILE
## and PQUANTILE switches), so they have no goldens.
##
## Run all models, or only those named on the command line:
##   Rscript test/reference/R/likelihood_links_gaps.R xpoisson_quantile iidgamma
source(file.path("test", "reference", "R", "golden_io.R"))

criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)

covariates <- function(seed, n = 60) {
    set.seed(seed)
    data.frame(x = round(rnorm(n), 4), g = rep(1:5, length.out = n))
}
group_effect <- c(-0.3, 0.2, 0.1, -0.1, 0.25)

## A golden of a model with data columns in `d` (and possibly a response
## object, given in `data`).
family_golden <- function(name, formula, family, d, description, data = d, ...) {
    r <- golden_inla(formula, family = family, data = data, control.compute = criteria, ...)
    write_golden(paste0("family_", name),
                 inputs = list(data = as.list(d), formula = paste(deparse(formula), collapse = ""), family = family),
                 output = golden_extract(r), description = description)
}

quantile_link <- function(alpha, model = "quantile") list(control.link = list(model = model, quantile = alpha))

models <- list()

## ---------------------------------------------------------------------------
## xpoisson (R-INLA's Poisson log-likelihood without its check that the
## responses are integers) with the Poisson's quantile link: the rate is the
## upper alpha-quantile of Gamma(exp(eta) + 1, 1), from a normal
## approximation above shape 400 (link_qpoisson).

models$xpoisson_quantile <- function() {
    d <- covariates(2501)
    n <- nrow(d)
    d$E <- round(runif(n, 0.5, 2), 4)
    d$y <- rpois(n, d$E * exp(0.8 + 0.4 * d$x + group_effect[d$g])) + rep(c(0, 0, 0, 0.5), length.out = n)
    family_golden("xpoisson_quantile", y ~ 1 + x + f(g, model = "iid"), "xpoisson", d,
                  "xpoisson with E, an iid group effect, every fourth response non-integer, the quantile link (alpha = 0.75)",
                  E = E, control.family = quantile_link(0.75))
}

## Rates around 400, on both sides of the switch to the normal approximation.
models$xpoisson_quantile_large <- function() {
    d <- covariates(2502)
    d$y <- rpois(nrow(d), exp(6 + 0.3 * d$x))
    family_golden("xpoisson_quantile_large", y ~ 1 + x, "xpoisson", d,
                  "xpoisson with rates around 400 and the quantile link (alpha = 0.5)",
                  control.family = quantile_link(0.5))
}

## ---------------------------------------------------------------------------
## xbinomial (the binomial with its probability scaled by `scale`) with the
## binomial's quantile links (link_qbinomial, link_pqbinomial).

models$xbinomial_quantile <- function() {
    d <- covariates(2503)
    n <- nrow(d)
    d$Ntrials <- sample(5:15, n, replace = TRUE)
    d$s <- round(runif(n, 0.6, 1), 4)
    d$y <- rbinom(n, d$Ntrials, d$s * plogis(0.3 + 0.6 * d$x))
    family_golden("xbinomial_quantile", y ~ 1 + x, "xbinomial", d,
                  "xbinomial with scale and the quantile link (alpha = 0.9)",
                  Ntrials = Ntrials, scale = s, control.family = quantile_link(0.9))
}

models$xbinomial_pquantile <- function() {
    d <- covariates(2504)
    n <- nrow(d)
    d$Ntrials <- sample(5:15, n, replace = TRUE)
    d$y <- rbinom(n, d$Ntrials, plogis(-0.2 + 0.6 * d$x + group_effect[d$g]))
    family_golden("xbinomial_pquantile", y ~ 1 + x + f(g, model = "iid"), "xbinomial", d,
                  "xbinomial with an iid group effect and the population quantile link (alpha = 0.25)",
                  Ntrials = Ntrials, control.family = quantile_link(0.25, "pquantile"))
}

## ---------------------------------------------------------------------------
## exppower with the quantile link: the location is eta less the
## alpha-quantile of the centred exponential power distribution
## (link_qexppower), above and below the median.

exppower_golden <- function(name, seed, alpha) {
    d <- covariates(seed)
    n <- nrow(d)
    d$s <- round(runif(n, 0.5, 2), 4)
    d$y <- signif(1 + 0.5 * d$x + rnorm(n) / sqrt(4 * d$s), 6)
    family_golden(name, y ~ 1 + x, "exppower", d,
                  sprintf("exppower with scale and the quantile link (alpha = %g)", alpha),
                  scale = s, control.family = quantile_link(alpha))
}
models$exppower_quantile <- function() exppower_golden("exppower_quantile", 2505, 0.75)
models$exppower_quantile_low <- function() exppower_golden("exppower_quantile_low", 2508, 0.2)

## ---------------------------------------------------------------------------
## Densities of the linear predictor, as second likelihoods: the effect u has
## a nearly flat iid prior and the density of the second block.

joint_effect <- list(prec = list(initial = -10, fixed = TRUE))

## A binomial with a covariate and a logit-beta effect under the loga link
## (a = 0.5): p = loga^-1(u) ~ Beta(a, b), from R-INLA's table of the link.
models$iidlogitbeta_loga <- function() {
    d <- covariates(2507)
    n <- nrow(d)
    d$Ntrials <- sample(3:8, n, replace = TRUE)
    p <- rbeta(n, 2, 3)
    d$y <- rbinom(n, d$Ntrials, plogis(0.5 * d$x + log(p / (1 - p)^0.5)))
    Y <- matrix(NA, 2 * n, 2)
    Y[1:n, 1] <- d$y
    Y[n + 1:n, 2] <- 0
    data <- list(Y = Y, xx = c(d$x, rep(NA, n)), u = c(1:n, 1:n), N = c(d$Ntrials, rep(NA, n)))
    family_golden("iidlogitbeta_loga", Y ~ -1 + xx + f(u, model = "iid", hyper = joint_effect),
                  c("binomial", "iidlogitbeta"), d,
                  "binomial counts with an iid logit-beta effect under the loga link (a = 0.5)",
                  data = data, Ntrials = N,
                  control.family = list(list(), list(control.link = list(model = "loga", a = 0.5))))
}

## Poisson counts with a gamma effect: u + 1 ~ Gamma(2, 2 w) (an offset of 1
## on the second block). R-INLA cannot fit iidgamma with free hyperparameters
## (its normalising constant has the wrong sign and the program aborts), so
## shape and rate are fixed, at exp(0.7): R-INLA writes initial values to its
## ini file with 7 significant digits. Without the offset the latent field would
## start at 0, below R-INLA's support bound FLT_EPSILON, where its quadratic
## penalty holds it; R-INLA's VB correction diverges for this model, so it is
## off.
iidgamma_data <- function() {
    d <- covariates(2506, n = 40)
    n <- nrow(d)
    d$w <- round(runif(n, 0.5, 2), 4)
    u <- rgamma(n, shape = 2, rate = 2 * d$w) - 1
    d$y <- rpois(n, exp(0.4 * d$x + u))
    Y <- matrix(NA, 2 * n, 2)
    Y[1:n, 1] <- d$y
    Y[n + 1:n, 2] <- 0
    list(d = d, data = list(Y = Y, xx = c(d$x, rep(NA, n)), u = c(1:n, 1:n), w = c(rep(1, n), d$w),
                            off = c(rep(0, n), rep(1, n))))
}
iidgamma_fixed <- list(theta1 = list(initial = 0.7, fixed = TRUE), theta2 = list(initial = 0.7, fixed = TRUE))

models$iidgamma <- function() {
    m <- iidgamma_data()
    family_golden("iidgamma", Y ~ -1 + xx + f(u, model = "iid", hyper = joint_effect),
                  c("poisson", "iidgamma"), m$d,
                  "Poisson counts with an iid gamma effect (iidgamma as the second likelihood, log shape and log rate fixed at 0.7, scale w, offset 1)",
                  data = m$data, scale = w, offset = off,
                  control.family = list(list(), list(hyper = iidgamma_fixed)),
                  control.inla = list(control.vb = list(enable = FALSE)))
}

## The same model with R-INLA's VB correction of the means, with iter.max 24,
## 25 (the default) and 26 (R-INLA bug 139, docs/src/upstream_fixes.md): the
## correction does not converge in them, and R-INLA with the fork's fixes 137
## and 139 drops it, with a warning, where it kept the last iterate (5 sds off
## with 25 iterations, at the mode with 24 or 26). Each fit with the number of
## corrections the log reports aborted.
models$iidgamma_vb <- function() {
    m <- iidgamma_data()
    fit <- function(iter.max) {
        r <- golden_inla(Y ~ -1 + xx + f(u, model = "iid", hyper = joint_effect), family = c("poisson", "iidgamma"),
                         data = m$data, scale = w, offset = off, control.compute = criteria,
                         control.family = list(list(), list(hyper = iidgamma_fixed)),
                         control.inla = list(control.vb = list(enable = TRUE, verbose = TRUE, iter.max = iter.max)))
        out <- golden_extract(r)
        out$vb_aborted <- length(grep("is aborted", r$logfile))
        out$vb_steps <- golden_vec(as.numeric(sub(".*max\\(dx/sd\\)\\[([^]]*)\\].*", "\\1",
                                                  grep("max\\(dx/sd\\)", r$logfile, value = TRUE))))
        out
    }
    write_golden("family_iidgamma_vb",
                 inputs = list(data = as.list(m$d), family = c("poisson", "iidgamma"), iter_max = c(24, 25, 26)),
                 output = list(iter24 = fit(24), iter25 = fit(25), iter26 = fit(26)),
                 description = paste("iidgamma's model with R-INLA's VB correction of the means, iter.max 24, 25 and 26",
                                     "(R-INLA bug 139): unconverged, the correction is dropped"))
}

selected <- commandArgs(trailingOnly = TRUE)
if (length(selected) == 0) selected <- names(models)
unknown <- setdiff(selected, names(models))
if (length(unknown) > 0) stop("unknown models: ", paste(unknown, collapse = ", "))
for (name in selected) {
    message("== ", name)
    res <- try(models[[name]]())
    if (inherits(res, "try-error")) message("FAILED: ", name)
}
