## R's INLABMA (Bivand, Gómez-Rubio and Rue 2015; Gómez-Rubio and Rue 2018)
## on Gómez-Rubio's (2020, sections 11.4 to 11.6) proper CAR model of the
## North Carolina SIDS data (spData's sids.gpkg, CC0): SID74 ~ Poisson(EXP74
## exp(alpha + u)), u ~ N(0, (tau (I - rho W))^-1), W the binary adjacency
## matrix scaled by its largest eigenvalue. Conditional on rho the CAR term is
## a generic0 term with Cmatrix I - rho W, whose log marginal likelihood
## gains log|I - rho W| / 2.
##
## * bma: INLABMA() averages the fits on the book's grid of rho, 100 values
##   from 0.5 to 1 but the last, where I - W is singular and the posterior
##   density zero (and on every fourth value, and with its normal
##   approximation).
## * mh: INLAMH() samples rho by Metropolis-Hastings from 0.95 with the book's
##   logit-normal proposal and uniform prior, one fit per step. The proposal's
##   sd on the logit scale is 0.8 rather than the book's 0.15, for a chain
##   that mixes in 550 steps.
##
## The fits follow the golden protocol. The book's control.inla (tolerance
## 1e-20, h 1e-4) makes R-INLA 26.11.21's optimiser diverge or fail at most
## values of rho, so they keep R-INLA's defaults.
##
## Needs INLABMA (CRAN), spdep and sf. Run all parts, or those named:
##   Rscript test/reference/R/inlabma_sids.R bma mh
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages({
    library(INLABMA)
    library(Matrix)
    library(sf)
    library(spdep)
})

sids <- st_read(system.file("shapes/sids.gpkg", package = "spData"), quiet = TRUE)
sids$EXP74 <- sids$BIR74 * sum(sids$SID74) / sum(sids$BIR74)
W <- as(nb2mat(poly2nb(sids), style = "B"), "CsparseMatrix")
W <- W / max(eigen(W)$values)
d <- data.frame(SID74 = sids$SID74, EXP74 = sids$EXP74, CARidx = seq_len(nrow(sids)))

## The book's car.inla: the fit conditional on rho, its log marginal
## likelihoods corrected by log|I - rho W| / 2.
car_inla <- function(rho) {
    IrhoW <- Diagonal(nrow(W), x = 1) - rho * W
    res <- golden_inla(SID74 ~ 1 + f(CARidx, model = "generic0", Cmatrix = IrhoW), data = d,
                       family = "poisson", E = d$EXP74, control.compute = list(config = FALSE, mlik = TRUE),
                       rerun = FALSE)
    attr(res, "logdet") <- as.numeric(determinant(IrhoW)$modulus)
    res$mlik <- res$mlik + attr(res, "logdet") / 2
    res
}

## What the comparisons need of a fit: its corrected log marginal
## likelihoods and the correction, its mode and summaries.
fit_summary <- function(r) list(mlik = golden_vec(r$mlik), logdet = attr(r, "logdet"),
                                theta = golden_vec(r$mode$theta),
                                summary_fixed = golden_df(r$summary.fixed),
                                summary_hyperpar = golden_df(r$summary.hyperpar))

## INLABMA's results: rho's posterior, the averaged summaries and marginals.
bma_summary <- function(b) list(rho = list(mean = b$rho$mean, sd = b$rho$sd,
                                           quantiles = golden_vec(b$rho$quantiles),
                                           marginal = golden_marginals(b$rho$marginal)),
                                summary_fixed = golden_df(b$summary.fixed),
                                summary_hyperpar = golden_df(b$summary.hyperpar),
                                marginals_fixed = golden_marginals(b$marginals.fixed),
                                marginals_hyperpar = golden_marginals(b$marginals.hyperpar))

inputs <- list(data = as.list(d), W = golden_sparse(W))
parts <- list()

parts$bma <- function() {
    rho <- seq(0.5, 1, length.out = 100)[-100]
    fits <- lapply(rho, car_inla)
    sub <- seq(1, length(rho), by = 4)
    write_golden("inlabma_sids_bma",
                 inputs = c(inputs, list(rho = rho, subgrid = sub)),
                 output = list(fits = lapply(fits, fit_summary),
                               bma = bma_summary(INLABMA(fits, rho, log(1))),
                               bma_subgrid = bma_summary(INLABMA(fits[sub], rho[sub], log(1))),
                               bma_normal = bma_summary(INLABMA(fits, rho, log(1), usenormal = TRUE))),
                 description = "INLABMA over the book's grid of rho for the proper CAR model of the SIDS data")
}

parts$mh <- function() {
    sigma <- 0.8
    ## The fits keep only what the comparison needs.
    fit_mh <- function(d, x) {
        r <- car_inla(x)
        list(model.sim = list(summary.fixed = r$summary.fixed, summary.hyperpar = r$summary.hyperpar),
             mlik = r$mlik[1, 1])
    }
    ## The book's proposal and prior (logitnorm's rlogitnorm and dlogitnorm, written out).
    rq <- function(x) plogis(rnorm(1, qlogis(x), sigma))
    dq <- function(x, y, log = TRUE) {
        v <- dnorm(qlogis(y), qlogis(x), sigma, log = TRUE) - log(y * (1 - y))
        if (log) v else exp(v)
    }
    prior <- function(rho, log = TRUE) dunif(rho, log = log)
    ## INLAMH's counts: a short chain shows what n.sim, n.burnin and n.thin give.
    set.seed(1)
    calls <- 0
    counted <- function(d, x) { calls <<- calls + 1; fit_mh(d, x) }
    short <- INLAMH(d, counted, 0.95, rq, dq, prior, n.sim = 3, n.burnin = 2, n.thin = 2)
    message("INLAMH(n.sim = 3, n.burnin = 2, n.thin = 2): ", calls, " fits, ", length(short$b.sim),
            " draws, ", length(short$acc.sim), " acceptances")
    set.seed(20261204)
    n <- 500
    mh <- INLAMH(d, fit_mh, 0.95, rq, dq, prior, n.sim = n, n.burnin = 50, n.thin = 1)
    ## model.sim holds what fit_mh returned at each kept draw.
    fits <- lapply(mh$model.sim, function(m) m$model.sim)
    write_golden("inlabma_sids_mh",
                 inputs = c(inputs, list(init = 0.95, sigma = sigma, n_sim = n, n_burnin = 50, n_thin = 1)),
                 output = list(rho = unlist(mh$b.sim), accepted = as.numeric(mh$acc.sim),
                               fixed_mean = sapply(fits, function(m) m$summary.fixed$mean),
                               fixed_sd = sapply(fits, function(m) m$summary.fixed$sd),
                               hyper_mean = sapply(fits, function(m) m$summary.hyperpar$mean),
                               hyper_sd = sapply(fits, function(m) m$summary.hyperpar$sd)),
                 description = "INLAMH for rho of the proper CAR model of the SIDS data")
}

which <- commandArgs(trailingOnly = TRUE)
if (length(which) == 0) which <- names(parts)
for (name in which) parts[[name]]()
