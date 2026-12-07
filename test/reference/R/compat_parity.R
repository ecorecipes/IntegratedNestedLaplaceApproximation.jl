## Bit-for-bit parity of INLACompat with R-INLA's own orderings (deterministic
## runs, see test/reference/README.md): BYM2 disease mapping of Germany's 544
## regions with PC priors, alone and with a scaled rw2 covariate effect, and
## the UK drivers' Poisson time series with a seat-belt effect, an rw2 or ar1
## trend and a seasonal(12) effect (12 missing responses). For each: the
## optimiser's trace, the mode and Hessian, the configurations (theta and
## log posteriors), the summaries, both marginal likelihoods, DIC and WAIC.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))
## The scale constants (inla.qinv, inla.qlogdet) run before inla() sets its options.
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE, safe = FALSE)
vig <- function(...) file.path("vignettes", ...)
germany <- read.csv(vig("44_disease_mapping", "germany.csv"))
edges <- read.csv(vig("44_disease_mapping", "germany_graph.csv"))
drivers <- read.csv(vig("30_seasonal_time_series", "drivers.csv"))
n <- nrow(germany)
W <- sparseMatrix(i = c(edges$i, edges$j), j = c(edges$j, edges$i), x = 1, dims = c(n, n))
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
bym2_hyper <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)),
                   phi = list(prior = "pc", param = c(0.5, 2 / 3)))
criteria <- list(dic = TRUE, waic = TRUE)
fit <- function(formula, family, data, ...) {
    r <- golden_inla(formula, family = family, data = data, ...,
                     control.predictor = list(compute = TRUE, link = 1), control.compute = criteria)
    out <- golden_extract(r)
    out[c("marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar",
          "summary_linear_predictor", "summary_fitted_values", "joint_hyper")] <- NULL
    out$mode$x <- NULL
    keep <- c("theta", "log_posterior", "log_posterior_orig")
    out$configs <- list(max_log_posterior = out$configs$max_log_posterior,
                        config = lapply(out$configs$config, function(k) k[keep]))
    out$dic <- out$dic[c("dic", "p.eff", "mean.deviance", "deviance.mean")]
    out$waic <- out$waic[c("waic", "p.eff")]
    out
}
output <- list(
    germany_bym2 = fit(Y ~ 1 + f(region, model = "bym2", graph = W, hyper = bym2_hyper),
                       "poisson", germany, E = E),
    germany_bym2_rw2 = fit(Y ~ 1 + f(region, model = "bym2", graph = W, hyper = bym2_hyper) +
                               f(x, model = "rw2", scale.model = TRUE, hyper = pc),
                           "poisson", germany, E = E),
    drivers_rw2 = fit(y ~ belt + f(trend, model = "rw2", scale.model = TRUE, hyper = pc) +
                          f(seasonal, model = "seasonal", season.length = 12, hyper = pc),
                      "poisson", drivers),
    drivers_ar1 = fit(y ~ belt + f(trend, model = "ar1", hyper = list(prec = pc$prec)) +
                          f(seasonal, model = "seasonal", season.length = 12, hyper = pc),
                      "poisson", drivers)
)
write_golden("compat_parity",
             inputs = list(germany = as.list(germany), germany_edges = as.list(edges), drivers = as.list(drivers)),
             output = output,
             description = "BYM2 (+ scaled rw2) on Germany and Poisson drivers with rw2/ar1 + seasonal(12)")
