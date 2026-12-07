## Bit-for-bit parity of INLACompat with R-INLA on binomial data with the logit
## link (deterministic runs, see test/reference/README.md): the Tokyo rainfall
## data (rain on each calendar day of two years, Ntrials 2, or 1 for 29
## February), with a cyclic rw2 or rw1 effect of the day (scale.model, PC
## prior) and no intercept. For each: the optimiser's trace, the mode and
## Hessian, the configurations, the summaries (fitted values with link = 1),
## both marginal likelihoods, DIC and WAIC.
source(file.path("test", "reference", "R", "golden_io.R"))
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE, safe = FALSE)
tokyo <- read.csv(file.path("vignettes", "30_seasonal_time_series", "tokyo.csv"))
pc <- list(prec = list(prior = "pc.prec", param = c(1, 0.01)))
fit <- function(formula) {
    r <- golden_inla(formula, family = "binomial", Ntrials = n, data = tokyo,
                     control.predictor = list(compute = TRUE, link = 1),
                     control.compute = list(dic = TRUE, waic = TRUE))
    out <- golden_extract(r)
    out[c("marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar",
          "summary_linear_predictor", "joint_hyper")] <- NULL
    out$mode$x <- NULL
    keep <- c("theta", "log_posterior", "log_posterior_orig")
    out$configs <- list(max_log_posterior = out$configs$max_log_posterior,
                        config = lapply(out$configs$config, function(k) k[keep]))
    out$dic <- out$dic[c("dic", "p.eff", "mean.deviance", "deviance.mean")]
    out$waic <- out$waic[c("waic", "p.eff")]
    out
}
output <- list(
    tokyo_rw2 = fit(y ~ -1 + f(time, model = "rw2", cyclic = TRUE, scale.model = TRUE, hyper = pc)),
    tokyo_rw1 = fit(y ~ -1 + f(time, model = "rw1", cyclic = TRUE, scale.model = TRUE, hyper = pc))
)
write_golden("compat_parity_binomial", inputs = list(tokyo = as.list(tokyo)), output = output,
             description = "Tokyo rainfall: binomial (logit) with a cyclic, scaled rw2 or rw1 effect")
