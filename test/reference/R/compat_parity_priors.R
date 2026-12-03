## Bit-for-bit parity of INLACompat with R-INLA's priors as its build
## evaluates them (deterministic runs, see test/reference/README.md): Poisson
## counts with an ar1 effect whose lag-one correlation has a pc.cor1(0.5, 0.7)
## prior, which R-INLA solves for its rate at every evaluation (the data of
## the prior_pc_cor1 golden). The optimiser's trace, the mode and Hessian, the
## configurations, the summaries, both marginal likelihoods, DIC and WAIC.
source(file.path("test", "reference", "R", "golden_io.R"))
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE, safe = FALSE)
g <- jsonlite::fromJSON(file.path("test", "reference", "golden", "prior_pc_cor1.json"))
ar <- data.frame(t = g$inputs$data$t, y = g$inputs$data$y)
r <- golden_inla(y ~ 1 + f(t, model = "ar1", hyper = list(rho = list(prior = "pc.cor1", param = c(0.5, 0.7)))),
                 data = ar, family = "poisson", control.compute = list(dic = TRUE, waic = TRUE))
out <- golden_extract(r)
out[c("marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar",
      "summary_linear_predictor", "summary_fitted_values", "joint_hyper")] <- NULL
out$mode$x <- NULL
keep <- c("theta", "log_posterior", "log_posterior_orig")
out$configs <- list(max_log_posterior = out$configs$max_log_posterior,
                    config = lapply(out$configs$config, function(k) k[keep]))
out$dic <- out$dic[c("dic", "p.eff", "mean.deviance", "deviance.mean")]
out$waic <- out$waic[c("waic", "p.eff")]
write_golden("compat_parity_priors", inputs = list(pc_cor1 = as.list(ar)), output = list(pc_cor1 = out),
             description = "Poisson with an ar1 effect and a pc.cor1(0.5, 0.7) prior on its correlation")
