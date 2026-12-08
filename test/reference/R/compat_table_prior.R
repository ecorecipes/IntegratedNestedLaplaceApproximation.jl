## Bit-for-bit parity of INLACompat with a `table:` prior as R-INLA reads it
## (deterministic runs, see test/reference/README.md): R writes the table as
## text with paste(), which keeps 15 significant digits, and R-INLA's R code
## reads it back with as.numeric(). Gaussian responses in five groups with an
## iid effect whose precision has a half-Cauchy prior on its standard
## deviation, tabulated on a grid of θ (vignette 06's prior, with simulated
## data). The inputs hold the table as R computed it, before the text. The
## optimiser's trace, the mode and Hessian, the configurations, the
## summaries, both marginal likelihoods, DIC and WAIC.
source(file.path("test", "reference", "R", "golden_io.R"))
inla.setOption(num.threads = "1:1", smtp = "taucs", internal.opt = FALSE, safe = FALSE)
set.seed(20261208)
d <- data.frame(g = rep(1:5, each = 4))
d$y <- 3 + rnorm(5, 0, 0.3)[d$g] + rnorm(nrow(d), 0, 0.2)
lambda <- 0.05
theta <- seq(-15, 25, by = 0.05)
sigma <- exp(-theta / 2)
logdens <- log(2 / (pi * lambda)) - log1p((sigma / lambda)^2) - theta / 2 - log(2)
prior <- paste("table:", paste(c(theta, logdens), collapse = " "))
r <- golden_inla(y ~ 1 + f(g, model = "iid", hyper = list(prec = list(prior = prior))), data = d,
                 control.compute = list(dic = TRUE, waic = TRUE))
out <- golden_extract(r)
out[c("marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar",
      "summary_linear_predictor", "summary_fitted_values", "joint_hyper")] <- NULL
out$mode$x <- NULL
keep <- c("theta", "log_posterior", "log_posterior_orig")
out$configs <- list(max_log_posterior = out$configs$max_log_posterior,
                    config = lapply(out$configs$config, function(k) k[keep]))
out$dic <- out$dic[c("dic", "p.eff", "mean.deviance", "deviance.mean")]
out$waic <- out$waic[c("waic", "p.eff")]
write_golden("compat_table_prior", inputs = list(data = as.list(d), theta = theta, logdens = logdens), output = out,
             description = "Gaussian with an iid effect and a half-Cauchy prior on its sd as a table: prior")
