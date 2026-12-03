## R-INLA's functions of its PC priors on the user scale (inla.pc.[dpq]*,
## inla.prw2.[dpq]range, inla.pc.ar.dpacf): log densities, distribution
## functions and quantiles at fixed points, for the package's UserScale and
## PCPacf distributions (test/latent/test_pc_prior_functions.jl).
##
##   Rscript test/reference/R/pc_prior_functions.R
source(file.path("test", "reference", "R", "golden_io.R"))

ps <- c(0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
priors <- list()
prior <- function(name, x, logd, p, q, params) {
    priors[[name]] <<- list(x = x, logd = logd, p = p, q = q, params = params)
}

x <- c(0.01, 0.1, 0.5, 1, 2, 10, 100)
prior("prec", x, inla.pc.dprec(x, u = 1, alpha = 0.01, log = TRUE), inla.pc.pprec(x, u = 1, alpha = 0.01),
      inla.pc.qprec(ps, u = 1, alpha = 0.01), list(u = 1, alpha = 0.01))

x <- c(-0.99, -0.5, -0.1, 0.001, 0.1, 0.5, 0.9, 0.999)
prior("cor0", x, inla.pc.dcor0(x, u = 0.5, alpha = 0.5, log = TRUE), inla.pc.pcor0(x, u = 0.5, alpha = 0.5),
      inla.pc.qcor0(ps, u = 0.5, alpha = 0.5), list(u = 0.5, alpha = 0.5))

x <- c(-0.99, -0.5, 0, 0.3, 0.7, 0.9, 0.99)
lambda.cor1 <- INLA:::inla.pc.cor1.lambda(0.5, 0.7)
prior("cor1", x, inla.pc.dcor1(x, u = 0.5, alpha = 0.7, log = TRUE), inla.pc.pcor1(x, u = 0.5, alpha = 0.7),
      inla.pc.qcor1(ps, u = 0.5, alpha = 0.7), list(u = 0.5, alpha = 0.7, lambda = lambda.cor1))

x <- c(2.5, 3, 5, 8, 9, 10, 20, 100)
prior("dof", x, inla.pc.ddof(x, lambda = 0.5, log = TRUE), NULL, NULL, list(lambda = 0.5))

x <- c(0.1, 0.5, 0.9, 1, 1.1, 2, 5, 20)
prior("alphaw", x, inla.pc.dalphaw(x, lambda = 5, log = TRUE), inla.pc.palphaw(x, lambda = 5),
      inla.pc.qalphaw(ps, lambda = 5), list(lambda = 5))

x <- c(0.001, 0.05, 0.1, 0.3, 0.5, 0.9)
prior("gevtail", x, inla.pc.dgevtail(x, lambda = 7, log = TRUE), inla.pc.pgevtail(x, lambda = 7),
      inla.pc.qgevtail(ps, lambda = 7), list(lambda = 7))

x <- c(0.01, 0.1, 0.5, 1, 2, 10)
prior("gamma", x, inla.pc.dgamma(x, lambda = 1, log = TRUE), inla.pc.pgamma(x, lambda = 1),
      inla.pc.qgamma(ps, lambda = 1), list(lambda = 1))

x <- c(0.2, 0.5, 0.9, 1.1, 2, 5)
prior("gammacount", x, inla.pc.dgammacount(x, lambda = 1, log = TRUE), inla.pc.pgammacount(x, lambda = 1),
      inla.pc.qgammacount(ps, lambda = 1), list(lambda = 1))

x <- c(-0.9, -0.5, -0.1, 0.05, 0.3, 0.8)
prior("sn", x, inla.pc.dsn(x, lambda = 40, log = TRUE), inla.pc.psn(x, lambda = 40), inla.pc.qsn(ps, lambda = 40),
      list(lambda = 40))

x <- c(1, 3, 10, 30, 100, 1000)
param <- c(10, 0.5, 1, 0.8)
prior("prw2_range", x, log(inla.prw2.drange(x, param)), inla.prw2.prange(x, param), inla.prw2.qrange(ps, param),
      list(range0 = param[1], alpha = param[2], h = param[3], lambda = param[4]))

pacf <- list(
    list(pac = 0.3, lambda = 2),
    list(pac = c(0.4, -0.2), lambda = 1),
    list(pac = c(0.1, -0.5, 0.8), lambda = 0.5))
for (k in seq_along(pacf)) {
    pacf[[k]]$logd <- inla.pc.ar.dpacf(pacf[[k]]$pac, lambda = pacf[[k]]$lambda, log = TRUE)
}

write_golden("pc_prior_functions", inputs = list(probabilities = ps), output = list(priors = priors, pacf = pacf),
             description = "R-INLA's PC prior functions on the user scale: log densities, distribution functions and quantiles")
