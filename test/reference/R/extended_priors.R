## Hyperpriors ported in M14: pc.cor1, logtnormal, logflat, logiflat and
## laplace. Poisson data where possible, so that per-theta log posteriors are
## free of R-INLA's Gaussian-likelihood stencil noise.
source(file.path("test", "reference", "R", "golden_io.R"))
set.seed(20261202)

## pc.cor1 on the lag-one correlation of an ar1 (Poisson counts).
k <- 50
x <- as.numeric(arima.sim(list(ar = 0.9), k))
ar <- data.frame(t = 1:k, y = rpois(k, exp(1 + 0.5 * x)))
r <- golden_inla(y ~ 1 + f(t, model = "ar1", hyper = list(rho = list(prior = "pc.cor1", param = c(0.5, 0.7)))),
                 data = ar, family = "poisson")
write_golden("prior_pc_cor1", inputs = list(data = as.list(ar), u = 0.5, alpha = 0.7),
             output = golden_extract(r), description = "Poisson, ar1 with a pc.cor1(0.5, 0.7) prior on rho")

## logtnormal and laplace on the precision of an iid effect (Poisson counts).
m <- 15
u <- rnorm(m, sd = 0.6)
iid <- data.frame(g = rep(1:m, 3))
iid$y <- rpois(nrow(iid), exp(1 + u[iid$g]))
iid_inputs <- list(data = as.list(iid))
r <- golden_inla(y ~ 1 + f(g, model = "iid", hyper = list(prec = list(prior = "logtnormal", param = c(0.5, 2)))),
                 data = iid, family = "poisson")
write_golden("prior_logtnormal", inputs = c(iid_inputs, list(mean = 0.5, precision = 2)),
             output = golden_extract(r), description = "Poisson, iid with a logtnormal(0.5, 2) prior on the precision")
## (the Laplace density's cusp is kept away from the posterior mode, where
## finite-difference Hessians would straddle it)
r <- golden_inla(y ~ 1 + f(g, model = "iid", hyper = list(prec = list(prior = "laplace", param = c(3, 0.5)))),
                 data = iid, family = "poisson")
write_golden("prior_laplace", inputs = c(iid_inputs, list(mean = 3, precision = 0.5)),
             output = golden_extract(r), description = "Poisson, iid with a laplace(3, 0.5) prior on the log precision")
## logiflat (flat on the variance) on the iid precision.
r <- golden_inla(y ~ 1 + f(g, model = "iid", hyper = list(prec = list(prior = "logiflat", param = numeric(0)))),
                 data = iid, family = "poisson")
write_golden("prior_logiflat", inputs = iid_inputs, output = golden_extract(r),
             description = "Poisson, iid with a logiflat prior on the precision")

## logflat (flat on the precision) on a Gaussian observation precision, where
## the posterior is proper (R-INLA's exp(theta) log density included).
n <- 60
gd <- data.frame(x = round(runif(n), 3))
gd$y <- round(1 + gd$x + rnorm(n, sd = 0.6), 4)
r <- golden_inla(y ~ 1 + x, data = gd, family = "gaussian",
                 control.family = list(hyper = list(prec = list(prior = "logflat", param = numeric(0)))))
write_golden("prior_logflat", inputs = list(data = as.list(gd)), output = golden_extract(r),
             description = "Gaussian regression with a logflat prior on the observation precision")
