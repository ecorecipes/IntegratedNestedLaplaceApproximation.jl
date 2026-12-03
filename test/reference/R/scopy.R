## scopy (M14): an iid effect and a copy of it scaled by a spline in a
## covariate, with R's basis W stored for the Julia tests. The spline
## coefficients get a normal prior: with the default laplace(0, 10) the
## posterior mode of weakly identified coefficients sits on the prior's cusp
## at 0, and R-INLA's reruns then differ by 10-20% of a posterior sd.
source(file.path("test", "reference", "R", "golden_io.R"))
set.seed(20261204)

m <- 30
z <- round(seq(0, 1, length.out = m) + runif(m, -0.01, 0.01), 3)
u <- rnorm(m, sd = 0.7)
beta <- 0.5 + sin(3 * z)
sc <- data.frame(a = c(rep(1:m, 2), rep(NA, 2 * m)), b = c(rep(NA, 2 * m), rep(1:m, 2)))
sc$y <- rpois(nrow(sc), exp(1 + ifelse(is.na(sc$a), beta[sc$b] * u[sc$b], u[sc$a])))
nbeta <- 5
W <- inla.scopy.define(nbeta)$W
r <- golden_inla(y ~ 1 + f(a, model = "iid") + f(b, scopy = "a", control.scopy = list(covariate = z, n = nbeta),
                           hyper = list(spline = list(prior = "normal", param = c(0, 10)))),
                 data = sc, family = "poisson")
write_golden("latent_scopy",
             inputs = list(data = as.list(sc), z = z, nbeta = nbeta, W = list(nrow = nbeta, ncol = nbeta, data = as.vector(W))),
             output = golden_extract(r),
             description = "Poisson, iid effect and a scopy of it with a 5-knot spline (normal(0, 10) spline prior)")
