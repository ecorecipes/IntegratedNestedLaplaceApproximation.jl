## R-INLA's Knorr-Held space-time interactions (inla.knmodels; Knorr-Held,
## 2000) on the design of its example: a 4 x 5 lattice of areas (rook
## neighbours), 10 times, Poisson counts sampled by inla.knmodels.sample,
## with expected counts e (the example passes E = dat$E, which is NULL). All
## ten interaction types, each with a bym2 effect of time (on the path graph)
## and of space. Recorded: the data, the graph, and each fit's summaries,
## linear combinations, mode and marginal likelihoods; for
## inla.knmodels.sample, the eigenvalues of the scaled structure matrices and
## the variances of 4000 draws of the type 2 and type 4 interactions (R's
## random numbers cannot be reproduced, their distribution can).
## Deterministic, TAUCS.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))

xy <- as.matrix(expand.grid(x = 0:3, y = 0:4))
n <- nrow(xy)
jj <- lapply(1:n, function(i) which(sqrt((xy[i, 1] - xy[, 1])^2 + (xy[i, 2] - xy[, 2])^2) == 1))
graph <- sparseMatrix(rep(1:n, lengths(jj)), unlist(jj), x = 1, dims = c(n, n))
m <- 10
set.seed(20261201)
dat <- INLA::inla.knmodels.sample(graph, m = m, tau.t = 2, tau.s = 2, tau.st = 3)
nd <- length(dat$x$eta)
dat$e <- runif(nd, 0.9, 1.1) * rgamma(n, 40, 2)
dat$y <- rpois(nd, dat$e * exp(dat$x$eta - 3))
tgraph <- sparseMatrix(i = c(2:m, 1:(m - 1)), j = c(1:(m - 1), 2:m), x = 1)
d <- list(time = dat$time, space = dat$space, spacetime = dat$spacetime, y = dat$y, e = dat$e)

## inla.knmodels reads control.st from its call, so it is called here, not
## through golden_inla; the golden protocol's options go to inla() through it.
res <- INLA::inla.knmodels(y ~ f(time, model = "bym2", graph = tgraph) + f(space, model = "bym2", graph = graph),
                           data = d, family = "poisson", E = e,
                           control.st = list(time = time, space = space, spacetime = spacetime, graph = graph,
                                             type = c(1:4, "2c", "3c", "4c", "2d", "3d", "4d")),
                           control.compute = list(config = TRUE, internal.opt = FALSE, smtp = "taucs"),
                           control.inla = list(cmin = 0), num.threads = "1:1", safe = FALSE)

## The summaries, modes and marginal likelihoods.
extract <- function(r) {
    out <- golden_extract(r)
    out[c("configs", "marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar",
          "summary_linear_predictor", "summary_fitted_values")] <- NULL
    out$lincomb_names <- rownames(r$summary.lincomb.derived)
    out
}

## inla.knmodels.sample's structure matrices, as it scales them, and draws.
R.t <- INLA::inla.scale.model(crossprod(diff(Diagonal(m))), constr = list(A = matrix(1, 1, m), e = 0))
R.s <- INLA::inla.scale.model(Diagonal(n, colSums(INLA::inla.graph2matrix(graph))) - INLA::inla.graph2matrix(graph),
                              constr = list(A = matrix(1, 1, n), e = 0))
ev.t <- eigen(as.matrix(R.t))
ev.s <- eigen(as.matrix(R.s))
draws <- function(type, N = 4000) {
    x <- replicate(N, INLA::inla.knmodels.sample(m = m, type = type, tau.t = 2, phi.t = 0.6, tau.s = 0.5,
                                                 phi.s = 0.8, tau.st = 3, ev.t = ev.t, ev.s = ev.s)$x[
        c("time", "space", "spacetime")])
    list(N = N, time = apply(simplify2array(x["time", ]), 1, var), space = apply(simplify2array(x["space", ]), 1, var),
         spacetime = apply(simplify2array(x["spacetime", ]), 1, var))
}
set.seed(20261202)
sample <- list(eigenvalues_t = ev.t$values, eigenvalues_s = ev.s$values, type2 = draws(2), type4 = draws(4))

write_golden("knmodels",
             inputs = list(graph = golden_matrix(as.matrix(graph)), time = d$time, space = d$space,
                           spacetime = d$spacetime, y = d$y, e = d$e, m = m),
             output = c(lapply(res, extract), list(sample = sample)),
             description = "R-INLA's inla.knmodels: the ten Knorr-Held interaction types; inla.knmodels.sample")
