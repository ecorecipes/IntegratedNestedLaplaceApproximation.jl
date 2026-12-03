## R-INLA's sparse Cholesky stages under smtp = "taucs" for the
## poisson_iid_rw1 model (deterministic runs): a fit with configurations,
## and for three configurations' Q (the mode's, the first and the last) the
## solves of L x = b (forward), Lᵀ x = b (backward) and Q x = b for the
## identity (solve, all columns at once; solve1, one at a time), Q⁻¹ on the
## graph without and with the rw1 sum-to-zero constraint, log|Q| without and
## with it, and the reordering of the graph.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))
set.seed(20261125)
n <- 20
d <- data.frame(
    t = 1:n,
    g = rep(1:4, length.out = n),
    x = round(rnorm(n), 4),
    E = round(runif(n, 0.5, 2), 4)
)
eta <- 0.3 + 0.5 * d$x + c(-0.4, 0.1, 0.2, 0.1)[d$g] + sin(d$t / 3)
d$y <- rpois(n, d$E * exp(eta))
r <- golden_inla(y ~ 1 + x + f(g, model = "iid") + f(t, model = "rw1"),
                 family = "poisson", E = E, data = d)
cf <- r$misc$configs
inla.setOption(smtp = "taucs", num.threads = "1:1")
constr <- list(A = cf$constr$A, e = cf$constr$e)
lp <- sapply(cf$config, function(k) k$log.posterior.orig)
picks <- unique(c(which.max(lp), 1L, cf$nconfig))
I <- diag(cf$n)
stages <- lapply(picks, function(k) {
    Q <- cf$config[[k]]$Q
    list(
        config = k,
        Q = golden_sparse(Q, upper = TRUE),
        forward = golden_matrix(inla.qsolve(Q, I, reordering = "metis", method = "forward")),
        backward = golden_matrix(inla.qsolve(Q, I, reordering = "metis", method = "backward")),
        solve = golden_matrix(inla.qsolve(Q, I, reordering = "metis", method = "solve")),
        solve1 = golden_matrix(sapply(seq_len(cf$n), function(k)
            inla.qsolve(Q, I[, k, drop = FALSE], reordering = "metis", method = "solve"))),
        qinv = golden_sparse(inla.qinv(Q, reordering = "metis")),
        qinv_constr = golden_sparse(inla.qinv(Q, constr = constr, reordering = "metis")),
        logdet = INLA:::inla.qlogdet(Q),
        logdet_constr = INLA:::inla.qlogdet(Q, constr = constr)
    )
})
P <- cf$config[[1]]$Q
P@x[] <- 1
write_golden("taucs_poisson_iid_rw1",
             inputs = list(data = as.list(d),
                           formula = "y ~ 1 + x + f(g, model = \"iid\") + f(t, model = \"rw1\")",
                           family = "poisson", E = "E"),
             output = list(fit = golden_extract(r), stages = stages,
                           remap = inla.qreordering(P, reordering = "metis")$reordering),
             description = "Sparse Cholesky stages (TAUCS) of poisson_iid_rw1 at three configurations, deterministic")
