## control.expert$globalconstr: linear constraints A x = e on the whole latent
## field, across terms and fixed effects (R-INLA appends them to the terms'
## constraints in GMRFLib_preopt_init, without correcting the normalising
## constant), in Poisson models with an rw1, an iid and fixed effects, and
## with a copy (which R-INLA moves after the other terms). Deterministic,
## TAUCS.
source(file.path("test", "reference", "R", "golden_io.R"))

set.seed(20261202)
n <- 100
d <- data.frame(x = round(rnorm(n), 3), t = sample(1:12, n, replace = TRUE),
                g = sample(1:4, n, replace = TRUE), E = round(runif(n, 5, 15), 1))
d$g2 <- d$g
eta <- 0.2 + 0.4 * d$x + c(0.5, -0.4, 0.2, -0.3)[d$g] + 0.6 * sin(d$t / 2)
d$y <- rpois(n, d$E * exp(eta))

## The latent field: f(t, rw1) (12 nodes), f(g, iid) (4), then (Intercept)
## and x. Row 1 ties the rw1 at t = 6 to the iid's first level, row 2 fixes
## the sum of the iid's levels 2 and 3 and the intercept at 0.3.
A <- matrix(0, 2, 18)
A[1, 6] <- 1
A[1, 12 + 1] <- -1
A[2, 12 + 2:3] <- 1
A[2, 17] <- 1
e <- c(0, 0.3)

## With a copy of the iid written first: R-INLA's latent field is f(t, rw1),
## f(g, iid), the copy f(g2), then the fixed effects. The constraint ties the
## copy's first node to the rw1's first.
Ac <- matrix(0, 1, 22)
Ac[1, 16 + 1] <- 1
Ac[1, 1] <- 1

## The summaries, modes and marginal likelihoods (not the configurations and marginals).
extract <- function(r) {
    out <- golden_extract(r)
    out[c("configs", "marginals_fixed", "marginals_random", "marginals_hyperpar", "internal_marginals_hyperpar")] <- NULL
    out
}
fits <- list(
    terms_and_fixed = extract(golden_inla(y ~ 1 + x + f(t, model = "rw1") + f(g, model = "iid"),
                                          family = "poisson", E = E, data = d,
                                          control.expert = list(globalconstr = list(A = A, e = e)))),
    copy = extract(golden_inla(y ~ 1 + x + f(g2, copy = "g") + f(t, model = "rw1") + f(g, model = "iid"),
                               family = "poisson", E = E, data = d,
                               control.expert = list(globalconstr = list(A = Ac, e = 0)))))

write_golden("global_constraints",
             inputs = list(data = as.list(d), A = golden_matrix(A), e = e, A_copy = golden_matrix(Ac)),
             output = fits,
             description = "control.expert's globalconstr across terms and fixed effects, Poisson with rw1 and iid")
