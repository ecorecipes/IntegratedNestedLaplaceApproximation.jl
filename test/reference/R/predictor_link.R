## control.predictor$link: the fitted value of a row without data is the
## inverse link of the family given by `link` (the identity without one).
## A Poisson model with forecast rows, without and with link = 1; and a
## binomial model with a predictor matrix A, where a scalar link covers the
## APredictor rows only.
source(file.path("test", "reference", "R", "golden_io.R"))
set.seed(20261125)
n <- 30
d <- data.frame(t = 1:n, x = round(rnorm(n), 4), E = round(runif(n, 0.5, 2), 4))
d$y <- rpois(n, d$E * exp(0.3 + 0.5 * d$x + sin(d$t / 5)))
d$y[c(4, 27:30)] <- NA
formula <- y ~ 1 + x + f(t, model = "rw1")
r_none <- golden_inla(formula, data = d, family = "poisson", E = E)
r_link <- golden_inla(formula, data = d, family = "poisson", E = E,
                      control.predictor = list(compute = TRUE, link = 1))

m <- 12
n2 <- 15
A <- Matrix::sparseMatrix(i = c(1:m, 1:m), j = c(1:m, (1:m) + 3), x = c(rep(0.6, m), rep(0.4, m)),
                          dims = c(m, n2))
z <- round(rnorm(n2), 4)
eta <- as.vector(A %*% (0.2 + 0.7 * z))
N <- rep(5, m)
yb <- rbinom(m, N, plogis(eta))
yb[c(3, 11, 12)] <- NA
r_A <- golden_inla(y ~ 1 + z + f(idx, model = "iid"), data = list(y = yb, N = N, z = z, idx = 1:n2),
                   family = "binomial", Ntrials = N,
                   control.predictor = list(A = A, compute = TRUE, link = 1))

inputs <- list(poisson = list(t = d$t, x = d$x, E = d$E, y = d$y),
               binomial = list(y = yb, N = N, z = z, A = golden_sparse(A)))
write_golden("predictor_link", inputs = inputs,
             output = list(none = golden_extract(r_none), link = golden_extract(r_link),
                           A = golden_extract(r_A)),
             description = "control.predictor$link for rows without data: Poisson forecasts, binomial with A")
