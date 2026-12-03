## Niche latent models ported in M14: generic2, besag2 and ar1c.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))
set.seed(20261206)

## generic2: u = v + noise, v ~ N(0, (tau_c C)^-1) with a tridiagonal C.
m <- 20
C <- sparseMatrix(i = c(1:m, 1:(m - 1)), j = c(1:m, 2:m), x = c(rep(2.1, m), rep(-1, m - 1)), dims = c(m, m),
                  symmetric = TRUE)
v <- as.numeric(solve(chol(as.matrix(C) * 2), rnorm(m)))
g2 <- data.frame(idx = rep(1:m, 2))
g2$y <- rpois(nrow(g2), exp(1.5 + v[g2$idx] + rnorm(nrow(g2), sd = 0.2)))
r <- golden_inla(y ~ 1 + f(idx, model = "generic2", Cmatrix = C), data = g2, family = "poisson")
write_golden("latent_generic2", inputs = list(data = as.list(g2), m = m), output = golden_extract(r),
             description = "Poisson, generic2 with a tridiagonal Cmatrix")

## besag2: x = (a z, z/a) for a Besag effect z on a connected 8-node graph.
edges <- rbind(c(1, 2), c(2, 3), c(3, 4), c(1, 5), c(2, 6), c(3, 7), c(4, 8),
               c(5, 6), c(6, 7), c(7, 8), c(2, 7))
nn <- 8
W <- sparseMatrix(i = c(edges[, 1], edges[, 2]), j = c(edges[, 2], edges[, 1]), x = 1, dims = c(nn, nn))
z <- c(0.6, 0.4, 0.2, -0.3, 0.5, 0.1, -0.4, -0.6)
a <- 1.4
b2 <- data.frame(idx = rep(1:(2 * nn), 3))
b2$y <- rpois(nrow(b2), exp(1.5 + ifelse(b2$idx <= nn, a * z[pmin(b2$idx, nn)], z[pmax(b2$idx - nn, 1)] / a)))
r <- golden_inla(y ~ 1 + f(idx, model = "besag2", graph = W), data = b2, family = "poisson")
write_golden("latent_besag2", inputs = list(data = as.list(b2), edges = list(i = edges[, 1], j = edges[, 2]), n = nn),
             output = golden_extract(r), description = "Poisson, besag2 on a connected 8-node graph")

## ar1c: an AR(1) process with two covariates in its transitions.
n <- 100
Z <- matrix(round(rnorm(2 * n), 3), n, 2)
Qb <- diag(c(0.5, 0.8))
x <- numeric(n)
x[1] <- rnorm(1, sd = 0.6)
for (t in 2:n) x[t] <- 0.7 * x[t - 1] + sum(Z[t - 1, ] * c(0.3, -0.2)) + rnorm(1, sd = 0.6 * sqrt(1 - 0.49))
a1 <- data.frame(idx = 1:n, y = rpois(n, exp(2 + x)))
r <- golden_inla(y ~ 1 + f(idx, model = "ar1c", args.ar1c = list(Z = Z, Q.beta = Qb)), data = a1, family = "poisson")
write_golden("latent_ar1c", inputs = list(data = as.list(a1), Z = list(nrow = n, ncol = 2, data = as.vector(Z)),
                                          Qbeta = list(nrow = 2, ncol = 2, data = as.vector(Qb))),
             output = golden_extract(r), description = "Poisson, ar1c with a 100 x 2 covariate matrix")
