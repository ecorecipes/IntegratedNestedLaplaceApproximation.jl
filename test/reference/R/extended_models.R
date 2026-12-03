## Extended latent models ported in M14: ou, crw2, rw2d (plain, scaled,
## cyclic), generic3, the exchangeablepos group model, iid2d, iid3d, iidkd,
## dmatern (free and fixed precision), copy with same.as, and rgeneric.
## Poisson data where possible (sharper per-theta comparisons).
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))
set.seed(20261203)

## ---------------------------------------------------------------------------
## Ornstein-Uhlenbeck process at irregular locations.
n <- 50
s <- cumsum(round(runif(n, 0.1, 1), 3))
phi <- 0.5
x <- numeric(n)
x[1] <- rnorm(1)
for (i in 2:n) {
    v <- exp(-phi * (s[i] - s[i - 1]))
    x[i] <- v * x[i - 1] + rnorm(1, sd = sqrt(1 - v^2))
}
ou <- data.frame(s = s, y = rpois(n, exp(1.5 + x)))
r <- golden_inla(y ~ 1 + f(s, model = "ou"), data = ou, family = "poisson")
write_golden("latent_ou", inputs = list(data = as.list(ou)), output = golden_extract(r),
             description = "Poisson, ou at irregular locations")

## ---------------------------------------------------------------------------
## crw2 (integrated Wiener process) at irregular locations.
n <- 30
s <- cumsum(round(runif(n, 0.1, 0.6), 3))
crw <- data.frame(s = s, y = rpois(n, exp(1.5 + 1.2 * sin(s))))
r <- golden_inla(y ~ 1 + f(s, model = "crw2"), data = crw, family = "poisson")
write_golden("latent_crw2", inputs = list(data = as.list(crw)), output = golden_extract(r),
             description = "Poisson, crw2 at irregular locations")

## ---------------------------------------------------------------------------
## rw2d on a 6 x 5 lattice (node = row + (col - 1) nrow), one or two counts
## per cell, some cells unobserved.
nr <- 6
nc <- 5
cells <- expand.grid(row = 1:nr, col = 1:nc)
cells$f <- 1.2 * sin(cells$row) * cos(cells$col / 1.3)
cells$node <- cells$row + (cells$col - 1) * nr
obs <- cells[rep(seq_len(nrow(cells)), 2), ]
obs <- obs[-sample(nrow(obs), 12), ]
lat <- data.frame(node = obs$node, y = rpois(nrow(obs), exp(1.5 + obs$f)))
lat_inputs <- list(data = as.list(lat), nrow = nr, ncol = nc)
r <- golden_inla(y ~ 1 + f(node, model = "rw2d", nrow = nr, ncol = nc), data = lat, family = "poisson")
write_golden("latent_rw2d", inputs = lat_inputs, output = golden_extract(r),
             description = "Poisson, rw2d on a 6 x 5 lattice")
r <- golden_inla(y ~ 1 + f(node, model = "rw2d", nrow = nr, ncol = nc, scale.model = TRUE), data = lat,
                 family = "poisson")
write_golden("latent_rw2d_scaled", inputs = lat_inputs, output = golden_extract(r),
             description = "Poisson, scaled rw2d on a 6 x 5 lattice")
r <- golden_inla(y ~ 1 + f(node, model = "rw2d", nrow = nr, ncol = nc, cyclic = TRUE), data = lat,
                 family = "poisson")
write_golden("latent_rw2d_cyclic", inputs = lat_inputs, output = golden_extract(r),
             description = "Poisson, cyclic rw2d on a 6 x 5 torus")

## ---------------------------------------------------------------------------
## generic3: Q = tau1 C1 + tau2 C2 with C1 an rw1 structure and C2 = I.
m <- 12
C1 <- sparseMatrix(i = c(1:m, 1:(m - 1)), j = c(1:m, 2:m),
                   x = c(1, rep(2, m - 2), 1, rep(-1, m - 1)), dims = c(m, m), symmetric = TRUE)
C2 <- Diagonal(m)
g3 <- data.frame(idx = rep(1:m, 3))
g3$y <- rpois(nrow(g3), exp(1 + sin(g3$idx / 2)))
r <- golden_inla(y ~ 1 + f(idx, model = "generic3", Cmatrix = list(C1, C2)), data = g3, family = "poisson")
write_golden("latent_generic3", inputs = list(data = as.list(g3), m = m), output = golden_extract(r),
             description = "Poisson, generic3 with an rw1 structure and an identity")

## ---------------------------------------------------------------------------
## exchangeablepos group model: iid effects in 3 positively correlated groups.
ex <- expand.grid(i = 1:10, g = 1:3, k = 1:2)
eff <- matrix(rnorm(30, sd = 0.6), 10, 3)
eff[, 2] <- 0.9 * eff[, 1] + 0.3 * eff[, 2]
eff[, 3] <- 0.9 * eff[, 1] + 0.3 * eff[, 3]
ex$y <- rpois(nrow(ex), exp(1 + eff[cbind(ex$i, ex$g)]))
r <- golden_inla(y ~ 1 + f(i, model = "iid", group = g, control.group = list(model = "exchangeablepos")),
                 data = ex, family = "poisson")
write_golden("latent_group_exchangeablepos", inputs = list(data = as.list(ex[, c("i", "g", "y")])),
             output = golden_extract(r), description = "Poisson, iid grouped over 3 groups, exchangeablepos")

## ---------------------------------------------------------------------------
## iid2d, iid3d and iidkd: subjects with correlated effects on 2 or 3 outcomes.
## Component c of subject j is node j + (c - 1) m.
m <- 15
L <- t(chol(matrix(c(1, 0.6, 0.6, 1), 2) * 0.3))
u2 <- t(L %*% matrix(rnorm(2 * m), 2))
d2 <- expand.grid(j = 1:m, c = 1:2, k = 1:2)
d2$idx <- d2$j + (d2$c - 1) * m
d2$y <- rpois(nrow(d2), exp(1 + u2[cbind(d2$j, d2$c)]))
d2 <- d2[, c("idx", "y")]
r <- golden_inla(y ~ 1 + f(idx, model = "iid2d", n = 2 * m), data = d2, family = "poisson")
write_golden("latent_iid2d", inputs = list(data = as.list(d2), m = m), output = golden_extract(r),
             description = "Poisson, iid2d (Wishart prior) for 15 subjects")

m <- 12
S3 <- matrix(c(1, 0.5, 0.2, 0.5, 1, 0.4, 0.2, 0.4, 1), 3) * 0.3
u3 <- t(t(chol(S3)) %*% matrix(rnorm(3 * m), 3))
d3 <- expand.grid(j = 1:m, c = 1:3, k = 1:2)
d3$idx <- d3$j + (d3$c - 1) * m
d3$y <- rpois(nrow(d3), exp(1 + u3[cbind(d3$j, d3$c)]))
d3 <- d3[, c("idx", "y")]
r <- golden_inla(y ~ 1 + f(idx, model = "iid3d", n = 3 * m), data = d3, family = "poisson")
write_golden("latent_iid3d", inputs = list(data = as.list(d3), m = m), output = golden_extract(r),
             description = "Poisson, iid3d (Wishart prior) for 12 subjects")
r <- golden_inla(y ~ 1 + f(idx, model = "iidkd", order = 3, n = 3 * m), data = d3, family = "poisson")
write_golden("latent_iidkd", inputs = list(data = as.list(d3), m = m, order = 3), output = golden_extract(r),
             description = "Poisson, iidkd of order 3 (Cholesky parameterisation) for 12 subjects")

## ---------------------------------------------------------------------------
## dmatern on 20 points in the unit square.
np <- 20
loc <- matrix(round(runif(2 * np), 3), np, 2)
D <- as.matrix(dist(loc))
Sigma <- 0.5 * exp(-D / 0.3)
w <- as.numeric(t(chol(Sigma)) %*% rnorm(np))
dm <- data.frame(idx = rep(1:np, 2))
dm$y <- rpois(nrow(dm), exp(1 + w[dm$idx]))
dm_inputs <- list(data = as.list(dm), locations = list(nrow = np, ncol = 2, data = as.vector(loc)))
r <- golden_inla(y ~ 1 + f(idx, model = "dmatern", locations = loc), data = dm, family = "poisson")
write_golden("latent_dmatern", inputs = dm_inputs, output = golden_extract(r),
             description = "Poisson, dmatern on 20 points (precision and range estimated)")
r <- golden_inla(y ~ 1 + f(idx, model = "dmatern", locations = loc,
                           hyper = list(prec = list(initial = log(2), fixed = TRUE))),
                 data = dm, family = "poisson")
write_golden("latent_dmatern_fixed", inputs = c(dm_inputs, list(log_precision = log(2))),
             output = golden_extract(r), description = "Poisson, dmatern on 20 points with the precision fixed at 2")

## ---------------------------------------------------------------------------
## copy with same.as: eta = u[i] + beta u[j] or u[i] + beta u[k], one beta.
cp <- data.frame(i = rep(1:12, 4), j = c(rep(c(3, 5, 1, 8, 2, 7, 4, 6, 12, 10, 9, 11), 2), rep(NA, 24)),
                 k = c(rep(NA, 24), rep(c(2, 9, 4, 1, 12, 3, 11, 5, 7, 6, 10, 8), 2)))
uu <- rnorm(12)
cp$y <- rpois(nrow(cp), exp(1 + 0.6 * uu[cp$i] + 0.4 * ifelse(is.na(cp$j), uu[cp$k], uu[cp$j])))
r <- golden_inla(y ~ 1 + f(i, model = "iid") + f(j, copy = "i", hyper = list(beta = list(fixed = FALSE))) +
                     f(k, copy = "i", same.as = "j"), data = cp, family = "poisson")
write_golden("latent_copy_sameas", inputs = list(data = as.list(cp)), output = golden_extract(r),
             description = "Poisson, iid and two copies of it sharing one estimated beta (same.as)")

## ---------------------------------------------------------------------------
## rgeneric: R-INLA's own ar1 example, with its log normalising constant, and
## the same model without it (numerical constant).
ar1_numerical <- function(cmd = c("graph", "Q", "mu", "initial", "log.norm.const", "log.prior", "quit"),
                          theta = NULL) {
    envir <- parent.env(environment())
    prec <- function() exp(theta[1L])
    rho <- function() 2 * exp(theta[2L]) / (1 + exp(theta[2L])) - 1
    Q <- function() {
        i <- c(1L, n, 2L:(n - 1L), 1L:(n - 1L))
        j <- c(1L, n, 2L:(n - 1L), 2L:n)
        x <- prec() / (1 - rho()^2) * c(1, 1, rep(1 + rho()^2, n - 2L), rep(-rho(), n - 1L))
        Matrix::sparseMatrix(i = i, j = j, x = x, repr = "T")
    }
    graph <- function() Q()
    mu <- function() numeric(0)
    log.norm.const <- function() numeric(0)
    log.prior <- function() dgamma(prec(), shape = 1, rate = 1, log = TRUE) + theta[1L] +
        dnorm(theta[2L], mean = 0, sd = 1, log = TRUE)
    initial <- function() rep(1, 2)
    quit <- function() invisible()
    if (!length(theta)) theta <- initial()
    do.call(match.arg(cmd), args = list())
}
n <- 30
x <- as.numeric(arima.sim(list(ar = 0.7), n))
rg <- data.frame(idx = 1:n, y = rpois(n, exp(1 + 0.6 * x)))
model <- inla.rgeneric.define(inla.rgeneric.ar1.model, n = n)
r <- golden_inla(y ~ 1 + f(idx, model = model), data = rg, family = "poisson")
write_golden("latent_rgeneric", inputs = list(data = as.list(rg)), output = golden_extract(r),
             description = "Poisson, rgeneric ar1 (inla.rgeneric.ar1.model) with its log.norm.const")
model <- inla.rgeneric.define(ar1_numerical, n = n)
r <- golden_inla(y ~ 1 + f(idx, model = model), data = rg, family = "poisson")
write_golden("latent_rgeneric_numerical", inputs = list(data = as.list(rg)), output = golden_extract(r),
             description = "Poisson, rgeneric ar1 without log.norm.const (numerical constant)")
