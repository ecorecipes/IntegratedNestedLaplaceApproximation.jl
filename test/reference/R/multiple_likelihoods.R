## Two likelihoods in one model (M10): Gaussian and negative-binomial
## observations sharing a covariate effect and an iid group effect, with one
## intercept per likelihood. R-INLA takes a response matrix with one column
## per family (NA elsewhere).
source(file.path("test", "reference", "R", "golden_io.R"))
set.seed(20261201)
n <- 30
g <- rep(1:6, length.out = 2 * n)
u <- c(-0.4, 0.3, 0.1, -0.2, 0.35, -0.15)[g]
x <- round(rnorm(2 * n), 4)
E <- c(rep(1, n), round(runif(n, 0.5, 2), 4))
y1 <- round(1 + 0.6 * x[1:n] + u[1:n] + rnorm(n, sd = 0.5), 4)
y2 <- rnbinom(n, size = 5, mu = E[n + 1:n] * exp(0.3 + 0.6 * x[n + 1:n] + u[n + 1:n]))
Y <- matrix(NA, 2 * n, 2)
Y[1:n, 1] <- y1
Y[n + 1:n, 2] <- y2
Y[c(5, n + 7), ] <- NA                       # two prediction rows
int1 <- rep(c(1, 0), each = n)
int2 <- rep(c(0, 1), each = n)
data <- list(Y = Y, int1 = int1, int2 = int2, x = x, g = g, E = E)
r <- golden_inla(Y ~ 0 + int1 + int2 + x + f(g, model = "iid"),
                 family = c("gaussian", "nbinomial"), data = data, E = E)
y <- ifelse(is.na(Y[, 1]), Y[, 2], Y[, 1])
inputs <- list(data = list(y = y, family = rep(1:2, each = n), int1 = int1, int2 = int2, x = x, g = g, E = E),
               formula = "Y ~ 0 + int1 + int2 + x + f(g, model = \"iid\")",
               family = c("gaussian", "nbinomial"))
write_golden("multiple_likelihoods", inputs = inputs, output = golden_extract(r),
             description = "Gaussian and nbinomial blocks sharing x and an iid effect; two NA rows")
