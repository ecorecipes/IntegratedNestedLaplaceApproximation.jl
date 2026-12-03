## rgeneric with a mean (R-INLA's `mu` command): an AR(1) latent field around
## an unknown level theta[3], N(0, 1) prior, in a Poisson model with a
## covariate. Two goldens: with the model's log normalising constant and
## without (computed numerically by R-INLA).
source(file.path("test", "reference", "R", "golden_io.R"))

ar1_mean <- function(cmd = c("graph", "Q", "mu", "initial", "log.norm.const", "log.prior", "quit"), theta = NULL) {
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
    mu <- function() rep(theta[3L], n)
    log.norm.const <- function() {
        if (!constant) return(numeric(0))
        n * (-0.5 * log(2 * pi) + 0.5 * log(prec() / (1 - rho()^2))) + 0.5 * log(1 - rho()^2)
    }
    log.prior <- function() dgamma(prec(), shape = 1, rate = 1, log = TRUE) + theta[1L] +
        dnorm(theta[2L], mean = 0, sd = 1, log = TRUE) + dnorm(theta[3L], mean = 0, sd = 1, log = TRUE)
    initial <- function() c(1, 1, 0)
    quit <- function() invisible()
    if (!length(theta)) theta <- initial()
    do.call(match.arg(cmd), args = list())
}

set.seed(2601)
n <- 30
z <- round(rnorm(n), 4)
x <- 1.2 + as.numeric(arima.sim(list(ar = 0.7), n, sd = 0.3))
d <- data.frame(idx = 1:n, z = z, y = rpois(n, exp(x + 0.3 * z)))
for (constant in c(TRUE, FALSE)) {
    model <- inla.rgeneric.define(ar1_mean, n = n, constant = constant)
    r <- golden_inla(y ~ -1 + z + f(idx, model = model), data = d, family = "poisson")
    name <- if (constant) "latent_rgeneric_mean" else "latent_rgeneric_mean_numerical"
    write_golden(name, inputs = list(data = as.list(d)), output = golden_extract(r),
                 description = paste("Poisson, rgeneric ar1 around an unknown level (mu = theta[3]),",
                                     if (constant) "with its log.norm.const" else "numerical constant"))
}
