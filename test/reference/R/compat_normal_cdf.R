## Deterministic R-INLA runs for R-INLA's normal distribution function (its
## Φ from libamath's erf), for comparisons to the last bit: binomial data with
## the probit link and an iid group effect (log Φ in the likelihood, Φ in the
## fitted values), Gaussian data (Φ's fast approximation in the PIT values)
## and counts with means above 10⁴ (PIT values from the normal approximation
## of the Poisson distribution function). Inputs are exact in R-INLA's files
## (covariates to 4 decimals, responses to 6 significant digits).
source(file.path("test", "reference", "R", "golden_io.R"))

n <- 40
covariates <- function(seed) {
    set.seed(seed)
    data.frame(x = round(rnorm(n), 4), g = rep(1:5, length.out = n))
}
group_effect <- c(-0.3, 0.2, 0.1, -0.1, 0.25)
compat_golden <- function(name, formula, family, d, description, ...) {
    r <- golden_inla(formula, family = family, data = d,
                     control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE), ...)
    write_golden(paste0("compat_", name),
                 inputs = list(data = as.list(d), formula = deparse(formula), family = family),
                 output = golden_extract(r), description = description)
}

d <- covariates(501)
d$Ntrials <- rep(c(5, 10, 20, 8), length.out = n)
d$y <- rbinom(n, d$Ntrials, pnorm(-0.2 + 0.6 * d$x + group_effect[d$g]))
compat_golden("binomial_probit", y ~ 1 + x + f(g, model = "iid"), "binomial", d,
              "binomial with the probit link and an iid group effect", Ntrials = Ntrials,
              control.family = list(link = "probit"))

d <- covariates(502)
d$y <- signif(1 + 0.5 * d$x + group_effect[d$g] + 0.3 * rnorm(n), 6)
compat_golden("gaussian_pit", y ~ 1 + x + f(g, model = "iid"), "gaussian", d,
              "gaussian with an iid group effect (PIT values)")

d <- covariates(503)
d$y <- rpois(n, exp(9.9 + 0.2 * d$x))
compat_golden("poisson_large", y ~ 1 + x, "poisson", d, "poisson with means near 2e4 (PIT values)")
