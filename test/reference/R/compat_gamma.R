## The Gamma goldens of likelihood_families.R and likelihood_families_m15.R
## (the same data) as deterministic R-INLA runs, for comparisons to the last
## bit: the mean parameterisation with scale, and the quantile link.
## Responses are rounded to 6 significant digits and covariates to 4
## decimals, so every input is exact in R-INLA's files.
source(file.path("test", "reference", "R", "golden_io.R"))

n <- 40
covariates <- function(seed) {
    set.seed(seed)
    data.frame(x = round(rnorm(n), 4), g = rep(1:5, length.out = n))
}
compat_golden <- function(name, formula, family, d, description, ...) {
    r <- golden_inla(formula, family = family, data = d,
                     control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE), ...)
    write_golden(paste0("compat_", name),
                 inputs = list(data = as.list(d), formula = deparse(formula), family = family),
                 output = golden_extract(r), description = description)
}

d <- covariates(303)
d$s <- round(runif(n, 0.5, 2), 4)
mu <- exp(0.3 + 0.5 * d$x)
d$y <- signif(rgamma(n, shape = 6 * d$s, rate = 6 * d$s / mu), 6)
compat_golden("gamma", y ~ 1 + x, "gamma", d, "gamma with scale", scale = s)

d <- covariates(410)
d$s <- round(runif(n, 0.5, 2), 4)
mu <- exp(0.3 + 0.5 * d$x)
d$y <- signif(rgamma(n, shape = 6 * d$s, rate = 6 * d$s / mu), 6)
compat_golden("gamma_quantile", y ~ 1 + x, "gamma", d, "gamma with scale and the quantile link (alpha = 0.5)",
              scale = s, control.family = list(control.link = list(model = "quantile", quantile = 0.5)))
