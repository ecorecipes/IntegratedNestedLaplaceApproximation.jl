## R-INLA's inla.group (methods "cut" and "quantile", idx.only, missing values)
## and inla.idx, and a fit with f(inla.group(x, n = 10), model = "rw2") and an
## iid term on the binned values (deterministic, TAUCS).
source(file.path("test", "reference", "R", "golden_io.R"))

set.seed(20261130)
xs <- list(
    ints = 1:10,
    unif = round(runif(60) * 10, 3),
    ties = c(rep(c(-2.5, 0, 1.25), each = 7), round(rnorm(40), 2)),
    wide = round(exp(rnorm(80, sd = 2)), 4),
    constant = rep(3.7, 9),
    zero = rep(0, 5),
    missing = c(1.5, NA, 2.25, NaN, 7, 8.5, NA, 3, 4.75))
settings <- expand.grid(n = c(1L, 2L, 5L, 11L, 12L, 25L, 100L), method = c("cut", "quantile"),
                        idx.only = c(FALSE, TRUE), stringsAsFactors = FALSE)
cases <- list()
for (name in names(xs)) {
    for (k in seq_len(nrow(settings))) {
        s <- settings[k, ]
        x <- xs[[name]]
        value <- try(inla.group(x, n = s$n, method = s$method, idx.only = s$idx.only), silent = TRUE)
        cases[[length(cases) + 1]] <- list(x = name, n = s$n, method = s$method, idx_only = s$idx.only,
                                           error = inherits(value, "try-error"),
                                           value = if (!inherits(value, "try-error")) golden_vec(value))
    }
}

idx <- list(
    plain = inla.idx(c(1, 4, 2)),
    grouped = inla.idx(c(1, 2, 3, 1), n = 3, group = c(1, 2, 2, 3), ngroup = 3,
                       replicate = c(1, 1, 2, 2), nrep = 2))

n <- 120
d <- data.frame(x = round(runif(n, -2, 3), 3))
d$y <- rpois(n, exp(0.5 + sin(d$x)))
r <- golden_inla(y ~ 1 + f(inla.group(x, n = 10), model = "rw2", scale.model = TRUE) +
                     f(inla.group(x, n = 6, method = "quantile"), model = "iid"),
                 family = "poisson", data = d)
write_golden("inla_group",
             inputs = list(xs = lapply(xs, golden_vec), data = as.list(d)),
             output = c(list(cases = cases, idx = idx, names_random = names(r$summary.random)),
                        golden_extract(r)[c("summary_fixed", "summary_random", "summary_hyperpar", "internal_summary_hyperpar",
                                            "summary_linear_predictor", "summary_fitted_values", "mlik", "mlik_names",
                                            "mode")]),
             description = "inla.group and inla.idx; a Poisson fit with rw2 and iid terms on inla.group bins")
