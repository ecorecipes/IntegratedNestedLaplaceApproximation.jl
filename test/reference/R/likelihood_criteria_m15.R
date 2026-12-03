## Model criteria (DIC, WAIC, CPO/PIT, deviance residuals) for M15 families
## whose log-likelihood R-INLA approximates: tweedie (its series, which can
## drop the largest terms) and sn (a fast log Phi; its CDF from a table).
## The data are those of family_tweedie and family_sn
## (likelihood_families_m15.R), refitted with the criteria. One golden file
## per model, named criteria_<name>.
##
## Run all models, or only those named on the command line:
##   Rscript test/reference/R/likelihood_criteria_m15.R tweedie
source(file.path("test", "reference", "R", "golden_io.R"))

covariates <- function(seed, n = 40) {
    set.seed(seed)
    data.frame(x = round(rnorm(n), 4), g = rep(1:5, length.out = n))
}
group_effect <- c(-0.3, 0.2, 0.1, -0.1, 0.25)
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE, residuals = TRUE)

criteria_golden <- function(name, formula, family, d, description, rerun = TRUE) {
    r <- golden_inla(formula, family = family, data = d, control.compute = criteria, rerun = rerun)
    write_golden(paste0("criteria_", name),
                 inputs = list(data = as.list(d), formula = deparse(formula), family = family),
                 output = golden_extract(r), description = description)
}

models <- list()

## Skew-normal (the data of family_sn). Its posterior is flat in the
## skewness, and R-INLA's mode moves between runs by more than the rerun
## check allows; the criteria are tested at the stored configurations only,
## so the check is skipped.
models$sn <- function() {
    d <- covariates(422, n = 60)
    m <- nrow(d)
    delta <- 0.9
    z <- delta * abs(rnorm(m)) + sqrt(1 - delta^2) * rnorm(m)
    z <- (z - delta * sqrt(2 / pi)) / sqrt(1 - 2 * delta^2 / pi)
    d$y <- signif(1 + 0.5 * d$x + group_effect[d$g] + 0.5 * z, 6)
    criteria_golden("sn", y ~ 1 + x + f(g, model = "iid"), "sn", d,
                    "skew-normal with an iid group effect; DIC, WAIC, CPO, residuals", rerun = FALSE)
}

## Tweedie, p = 1.5 (the data of family_tweedie).
models$tweedie <- function() {
    d <- covariates(423, n = 60)
    m <- nrow(d)
    mu <- exp(0.2 + 0.5 * d$x)
    p <- 1.5
    phi <- 0.8
    lambda <- mu^(2 - p) / (phi * (2 - p))
    shape <- (2 - p) / (p - 1)
    scale <- phi * (p - 1) * mu^(p - 1)
    N <- rpois(m, lambda)
    d$y <- signif(sapply(seq_len(m), function(i) if (N[i] == 0) 0 else sum(rgamma(N[i], shape, scale = scale[i]))), 6)
    criteria_golden("tweedie", y ~ 1 + x, "tweedie", d, "tweedie, p = 1.5; DIC, WAIC, CPO, residuals")
}

selected <- commandArgs(trailingOnly = TRUE)
if (length(selected) == 0) selected <- names(models)
unknown <- setdiff(selected, names(models))
if (length(unknown) > 0) stop("unknown models: ", paste(unknown, collapse = ", "))
for (name in selected) {
    message("== ", name)
    res <- try(models[[name]]())
    if (inherits(res, "try-error")) message("FAILED: ", name)
}
