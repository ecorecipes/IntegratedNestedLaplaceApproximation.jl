## vb_mean_hessian: the VB correction of the means where its Newton steps need
## the objective's Hessian (R-INLA bug 137, docs/src/upstream_fixes.md). 300
## Poisson counts with an iid effect of sd 2 (two thirds of them zero): for a
## log link the expected curvature, exp(mu + sigma^2/2), is many times the
## curvature at the mode, and with the Gaussian approximation's precision as
## its matrix the correction overshot, and was abandoned or stopped at a wrong
## point. R-INLA with the fork's fix 137
## (https://github.com/ecorecipes/r-inla/tree/fix/137-vb-mean-correction-hessian-never-updated)
## updates the matrix from the expected curvatures.
##   eb: at the mode (int.strategy = "eb"); integrated: the default design;
##   both with DIC, WAIC and CPO.
##   Each with the correction's log: at the mode and for each configuration,
##   its steps (the largest change of a corrected node, in posterior sds) and
##   whether it was aborted.
##
## Usage (from the package root):
##   INLA_REFERENCE_SETUP=/path/to/setup.R Rscript test/reference/R/vb_mean_hessian.R
source(file.path("test", "reference", "R", "golden_io.R"))
set.seed(3)
n <- 300
d <- data.frame(i = 1:n, E = round(runif(n, 0.02, 1), 4))
d$y <- rpois(n, d$E * exp(-1 + rnorm(n, sd = 2)))

## The correction's log: at the mode, which the program corrects before the
## integration (the only correction with "eb"), and configuration by
## configuration in the integration.
vb_log <- function(r) {
    lg <- r$logfile
    configs <- list()
    current <- NULL
    pending <- list(steps = numeric(0), aborted = FALSE)
    for (line in lg) {
        if (grepl("^config.*ldens", line)) {
            if (!is.null(current)) configs[[length(configs) + 1]] <- current
            current <- list(steps = numeric(0), aborted = FALSE)
        } else if (grepl("max\\(dx/sd\\)", line)) {
            step <- as.numeric(sub(".*max\\(dx/sd\\)\\[([^]]*)\\].*", "\\1", line))
            if (is.null(current)) pending$steps <- c(pending$steps, step) else current$steps <- c(current$steps, step)
        } else if (grepl("is aborted", line)) {
            if (is.null(current)) pending$aborted <- TRUE else current$aborted <- TRUE
        }
    }
    if (!is.null(current)) configs[[length(configs) + 1]] <- current
    entry <- function(k) list(steps = golden_vec(k$steps), aborted = k$aborted)
    list(mode = entry(pending), configs = lapply(configs, entry))
}

fit <- function(strategy) {
    r <- golden_inla(y ~ 1 + f(i, model = "iid"), family = "poisson", E = d$E, data = d,
                     control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE),
                     control.inla = list(int.strategy = strategy, control.vb = list(enable = TRUE, verbose = TRUE)))
    out <- golden_extract(r)
    out$vb_log <- vb_log(r)
    out
}

write_golden("vb_mean_hessian",
             inputs = list(data = as.list(d)),
             output = list(eb = fit("eb"), integrated = fit("auto")),
             description = paste("the VB correction of the means for Poisson counts with an iid effect of sd 2",
                                 "(R-INLA bug 137), at the mode and integrated, with the correction's log"))
