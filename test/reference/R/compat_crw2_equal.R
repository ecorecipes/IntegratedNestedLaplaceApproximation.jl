## crw2 at equally spaced locations (s = 1, ..., 30), where every interior
## position-velocity entry of the precision cancels to zero but stays in
## R-INLA's graph (GMRFLib_make_crw_graph): a deterministic R-INLA run with
## DIC, WAIC and CPO, for comparisons to the last bit.
##
## Usage (from the package root):
##   INLA_REFERENCE_SETUP=/path/to/setup.R Rscript test/reference/R/compat_crw2_equal.R
source(file.path("test", "reference", "R", "golden_io.R"))
set.seed(20261130)

n <- 30
crw <- data.frame(s = as.numeric(1:n))
crw$y <- rpois(n, exp(1.5 + 1.2 * sin(crw$s / 4)))
formula <- y ~ 1 + f(s, model = "crw2")
r <- golden_inla(formula, data = crw, family = "poisson", control.compute = list(dic = TRUE, waic = TRUE, cpo = TRUE))

## As compat_latent2.R: no latent marginals, and of each configuration only
## theta, its log posteriors and the mode.
g <- golden_extract(r)
g$marginals_random <- NULL
g$configs$config <- lapply(g$configs$config, function(k)
    k[intersect(names(k), c("theta", "log_posterior", "log_posterior_orig", "mean"))])
write_golden("compat_latent_crw2_equal", inputs = list(data = as.list(crw), formula = deparse(formula)), output = g,
             description = "Poisson, crw2 at equally spaced locations")
