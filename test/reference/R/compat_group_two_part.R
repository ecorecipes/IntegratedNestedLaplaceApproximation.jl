## bym2, bym, generic2 and rw2diid with groups and 3 replicates, whose
## constant in log π̃ (extra()) R-INLA counts in fewer Gaussian dimensions
## than the models have, in every group and replicate: deterministic R-INLA
## runs with DIC, WAIC and CPO, for comparisons to the last bit.
##   compat_group_bym2:     bym2, 2 groups (exchangeable);
##   compat_group_bym:      bym, 3 groups (ar1);
##   compat_group_generic2: generic2, 2 groups (iid);
##   compat_group_rw2diid:  rw2diid on a 6 x 5 lattice, 2 groups (exchangeable).
## bym2 and bym on compat_structured.R's graph (components of sizes 8, 4 and 1).
##
## Usage (from the package root):
##   INLA_REFERENCE_SETUP=/path/to/setup.R Rscript test/reference/R/compat_group_two_part.R
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
set.seed(20261201)

## As compat_latent2.R: no latent marginals, and of each configuration only
## theta, its log posteriors and the mode.
compat_fit <- function(name, formula, data, description, extra = list()) {
    r <- golden_inla(formula, data = data, family = "poisson", control.compute = criteria)
    g <- golden_extract(r)
    g$marginals_random <- NULL
    g$configs$config <- lapply(g$configs$config, function(k)
        k[intersect(names(k), c("theta", "log_posterior", "log_posterior_orig", "mean"))])
    write_golden(paste0("compat_", name), inputs = c(list(data = as.list(data), formula = deparse(formula)), extra),
                 output = g, description = description)
}

edges <- rbind(c(1, 2), c(2, 3), c(3, 4), c(1, 5), c(2, 6), c(3, 7), c(4, 8),
               c(5, 6), c(6, 7), c(7, 8), c(2, 7), c(9, 10), c(10, 11), c(11, 12))
nreg <- 13
W <- sparseMatrix(i = c(edges[, 1], edges[, 2]), j = c(edges[, 2], edges[, 1]), x = 1, dims = c(nreg, nreg))
u <- c(0.6, 0.4, 0.2, -0.3, 0.5, 0.1, -0.4, -0.6, 0.8, 0.3, -0.3, -0.7, 0.4)
graph <- list(edges = list(i = edges[, 1], j = edges[, 2]), n = nreg)

d <- expand.grid(region = 1:nreg, g = 1:2, r = 1:3)
d$y <- rpois(nrow(d), exp(1 + u[d$region] + 0.3 * (d$g - 1.5) + 0.2 * (d$r - 2)))
compat_fit("group_bym2", y ~ 1 + f(region, model = "bym2", graph = W, group = g, replicate = r), d,
           "Poisson, bym2 with 2 groups (exchangeable) and 3 replicates", graph)

d <- expand.grid(region = 1:nreg, g = 1:3, r = 1:3)
d$y <- rpois(nrow(d), exp(1 + u[d$region] + 0.4 * sin(d$g) + 0.2 * (d$r - 2)))
compat_fit("group_bym", y ~ 1 + f(region, model = "bym", graph = W, group = g, replicate = r,
                                  control.group = list(model = "ar1")), d,
           "Poisson, bym with 3 groups (ar1) and 3 replicates", graph)

m <- 10
C <- sparseMatrix(i = c(1:m, 1:(m - 1)), j = c(1:m, 2:m), x = c(rep(2.1, m), rep(-1, m - 1)), dims = c(m, m),
                  symmetric = TRUE)
d <- expand.grid(idx = 1:m, g = 1:2, r = 1:3)
d$y <- rpois(nrow(d), exp(1.2 + 0.5 * sin(d$idx / 2) + 0.2 * d$g + 0.1 * d$r))
compat_fit("group_generic2", y ~ 1 + f(idx, model = "generic2", Cmatrix = C, group = g, replicate = r,
                                       control.group = list(model = "iid")), d,
           "Poisson, generic2 (tridiagonal Cmatrix, m = 10) with 2 groups (iid) and 3 replicates", list(m = m))

nr <- 6
nc <- 5
d <- expand.grid(node = 1:(nr * nc), g = 1:2, r = 1:3)
d$y <- rpois(nrow(d), exp(1 + 0.6 * ifelse(d$g == 1, sin(d$node / 3), cos(d$node / 4)) - 0.1 * d$r))
compat_fit("group_rw2diid", y ~ 1 + f(node, model = "rw2diid", nrow = nr, ncol = nc, group = g, replicate = r), d,
           "Poisson, rw2diid on a 6 x 5 lattice with 2 groups (exchangeable) and 3 replicates",
           list(nrow = nr, ncol = nc))
