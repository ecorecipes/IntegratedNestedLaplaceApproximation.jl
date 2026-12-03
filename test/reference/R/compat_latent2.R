## The latent models of extended_models.R, niche_models.R and
## latent_models_m18.R (the data of their goldens) as deterministic R-INLA
## runs with DIC, WAIC and CPO, for comparisons to the last bit: ou, crw2,
## rw2d (plain, scaled, cyclic), generic2, generic3, the exchangeablepos group
## model, iid2d, iid3d, iidkd, dmatern (free and fixed precision), besag2,
## ar1c, fgn, fgn2, matern2d (nu = 1 and 2), slm and clinear.
##
## Usage (from the package root):
##   INLA_REFERENCE_SETUP=/path/to/setup.R Rscript test/reference/R/compat_latent2.R [model ...]
## Without arguments every model runs; otherwise only the named ones (e.g.
## latent_ou), each from its own golden's data. dmatern's correlation calls
## Rmath, so its goldens come from R-INLA built with Rmath_jll
## (INLA_REFERENCE_BINARY=rmathjl, see golden_io.R):
##   INLA_REFERENCE_BINARY=rmathjl ... compat_latent2.R latent_dmatern latent_dmatern_fixed
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))
criteria <- list(dic = TRUE, waic = TRUE, cpo = TRUE)
models <- commandArgs(trailingOnly = TRUE)
run_model <- function(name) length(models) == 0 || name %in% models

## golden_extract without the latent marginals, and of each configuration
## only theta, its log posteriors and the mode, which is what the tests use.
compat_extract <- function(r) {
    g <- golden_extract(r)
    g$marginals_random <- NULL
    g$configs$config <- lapply(g$configs$config, function(k)
        k[intersect(names(k), c("theta", "log_posterior", "log_posterior_orig", "mean"))])
    g
}

## Fit `name` with the data of its golden and write compat_<name>.
compat_fit <- function(name, formula, ..., description, extra = list()) {
    if (!run_model(name)) return(invisible())
    g <- golden_inputs(name)
    d <- as.data.frame(g$data)
    r <- golden_inla(formula, data = d, ..., control.compute = criteria)
    inputs <- c(g, list(formula = deparse(formula)), extra)
    write_golden(paste0("compat_", name), inputs = inputs, output = compat_extract(r), description = description)
}

golden_inputs <- function(name) jsonlite::fromJSON(file.path("test", "reference", "golden", paste0(name, ".json")))$inputs
golden_inputs_matrix <- function(m) matrix(m$data, m$nrow, m$ncol)

## extended_models.R
compat_fit("latent_ou", y ~ 1 + f(s, model = "ou"), family = "poisson",
           description = "Poisson, ou at irregular locations")
compat_fit("latent_crw2", y ~ 1 + f(s, model = "crw2"), family = "poisson",
           description = "Poisson, crw2 at irregular locations")
nr <- 6
nc <- 5
compat_fit("latent_rw2d", y ~ 1 + f(node, model = "rw2d", nrow = nr, ncol = nc), family = "poisson",
           description = "Poisson, rw2d on a 6 x 5 lattice")
compat_fit("latent_rw2d_scaled", y ~ 1 + f(node, model = "rw2d", nrow = nr, ncol = nc, scale.model = TRUE),
           family = "poisson", description = "Poisson, scaled rw2d on a 6 x 5 lattice")
compat_fit("latent_rw2d_cyclic", y ~ 1 + f(node, model = "rw2d", nrow = nr, ncol = nc, cyclic = TRUE),
           family = "poisson", description = "Poisson, cyclic rw2d on a 6 x 5 torus")
m <- 12
C1 <- sparseMatrix(i = c(1:m, 1:(m - 1)), j = c(1:m, 2:m),
                   x = c(1, rep(2, m - 2), 1, rep(-1, m - 1)), dims = c(m, m), symmetric = TRUE)
C2 <- Diagonal(m)
compat_fit("latent_generic3", y ~ 1 + f(idx, model = "generic3", Cmatrix = list(C1, C2)), family = "poisson",
           description = "Poisson, generic3 with an rw1 structure and an identity")
compat_fit("latent_group_exchangeablepos",
           y ~ 1 + f(i, model = "iid", group = g, control.group = list(model = "exchangeablepos")),
           family = "poisson", description = "Poisson, iid grouped over 3 groups, exchangeablepos")
compat_fit("latent_iid2d", y ~ 1 + f(idx, model = "iid2d", n = 30), family = "poisson",
           description = "Poisson, iid2d (Wishart prior) for 15 subjects")
compat_fit("latent_iid3d", y ~ 1 + f(idx, model = "iid3d", n = 36), family = "poisson",
           description = "Poisson, iid3d (Wishart prior) for 12 subjects")
compat_fit("latent_iidkd", y ~ 1 + f(idx, model = "iidkd", order = 3, n = 36), family = "poisson",
           description = "Poisson, iidkd of order 3 (Cholesky parameterisation) for 12 subjects")
if (run_model("latent_dmatern") || run_model("latent_dmatern_fixed")) {
    loc <- golden_inputs_matrix(golden_inputs("latent_dmatern")$locations)
    compat_fit("latent_dmatern", y ~ 1 + f(idx, model = "dmatern", locations = loc), family = "poisson",
               description = "Poisson, dmatern on 20 points (precision and range estimated)")
    compat_fit("latent_dmatern_fixed",
               y ~ 1 + f(idx, model = "dmatern", locations = loc,
                         hyper = list(prec = list(initial = log(2), fixed = TRUE))),
               family = "poisson", description = "Poisson, dmatern on 20 points with the precision fixed at 2")
}

## niche_models.R
m <- 20
C <- sparseMatrix(i = c(1:m, 1:(m - 1)), j = c(1:m, 2:m), x = c(rep(2.1, m), rep(-1, m - 1)), dims = c(m, m),
                  symmetric = TRUE)
compat_fit("latent_generic2", y ~ 1 + f(idx, model = "generic2", Cmatrix = C), family = "poisson",
           description = "Poisson, generic2 with a tridiagonal Cmatrix")
if (run_model("latent_besag2")) {
    e <- golden_inputs("latent_besag2")$edges
    W8 <- sparseMatrix(i = c(e$i, e$j), j = c(e$j, e$i), x = 1, dims = c(8, 8))
    compat_fit("latent_besag2", y ~ 1 + f(idx, model = "besag2", graph = W8), family = "poisson",
               description = "Poisson, besag2 on a connected 8-node graph")
}
if (run_model("latent_ar1c")) {
    a <- golden_inputs("latent_ar1c")
    Z <- golden_inputs_matrix(a$Z)
    Qb <- golden_inputs_matrix(a$Qbeta)
    compat_fit("latent_ar1c", y ~ 1 + f(idx, model = "ar1c", args.ar1c = list(Z = Z, Q.beta = Qb)),
               family = "poisson", description = "Poisson, ar1c with a 100 x 2 covariate matrix")
}

## latent_models_m18.R
compat_fit("latent_fgn", y ~ 1 + f(idx, model = "fgn"),
           control.family = list(hyper = list(prec = list(initial = 1.5, fixed = TRUE))),
           description = "Gaussian, fgn of order 4 on 60 positions")
compat_fit("latent_fgn2", y ~ 1 + f(idx, model = "fgn2", order = 3), family = "poisson",
           description = "Poisson, fgn2 of order 3 on 50 positions")
compat_fit("latent_matern2d", y ~ 1 + f(node, model = "matern2d", nrow = 8, ncol = 6, nu = 1), family = "poisson",
           description = "Poisson, matern2d with nu = 1 on a 8 x 6 lattice")
compat_fit("latent_matern2d_nu2", y ~ 1 + f(node, model = "matern2d", nrow = 12, ncol = 10, nu = 2),
           family = "poisson", description = "Poisson, matern2d with nu = 2 on a 12 x 10 lattice")
if (run_model("latent_slm")) {
    ## W = adjacency/4 on the 8 x 8 lattice (lattice_adjacency of latent_models_m18.R).
    s <- golden_inputs("latent_slm")
    nrow <- s$nrow
    ncol <- s$ncol
    n <- nrow * ncol
    node <- function(i, j) i + (j - 1) * nrow
    down <- expand.grid(i = 1:(nrow - 1), j = 1:ncol)
    right <- expand.grid(i = 1:nrow, j = 1:(ncol - 1))
    from <- c(node(down$i, down$j), node(right$i, right$j))
    to <- c(node(down$i + 1, down$j), node(right$i, right$j + 1))
    W <- sparseMatrix(i = c(from, to), j = c(to, from), x = 1, dims = c(n, n)) / 4
    X <- golden_inputs_matrix(s$X)
    Qb <- Diagonal(2, c(0.5, 0.25))
    compat_fit("latent_slm", y ~ 1 + f(idx, model = "slm", n = n + 2,
                                       args.slm = list(rho.min = -1, rho.max = 1, W = W, X = X, Q.beta = Qb)),
               family = "poisson", description = "Poisson, slm on an 8 x 8 lattice with W = adjacency/4")
}
compat_fit("latent_clinear", y ~ 1 + f(x, model = "clinear", range = c(0, Inf)),
           description = "Gaussian, clinear with range (0, Inf)")
